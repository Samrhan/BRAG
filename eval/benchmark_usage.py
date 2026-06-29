"""B — protocole d'USAGE : la mémoire s'améliore-t-elle AVEC L'USAGE ? (critère central)

Le longitudinal standard ne PEUT PAS tester le critère central : `read(mutate=False)`
au scoring neutralise justement les dynamiques d'usage — hebbian (force, access_count,
arêtes co_retrieval) et reconsolidation au rappel (revue red/blue). Ici on les active
explicitement et proprement :

  - à chaque jalon, on EXERCE la mémoire via `read(mutate=True)` sur une cohorte USAGE
    (répétée `reps` fois) -> renforce les traces utiles + tisse des arêtes co_retrieval ;
  - puis on score NON-INVASIVEMENT (`mutate=False`) une cohorte HOLD-OUT DISJOINTE.

Deux bras ingérés à l'IDENTIQUE (même écritures, même consolidation, même graphe) :
  - `bio_usage`   : reçoit les lectures-usage entre sessions ;
  - `bio_control` : aucune lecture-usage.
La SEULE différence est l'usage -> toute divergence de recall hold-out lui est imputable.

Hypothèse (doc 01/02) : si « l'usage renforce les mémoires utiles » et que ça TRANSFÈRE
au hold-out (preuve partagée via co_retrieval/force), alors pente(bio_usage) > pente(bio_control).
Falsifiable : si les deux pentes coïncident, les dynamiques n'apportent rien de mesurable.

Barème `best` (symétrique) + config honnête par défaut (gist=1, ppr=0.25).

    BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama BRAINMEM_WARM_WORKERS=4 \
    BRAINMEM_LLM_CACHE=... BRAINMEM_USAGE_REPS=3 python eval/benchmark_usage.py
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from brainmem import Orchestrator                  # noqa: E402
from brainmem.baseline import VectorRAG            # noqa: E402
from brainmem.clock import FakeClock               # noqa: E402
from brainmem.encoding.embeddings import get_embedder  # noqa: E402
from brainmem.llm import warm_extract_cache         # noqa: E402
import benchmark_locomo as B                        # noqa: E402
from benchmark_locomo import (_mean, _score_bio, _score_tem,  # noqa: E402
                              _slope, bootstrap_ci, config_from_env)
from datasets import locomo                         # noqa: E402

K = 5


def _split_random(qa, frac):
    """Split usage/holdout DISJOINT, aléatoire-déterministe (hachage du texte)."""
    usage, hold = [], []
    for q in qa:
        h = int(hashlib.sha1(q["question"].encode("utf-8")).hexdigest(), 16) % 1000
        (usage if h / 1000.0 < frac else hold).append(q)
    return usage, hold


def _split_shared(qa):
    """B' — split ENTITÉ/PREUVE-PARTAGÉE : chaque question hold-out partage >=1 dia_id de
    gold avec une question usage. Donne au mécanisme `co_retrieval`+force sa MEILLEURE
    chance (renforcer la preuve via les questions usage doit aider leurs partenaires
    hold-out qui s'appuient sur la MÊME preuve). Disjoint."""
    from collections import defaultdict
    idx = defaultdict(list)
    for q in qa:
        for d in q["gold"]:
            idx[d].append(q["question"])
    qbyq = {q["question"]: q for q in qa}
    usage_ids: set = set(); hold_ids: set = set()
    for d, members in sorted(idx.items(), key=lambda kv: -len(kv[1])):
        free = [m for m in members if m not in usage_ids and m not in hold_ids]
        has_u = any(m in usage_ids for m in members)
        has_h = any(m in hold_ids for m in members)
        for m in free:
            if not has_u:
                usage_ids.add(m); has_u = True
            elif not has_h:
                hold_ids.add(m); has_h = True       # partage d avec un membre usage
            else:
                usage_ids.add(m)                     # surplus -> usage (renforce la preuve)
    return [qbyq[m] for m in usage_ids], [qbyq[m] for m in hold_ids]


def _split(qa, frac, mode):
    return _split_shared(qa) if mode == "shared" else _split_random(qa, frac)


def _pressure_stats(bio, now, cfg):
    """Manipulation check B2 : sous pression d'oubli, combien d'épisodes sont
    réellement ÉLIGIBLES à l'oubli (faibles ET couverts par un gist) ? Si ~0, le
    test est VOID/sous-puissant (la consolidation n'a rien à protéger), pas négatif."""
    from brainmem.plasticity import decay
    active = bio.episodic.active()
    weak = eligible = 0
    for ep in active:
        if decay.effective(ep, now, cfg.decay_lambda) < cfg.forget_strength_threshold:
            weak += 1
            if ep.consolidated and ep.gist_refs:
                eligible += 1
    return len(active), weak, eligible


def run(conv, config, embedder, reps=3, frac=0.5, split_mode="random", top_k=K, verbose=True):
    B._GIST_CREDIT = "best"
    sessions = conv["sessions"]
    clock = FakeClock(sessions[0]["epoch"])
    bio_u = Orchestrator(config, embedder=embedder, clock=clock)
    bio_c = Orchestrator(config, embedder=embedder, clock=clock)
    tem = VectorRAG(embedder)

    workers = getattr(config, "warm_extract_workers", 1)
    if workers > 1:                                  # pré-chauffe parallèle (cache partagé)
        contents = [f"[{s['date_time']}] {t['speaker']}: {t['text']}"
                    for s in sessions for t in s["turns"]]
        warm_extract_cache(bio_u.llm, contents, workers)

    epu: dict = {}; epc: dict = {}; id2dia: dict = {}
    qcache: dict = {}
    usage_qa, hold_qa = _split(conv["qa"], frac, split_mode)
    prev = sessions[0]["epoch"]
    hist: list = []
    arch_u = arch_c = 0                               # oubli effectif par bras (B2)

    for s in sessions:
        clock.advance(max(0.0, s["epoch"] - prev)); prev = s["epoch"]
        for t in s["turns"]:
            raw = t["text"]
            content = f"[{s['date_time']}] {t['speaker']}: {raw}"
            cid = tem.write(raw); id2dia.setdefault(cid, set()).add(t["dia_id"])
            for bio, ep in ((bio_u, epu), (bio_c, epc)):    # écritures identiques
                wr = bio.write(content, source_refs=[t["dia_id"]],
                               use_gating=True, reconsolidate=True, embed_text=raw)
                tgt = wr.episode_id if wr.written else wr.merged_into
                if tgt:
                    ep.setdefault(tgt, set()).add(t["dia_id"])
            clock.advance(5)
        ru_rep = bio_u.consolidate(); rc_rep = bio_c.consolidate()  # consolidation identique
        arch_u += ru_rep.episodes_archived; arch_c += rc_rep.episodes_archived

        seen = s["session"]
        # USAGE : exercer bio_u (renforce). bio_c ne reçoit RIEN.
        u_now = [q for q in usage_qa if q["need"] <= seen]
        for _ in range(reps):
            for q in u_now:
                bio_u.read(q["question"], top_k, mutate=True)
        # SCORE : hold-out répondable, non invasif, barème best
        h_now = [q for q in hold_qa if q["need"] <= seen]
        uq = [_score_bio(bio_u, q, top_k, epu, qcache)[0] for q in h_now]   # par question
        cq = [_score_bio(bio_c, q, top_k, epc, qcache)[0] for q in h_now]   # (apparié)
        ru, rc = _mean(uq), _mean(cq)
        rt = _mean([_score_tem(tem, q, top_k, id2dia)[0] for q in h_now])
        hist.append({"session": seen, "n_hold": len(h_now), "n_use": len(u_now),
                     "usage": ru, "control": rc, "tem": rt, "uq": uq, "cq": cq})
        if verbose:
            print(f"  ..session {seen:2d} | use={len(u_now):3d} hold={len(h_now):3d} | "
                  f"bio_usage={ru:.3f} bio_control={rc:.3f} (Δ={ru - rc:+.3f}) "
                  f"tem={rt:.3f}", flush=True)
    now = clock()
    nc, wc, ec = _pressure_stats(bio_c, now, config)
    meta = {"arch_u": arch_u, "arch_c": arch_c,
            "active_c": nc, "weak_c": wc, "eligible_c": ec}
    return hist, len(usage_qa), len(hold_qa), meta


def main() -> None:
    cfg = config_from_env()
    emb = get_embedder(cfg)
    reps = int(os.environ.get("BRAINMEM_USAGE_REPS", "3"))
    frac = float(os.environ.get("BRAINMEM_USAGE_FRAC", "0.5"))
    split_mode = os.environ.get("BRAINMEM_USAGE_SPLIT", "random")   # "random" | "shared"
    n = int(os.environ.get("BRAINMEM_LOCOMO_N", "1"))
    conv_ids = os.environ.get("BRAINMEM_LOCOMO_CONV_IDS")
    conv_ids = [int(x) for x in conv_ids.split(",")] if conv_ids else None
    ms = os.environ.get("BRAINMEM_LOCOMO_SESSIONS")
    # B2 : pression d'oubli — surcharge la demi-vie pour que l'oubli FIRE (sinon, à
    # demi-vie 80j sur conv de quelques semaines, la consolidation n'a rien à protéger
    # et l'usage ne peut que nuire). Manipulation check imprimé plus bas.
    _dl = os.environ.get("BRAINMEM_USAGE_DECAY_LAMBDA")
    if _dl is not None:
        cfg.decay_lambda = float(_dl)
    convs = locomo.load_conversations(conv_ids=conv_ids, n=n,
                                      max_sessions=int(ms) if ms else None)
    print(f"Protocole d'USAGE | barème=best | gist=1,ppr=0.25 | gate={cfg.ppr_coretrieval_gate} "
          f"drop_strength={cfg.drop_strength_source} | "
          f"coscale={cfg.ppr_coretrieval_scale}(budget={cfg.coret_budget}) | "
          f"usage_ranker={cfg.usage_drives_ranker} refresh_hops={cfg.refresh_propagate_hops}"
          f"(prop={cfg.refresh_propagate}) decay_λ={cfg.decay_lambda:.1e} | "
          f"reps={reps} split={split_mode} | "
          f"convs={len(convs)} | embedder={cfg.embedder} llm={cfg.llm}")

    pooled, conv_dir = [], []          # Δ(usage-control) par question (état final), bootstrap
    tot_arch_u = tot_arch_c = tot_elig = tot_active = 0
    for conv in convs:
        hist, n_use, n_hold, meta = run(conv, cfg, emb, reps, frac, split_mode,
                                  verbose=os.environ.get("BRAINMEM_LOCOMO_VERBOSE", "1") != "0")
        tot_arch_u += meta["arch_u"]; tot_arch_c += meta["arch_c"]
        tot_elig += meta["eligible_c"]; tot_active += meta["active_c"]
        su = _slope([h["usage"] for h in hist])
        sc = _slope([h["control"] for h in hist])
        f, l = hist[0], hist[-1]
        deltas = [h["usage"] - h["control"] for h in hist]
        wins = sum(1 for d in deltas if d > 1e-9)
        d_final = [u - c for u, c in zip(l["uq"], l["cq"])]      # apparié, état final
        pooled.extend(d_final)
        conv_dir.append(1 if (sum(d_final) / len(d_final) if d_final else 0) > 0 else 0)
        print(f"\nconv {conv['id']} | usage={n_use} q, hold-out={n_hold} q (disjoints)")
        print(f"  hold-out recall  first→last : "
              f"usage {f['usage']:.3f}→{l['usage']:.3f} | "
              f"control {f['control']:.3f}→{l['control']:.3f} | tem {f['tem']:.3f}→{l['tem']:.3f}")
        print(f"  PENTE hold-out : usage={su:+.4f}  control={sc:+.4f}  (Δpente = {su - sc:+.4f})")
        print(f"  Δ(usage-control) par jalon : médiane={sorted(deltas)[len(deltas)//2]:+.4f}, "
              f"usage>control dans {wins}/{len(deltas)} jalons")

    pt, lo, hi = bootstrap_ci(pooled)
    sig = "SIGNIFICATIF (>0)" if lo > 0 else ("SIGNIFICATIF (<0)" if hi < 0 else "non sig. (IC inclut 0)")
    print(f"\n=== USAGE vs CONTROL, état final, IC95 bootstrap apparié ({len(pooled)} q sur "
          f"{len(convs)} conv) ===")
    print(f"  Δ(usage-control) = {pt:+.3f}  IC95=[{lo:+.3f}, {hi:+.3f}]  -> {sig}")
    print(f"  usage>control dans {sum(conv_dir)}/{len(conv_dir)} conversation(s)")
    # Manipulation check B2 : la pression d'oubli est-elle EFFECTIVE ? Si ~0 épisode
    # éligible et ~0 archivé, le test est VOID/sous-puissant (consolidation sans rôle),
    # PAS une réfutation — il faut alors durcir BRAINMEM_USAGE_DECAY_LAMBDA.
    elig_frac = (tot_elig / tot_active) if tot_active else 0.0
    pressure = ("EFFECTIVE" if (tot_arch_c + tot_arch_u) > 0 or elig_frac > 0.02
                else "VOID/sous-puissant -> durcir BRAINMEM_USAGE_DECAY_LAMBDA")
    print(f"  [manip check] pression d'oubli : archivés usage={tot_arch_u} control={tot_arch_c} | "
          f"éligibles control={tot_elig}/{tot_active} ({elig_frac:.1%}) -> {pressure}")
    if lo > 0:
        verdict = "USAGE AIDE (IC95 > 0)"
    elif "VOID" in pressure:
        verdict = "INCONCLUANT (pression d'oubli nulle -> test sous-puissant, pas de réfutation)"
    else:
        verdict = "usage non prouvé > control à ce n"
    print(f"  VERDICT : {verdict}")


if __name__ == "__main__":
    main()
