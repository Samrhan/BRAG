"""Benchmark LONGITUDINAL LoCoMo — le critère central (doc 02 §8/§10, Stage 2).

On rejoue UNE conversation LoCoMo dans l'ordre chronologique : chaque tour de
dialogue = une écriture épisodique, l'écart inter-session réel pilote l'horloge
(décroissance/oubli/rafraîchissement). Après chaque session, le bio consolide
(« sommeil »). À chaque session-jalon, on interroge les DEUX systèmes (bio vs
témoin VectorRAG) sur les questions répondables jusqu'ici et on mesure
l'evidence-recall@k (les tours récupérés contiennent-ils les dia_ids or ?),
la taille du store (coût) et le taux de doublons.

Attendu (Stage 2) : à mesure que la conversation grossit, le bio TIENT/monte en
recall et son store reste sous-linéaire (consolidation + gating compressent),
tandis que le témoin grossit linéairement et se dégrade sous le bruit.

Équité : même flux d'écriture, même embedder, même k, même scoreur, même cache
LLM ; la seule différence est la dynamique mémoire. Lecture de mesure NON INVASIVE
(`mutate=False`) pour ne pas perturber le système évalué.

    BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama \
    BRAINMEM_LLM_CACHE=eval/datasets/.cache/locomo_llm.jsonl \
    python eval/benchmark_locomo.py
"""

from __future__ import annotations

import os
import pathlib
import statistics
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from brainmem import Orchestrator                  # noqa: E402
from brainmem.baseline import VectorRAG            # noqa: E402
from brainmem.clock import FakeClock               # noqa: E402
from brainmem.encoding.embeddings import get_embedder  # noqa: E402
from brainmem.llm import warm_extract_cache         # noqa: E402
from brainmem.models import NodeType               # noqa: E402
from benchmark_longitudinal import _dup_rate, config_from_env  # noqa: E402
from datasets import locomo                        # noqa: E402


def _mean(xs) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _recall(got: set, gold: set) -> tuple[float, float]:
    if not gold:
        return 0.0, 0.0
    inter = len(got & gold)
    return inter / len(gold), (1.0 if inter else 0.0)


# Crédit d'un slot RÉSUMÉ (gist). "union" (ANCIEN) créditait un seul résumé de
# l'union des dia_ids de TOUS ses épisodes-source (jusqu'à ~50), alors qu'un slot
# épisode ou témoin ne couvre qu'1 dia_id -> barème ASYMÉTRIQUE qui gonfle le gist
# (revue red/blue ; 75% du gold est singleton -> un gist fourre-tout scorait
# recall=1.0 sans révéler la preuve). "best" (DÉFAUT corrigé) : un slot gist crédite
# AU PLUS 1 dia_id, sa source la mieux appariée à la question -> symétrique au témoin.
_GIST_CREDIT = os.environ.get("BRAINMEM_LOCOMO_GIST_CREDIT", "best")  # "best" | "union"


def _cos(a, b) -> float:
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    return float(np.dot(a, b)) / (na * nb) if na and nb else 0.0


def _score_bio(bio, question, top_k, ep2dia, qcache=None) -> tuple[float, float, float]:
    got: set = set()
    qtext = question["question"]
    qv = None
    for it in bio.read(qtext, top_k, mutate=False).items:           # NON INVASIF
        if it.kind == "episode":
            got |= ep2dia.get(it.id, set())
            continue
        node = bio.semantic.get_semantic_node(it.id)                # résumé -> sources
        srcs = [s for s in (node.derived_from if node else []) if s in ep2dia]
        if not srcs:
            continue
        if _GIST_CREDIT == "union":                                 # ANCIEN (artefact)
            for s in srcs:
                got |= ep2dia[s]
        else:                                                       # SYMÉTRIQUE : 1 source
            if qv is None:
                qv = qcache.get(qtext) if qcache is not None else None
                if qv is None:
                    qv = bio.embedder.encode([qtext])[0]
                    if qcache is not None:
                        qcache[qtext] = qv
            best = max(srcs, key=lambda s: _cos(qv, bio.episodic.get(s).embedding)
                       if bio.episodic.get(s) is not None else -1.0)
            got |= ep2dia.get(best, set())
    rec, hit = _recall(got, question["gold"])
    prec = len(got & question["gold"]) / len(got) if got else 0.0   # précision (anti-fourre-tout)
    return rec, hit, prec


def _score_tem(tem, question, top_k, id2dia) -> tuple[float, float]:
    got: set = set()
    # mapping par INSTANCE (id) et non par contenu : symétrique au bio (ep2dia),
    # robuste aux tours au texte identique (pas de sur-crédit du témoin).
    for cid, _txt in tem.read(question["question"], top_k, with_ids=True):
        got |= id2dia.get(cid, set())
    return _recall(got, question["gold"])


def run_conversation(conv, config, embedder, top_k=5, consolidate_every=1,
                     do_consolidate=True, early=3) -> list[dict]:
    sessions = conv["sessions"]
    clock = FakeClock(sessions[0]["epoch"])
    bio = Orchestrator(config, embedder=embedder, clock=clock)
    tem = VectorRAG(embedder)

    # Pré-chauffe PARALLÈLE du cache d'extraction (latence LLM dominante). L'ordre
    # d'ingestion (gating/reconsolidation) reste séquentiel et inchangé ; on ne fait
    # que calculer les extractions d'avance pour remplir le cache. No-op si workers<=1
    # ou LLM non caché (cf. warm_extract_cache).
    workers = getattr(config, "warm_extract_workers", 1)
    if workers > 1:
        contents = [f"[{s['date_time']}] {t['speaker']}: {t['text']}"
                    for s in sessions for t in s["turns"]]
        warmed = warm_extract_cache(bio.llm, contents, workers)
        if os.environ.get("BRAINMEM_LOCOMO_VERBOSE", "1") != "0":
            if warmed:
                print(f"  [warm] {warmed} extractions pré-chauffées (workers={workers})", flush=True)
            else:                       # pas silencieux : warm exige un cache LLM
                print(f"  [warm] no-op (workers={workers}) : BRAINMEM_LLM_CACHE requis "
                      f"pour bénéficier de la pré-chauffe parallèle", flush=True)
    ep2dia: dict[str, set] = {}        # episode_id -> {dia_id} (alias de fusion inclus)
    id2dia: dict[str, set] = {}        # id d'écriture témoin -> {dia_id}
    qcache: dict[str, object] = {}     # embedding de question mémoïsé (crédit gist symétrique)
    prev_epoch = sessions[0]["epoch"]
    turns_written = 0
    history: list[dict] = []

    for si, s in enumerate(sessions):
        clock.advance(max(0.0, s["epoch"] - prev_epoch))   # vrai écart inter-session
        prev_epoch = s["epoch"]
        for t in s["turns"]:
            raw = t["text"]                                  # texte sémantique
            content = f"[{s['date_time']}] {t['speaker']}: {raw}"  # décoré (stockage/extraction)
            # les DEUX bras embeddent le RAW (équité) ; le préfixe métadonnées
            # gonflerait la similarité et ferait sur-déclencher le gating (mesuré
            # 76% vs 2%). Le bio stocke/extrait le contenu décoré (grounding).
            cid = tem.write(raw)
            id2dia.setdefault(cid, set()).add(t["dia_id"])
            wr = bio.write(content, source_refs=[t["dia_id"]],
                           use_gating=True, reconsolidate=True, embed_text=raw)
            target = wr.episode_id if wr.written else wr.merged_into
            if target:                                       # crédit cible-de-fusion
                ep2dia.setdefault(target, set()).add(t["dia_id"])
            turns_written += 1
            clock.advance(5)                                 # ordre intra-session

        # gating sur l'index 0-based de session (indépendant de la numérotation
        # LoCoMo) : consolide bien APRÈS CHAQUE session au défaut (every=1).
        if do_consolidate and (si % consolidate_every == 0):
            bio.consolidate()                                # passe « sommeil »

        seen = s["session"]
        cohort = sorted((q for q in conv["qa"] if q["need"] <= seen),
                        key=lambda q: q["question"])
        brec, bhit, bprec, trec, thit = [], [], [], [], []
        be, te = [], []                                      # cohorte précoce fixe
        bcat, tcat = {}, {}
        for q in cohort:
            rb, hb, pb = _score_bio(bio, q, top_k, ep2dia, qcache)
            rt, ht = _score_tem(tem, q, top_k, id2dia)
            brec.append(rb); bhit.append(hb); bprec.append(pb)
            trec.append(rt); thit.append(ht)
            bcat.setdefault(q["cat"], []).append(rb)
            tcat.setdefault(q["cat"], []).append(rt)
            if q["need"] <= early:
                be.append(rb); te.append(rt)

        active = bio.episodic.active()
        summaries = bio.semantic.semantic_nodes(NodeType.SUMMARY)
        if os.environ.get("BRAINMEM_LOCOMO_VERBOSE", "1") != "0":
            print(f"  ..session {seen:2d}/{len(sessions)} | turns={turns_written:3d} "
                  f"| Qi={len(cohort):3d} | tem.rec={_mean(trec):.2f} "
                  f"bio.rec={_mean(brec):.2f} bio.prec={_mean(bprec):.2f} "
                  f"bio.active={len(active)}", flush=True)
        history.append({
            "session": seen, "n": len(cohort), "turns": turns_written,
            "bio": {"recall": _mean(brec), "hit": _mean(bhit), "prec": _mean(bprec),
                    "active": len(active), "summaries": len(summaries),
                    "store": len(active) + len(summaries),
                    "dup": _dup_rate([e.embedding for e in active]),
                    "early": _mean(be), "q": list(brec),    # recall PAR question (bootstrap)
                    "cat": {c: _mean(v) for c, v in bcat.items()}},
            "tem": {"recall": _mean(trec), "hit": _mean(thit),
                    "store": len(tem), "dup": _dup_rate(list(tem._embs.values())),
                    "early": _mean(te), "q": list(trec),    # même ordre de cohorte (apparié)
                    "cat": {c: _mean(v) for c, v in tcat.items()}},
        })
    return history


def _print_trajectory(conv, H, top_k, early) -> None:
    print(f"\n=== conv {conv['id']} | {conv['speakers']} | {len(conv['sessions'])} "
          f"sessions | {len(conv['qa'])} QA (+{len(conv['qa_adv'])} adv, "
          f"{conv['dropped']} sans evidence résoluble) ===")
    head = (f"{'sess':>4} {'n':>3} | {'t.rec':>5} {'t.store':>7} {'t.dup':>5} | "
            f"{'b.rec':>5} {'b.prec':>6} {'b.act':>5} {'b.sum':>5} {'b.dup':>5}")
    print(f"  [barème gist : {_GIST_CREDIT}]")
    print(head)
    print("-" * len(head))
    for h in H:
        b, t = h["bio"], h["tem"]
        print(f"{h['session']:4d} {h['n']:3d} | {t['recall']:5.2f} {t['store']:7d} "
              f"{t['dup']:5.2f} | {b['recall']:5.2f} {b.get('prec', 0.0):6.2f} "
              f"{b['active']:5d} {b['summaries']:5d} {b['dup']:5.2f}")
    f, l = H[0], H[-1]
    print(f"first→last recall@{top_k}: tem {f['tem']['recall']:.2f}→{l['tem']['recall']:.2f} "
          f"| bio {f['bio']['recall']:.2f}→{l['bio']['recall']:.2f} "
          f"(bio.prec {f['bio'].get('prec',0):.2f}→{l['bio'].get('prec',0):.2f})")
    print(f"first→last store:       tem {f['tem']['store']}→{l['tem']['store']} "
          f"| bio active {f['bio']['active']}→{l['bio']['active']}, "
          f"summaries {f['bio']['summaries']}→{l['bio']['summaries']}")
    print(f"first→last dup-rate:    tem {f['tem']['dup']:.2f}→{l['tem']['dup']:.2f} "
          f"| bio {f['bio']['dup']:.2f}→{l['bio']['dup']:.2f}")
    early_rows = [h for h in H if h["session"] >= early]
    if len(early_rows) >= 2:
        ef, el = early_rows[0], early_rows[-1]
        print(f"FIXED early-cohort (need≤{early}) recall@{top_k} — la vraie dégradation : "
              f"tem {ef['tem']['early']:.2f}→{el['tem']['early']:.2f} | "
              f"bio {ef['bio']['early']:.2f}→{el['bio']['early']:.2f}")
    cats = sorted({c for h in H for c in h["bio"]["cat"]})
    last = H[-1]
    perc = " ".join(f"c{c}:{last['bio']['cat'].get(c, 0):.2f}/{last['tem']['cat'].get(c, 0):.2f}"
                    for c in cats)
    print(f"final recall by category (bio/tem) [1=multihop 2=temporel 3=opendom 4=single]: {perc}")


def _slope(ys) -> float:
    return float(np.polyfit(np.arange(len(ys)), ys, 1)[0]) if len(ys) > 1 else 0.0


def bootstrap_ci(diffs, reps: int = 2000, ci: float = 0.95, seed: int = 1234):
    """IC bootstrap APPARIÉ sur la moyenne d'une liste de différences par-unité
    (p.ex. recall_bio(q) - recall_témoin(q), même question scorée des deux côtés).
    Tirages avec remise, graine FIXE -> reproductible. Retourne (point, lo, hi).
    Significatif (à ci) ssi lo et hi sont du même signe (l'IC exclut 0)."""
    a = np.asarray(list(diffs), dtype=float)
    if a.size == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, a.size, size=(reps, a.size))].mean(axis=1)
    lo = float(np.quantile(means, (1 - ci) / 2))
    hi = float(np.quantile(means, 1 - (1 - ci) / 2))
    return (float(a.mean()), lo, hi)


def main() -> None:
    cfg = config_from_env()
    emb = get_embedder(cfg)
    n = int(os.environ.get("BRAINMEM_LOCOMO_N", "1"))
    conv_ids = os.environ.get("BRAINMEM_LOCOMO_CONV_IDS")
    conv_ids = [int(x) for x in conv_ids.split(",")] if conv_ids else None
    max_sessions = os.environ.get("BRAINMEM_LOCOMO_SESSIONS")
    max_sessions = int(max_sessions) if max_sessions else None
    top_k = int(os.environ.get("BRAINMEM_LOCOMO_TOPK", "5"))
    cons_every = int(os.environ.get("BRAINMEM_LOCOMO_CONSOLIDATE_EVERY", "1"))
    do_cons = os.environ.get("BRAINMEM_LOCOMO_ABLATE_CONSOLIDATE", "0") != "1"
    early = int(os.environ.get("BRAINMEM_LOCOMO_EARLY", "3"))

    convs = locomo.load_conversations(conv_ids=conv_ids, n=n, max_sessions=max_sessions)
    print(f"LoCoMo longitudinal | convs={len(convs)} | embedder={cfg.embedder} "
          f"llm={cfg.llm} cache={cfg.llm_cache or 'none'} | consolidate={do_cons} "
          f"k={top_k}")

    grow_diffs, early_diffs = [], []
    pooled_bt, conv_dir = [], []        # Δ recall (bio-témoin) par question, pour bootstrap
    for conv in convs:
        H = run_conversation(conv, cfg, emb, top_k, cons_every, do_cons, early)
        _print_trajectory(conv, H, top_k, early)
        d = [b - t for b, t in zip(H[-1]["bio"]["q"], H[-1]["tem"]["q"])]   # état final
        pooled_bt.extend(d)
        conv_dir.append(1 if (sum(d) / len(d) if d else 0) > 0 else 0)
        # cohorte CROISSANTE (secondaire) : mélange dégradation + difficulté des
        # nouvelles questions ajoutées à chaque jalon -> pas un signal propre.
        gb = _slope([h["bio"]["recall"] for h in H])
        gt = _slope([h["tem"]["recall"] for h in H])
        grow_diffs.append(gb - gt)
        # cohorte PRÉCOCE FIXE (entête) : MÊMES questions re-scorées à chaque jalon
        # >= early -> le vrai signal « les souvenirs anciens se dégradent-ils ? ».
        er = [h for h in H if h["session"] >= early]
        if len(er) >= 2:
            eb = _slope([h["bio"]["early"] for h in er])
            et = _slope([h["tem"]["early"] for h in er])
            early_diffs.append(eb - et)
            print(f"slope recall@{top_k}: [FIXE] bio={eb:+.4f} tem={et:+.4f} "
                  f"diff={eb - et:+.4f} | [croissante] bio={gb:+.4f} tem={gt:+.4f}")
        else:
            print(f"slope recall@{top_k}: [croissante] bio={gb:+.4f} tem={gt:+.4f} "
                  f"(cohorte fixe indispo : trop peu de jalons)")

    def _report(name, diffs):
        if diffs:
            wins = sum(1 for d in diffs if d > 0)
            print(f"  [{name}] median(slope_bio - slope_tem)="
                  f"{statistics.median(diffs):+.4f} | bio meilleur dans {wins}/{len(diffs)}")

    print(f"\nAcross {len(convs)} conversation(s) :")
    _report("ENTÊTE cohorte fixe", early_diffs)
    _report("secondaire cohorte croissante", grow_diffs)
    # RÉCUP bio vs témoin à l'état final : IC95 bootstrap apparié par question (poolé).
    pt, lo, hi = bootstrap_ci(pooled_bt)
    sig = "SIGNIFICATIF" if (lo > 0 or hi < 0) else "non sig. (IC inclut 0)"
    print(f"  [RÉCUP bio-témoin, état final, {len(pooled_bt)} q sur {len(convs)} conv] "
          f"Δ={pt:+.3f}  IC95=[{lo:+.3f}, {hi:+.3f}]  {sig} | "
          f"bio>témoin dans {sum(conv_dir)}/{len(conv_dir)} conv")


if __name__ == "__main__":
    main()
