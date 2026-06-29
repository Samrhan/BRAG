"""Benchmark longitudinal — LE critère central (doc 02 §8, §10, Stage 2).

Aucun benchmark existant ne mesure si une mémoire « s'améliore avec l'usage ». On
le construit : un flux d'interactions dans le temps (corpus croissant, doublons,
faits qui évoluent et se contredisent). On compare la TRAJECTOIRE du système
bio-inspiré à celle du RAG témoin.

On mesure à chaque round :
- précision de récupération (hit@k sur la réponse correcte/à jour) ;
- taille du store (proxy du coût par requête : moins d'items à fouiller) ;
- taux de doublons (collisions/bruit).

Attendu : le témoin empile tout (store ↑, doublons ↑, précision se dégrade quand
le fait évolue) ; le bio-inspiré filtre par surprise, met à jour par
reconsolidation, compresse par consolidation (store plat, doublons bas,
précision tenue/▲).

    python eval/benchmark_longitudinal.py

Chiffres jouets/HashingEmbedder => ILLUSTRATIFS (cf. README datasets).
"""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from brainmem import Config, Orchestrator           # noqa: E402
from brainmem.baseline import VectorRAG             # noqa: E402
from brainmem.clock import FakeClock                # noqa: E402
from brainmem.encoding.embeddings import get_embedder  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from datasets import toy                            # noqa: E402

TOP_K = 5


def config_from_env() -> Config:
    """Choix des fournisseurs à l'exécution (cf. benchmark_qa)."""
    cfg = Config()
    cfg.embedder = os.environ.get("BRAINMEM_EMBEDDER", cfg.embedder)
    cfg.llm = os.environ.get("BRAINMEM_LLM", cfg.llm)
    cfg.ollama_model = os.environ.get("BRAINMEM_OLLAMA_MODEL", cfg.ollama_model)
    cfg.ollama_embed_model = os.environ.get("BRAINMEM_OLLAMA_EMBED", cfg.ollama_embed_model)
    cfg.ollama_host = os.environ.get("BRAINMEM_OLLAMA_HOST", cfg.ollama_host)
    cfg.llm_cache = os.environ.get("BRAINMEM_LLM_CACHE", cfg.llm_cache)
    cfg.warm_extract_workers = int(os.environ.get("BRAINMEM_WARM_WORKERS",
                                                  cfg.warm_extract_workers))
    _gate = os.environ.get("BRAINMEM_PPR_COGATE")        # surcharge SEULEMENT si présent
    if _gate is not None:                                # (sinon le défaut config tient)
        cfg.ppr_coretrieval_gate = _gate == "1"
    _ds = os.environ.get("BRAINMEM_DROP_STRENGTH")
    if _ds is not None:
        cfg.drop_strength_source = _ds == "1"
    _cs = os.environ.get("BRAINMEM_PPR_COSCALE")         # A1 synaptic scaling
    if _cs is not None:
        cfg.ppr_coretrieval_scale = _cs == "1"
    _cb = os.environ.get("BRAINMEM_CORET_BUDGET")
    if _cb is not None:
        cfg.coret_budget = float(_cb)
    _udr = os.environ.get("BRAINMEM_USAGE_DRIVES_RANKER")  # B2 : découplage du ranker
    if _udr is not None:
        cfg.usage_drives_ranker = _udr == "1"
    _rh = os.environ.get("BRAINMEM_REFRESH_HOPS")        # B2 : propagation graph-locale
    if _rh is not None:
        cfg.refresh_propagate_hops = int(_rh)
    _rp = os.environ.get("BRAINMEM_REFRESH_PROPAGATE")
    if _rp is not None:
        cfg.refresh_propagate = float(_rp)
    route = os.environ.get("BRAINMEM_ROUTE_HEURISTIC")
    if route is not None:
        cfg.route_to_heuristic = tuple(t for t in route.split(",") if t)
    return cfg


def _hit(passages: list[str], gold_substr: str) -> float:
    g = gold_substr.lower()
    return 1.0 if any(g in p.lower() for p in passages) else 0.0


def _dup_rate(embs: list[np.ndarray], thresh: float = 0.95) -> float:
    if len(embs) < 2:
        return 0.0
    mat = np.vstack(embs)
    sims = mat @ mat.T
    np.fill_diagonal(sims, 0.0)
    dup = (sims >= thresh).any(axis=1).sum()
    return float(dup) / len(embs)


def run() -> list[dict]:
    config = config_from_env()
    embedder = get_embedder(config)
    clock = FakeClock(1_000.0)

    baseline = VectorRAG(embedder)
    bio = Orchestrator(config, embedder=embedder, clock=clock)

    history = []
    for rnd in toy.longitudinal_scenario():
        for passage in rnd.adds:
            baseline.write(passage)
            bio.write(passage)          # gating + reconsolidation actifs
            clock.advance(5)
        # « sommeil » : le bio consolide (compresse doublons, abstrait le gist)
        bio.consolidate()
        clock.advance(60)

        # --- mesures ---
        b_hits, g_hits = [], []
        for q, gold in rnd.queries:
            b_hits.append(_hit(baseline.read(q, TOP_K), gold))
            g_hits.append(_hit([it.content for it in bio.read(q, TOP_K).items], gold))

        b_embs = list(baseline._embs.values())
        bio_embs = [e.embedding for e in bio.episodic.active()]

        history.append({
            "round": rnd.label,
            "baseline": {
                "precision": float(np.mean(b_hits)),
                "store": len(baseline),
                "dup_rate": _dup_rate(b_embs),
            },
            "bio": {
                "precision": float(np.mean(g_hits)),
                "store": len(bio.episodic.active()),
                "summaries": len(bio.semantic.semantic_nodes()),
                "dup_rate": _dup_rate(bio_embs),
            },
        })
    return history


def main() -> None:
    history = run()
    print("Benchmark longitudinal — trajectoire TÉMOIN vs bio-inspiré\n")
    head = f"{'round':28} {'b.prec':>6} {'b.store':>7} {'b.dup':>6} | {'g.prec':>6} {'g.store':>7} {'g.dup':>6}"
    print(head)
    print("-" * len(head))
    for h in history:
        b, g = h["baseline"], h["bio"]
        print(f"{h['round']:28} {b['precision']:6.2f} {b['store']:7d} {b['dup_rate']:6.2f} | "
              f"{g['precision']:6.2f} {g['store']:7d} {g['dup_rate']:6.2f}")

    first, last = history[0], history[-1]
    print("\nLecture du critère central (le bio doit tenir/▲ pendant que le témoin grossit) :")
    print(f"  store    témoin {first['baseline']['store']}→{last['baseline']['store']}  | "
          f"bio {first['bio']['store']}→{last['bio']['store']}")
    print(f"  doublons témoin {first['baseline']['dup_rate']:.2f}→{last['baseline']['dup_rate']:.2f}  | "
          f"bio {first['bio']['dup_rate']:.2f}→{last['bio']['dup_rate']:.2f}")
    print(f"  précis.  témoin {first['baseline']['precision']:.2f}→{last['baseline']['precision']:.2f}  | "
          f"bio {first['bio']['precision']:.2f}→{last['bio']['precision']:.2f}")


if __name__ == "__main__":
    main()
