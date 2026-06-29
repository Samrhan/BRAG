"""Diagnostic : d'où vient le score du système graphe ? (contribution des sources)

On indexe le corpus UNE fois, puis on évalue le Recall@5 du système sous plusieurs
pondérations de fusion (vecteur / PPR / force). Objectif : comprendre si le PPR
aide ou nuit, et trouver un réglage où le graphe >= vecteur pur.

    BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama BRAINMEM_QA_SAMPLE=10 \
        python eval/diagnose_fusion.py
"""

from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from brainmem import Orchestrator                  # noqa: E402
from brainmem.baseline import VectorRAG            # noqa: E402
from brainmem.encoding.embeddings import get_embedder  # noqa: E402
from benchmark_qa import config_from_env, load_dataset  # noqa: E402

K = 5

WEIGHT_SETS = {
    "vector-only":            {"vector": 1.0, "ppr": 0.0, "strength": 0.0},
    "ppr-only":               {"vector": 0.0, "ppr": 1.0, "strength": 0.0},
    "v1 p1 s0.4 (équipoids)": {"vector": 1.0, "ppr": 1.0, "strength": 0.4},
    "v1 p0.5 s0.2":           {"vector": 1.0, "ppr": 0.5, "strength": 0.2},
    "v1 p0.25 s0.2 (défaut)": {"vector": 1.0, "ppr": 0.25, "strength": 0.2},
}


def recall_at_k(retrieved: list[str], gold: list[str]) -> float:
    g = set(gold)
    return len(set(retrieved[:K]) & g) / len(g) if g else 0.0


def main() -> None:
    cfg = config_from_env()
    embedder = get_embedder(cfg)
    name, corpus, qa = load_dataset()
    print(f"dataset: {name} | embedder={cfg.embedder} llm={cfg.llm} "
          f"cache={cfg.llm_cache or 'none'}")

    baseline = VectorRAG(embedder)
    orc = Orchestrator(cfg, embedder=embedder)
    for i, p in enumerate(corpus):
        baseline.write(p)
        orc.write(p, use_gating=False, reconsolidate=False)
        if (i + 1) % 25 == 0:
            print(f"  indexé {i + 1}/{len(corpus)}", flush=True)

    bvec = sum(recall_at_k(baseline.read(q, K), g) for q, g in qa) / len(qa)
    print(f"\ntémoin VectorRAG       Recall@5 = {bvec:.3f}")
    print(f"{'fuse weights (graphe)':24} {'Recall@5':>9}")
    for name, w in WEIGHT_SETS.items():
        orc.config.fuse_weights = w
        gr = sum(
            recall_at_k([it.content for it in orc.read(q, K).items], g)
            for q, g in qa
        ) / len(qa)
        flag = "  <- >= témoin" if gr >= bvec else ""
        print(f"{name:24} {gr:9.3f}{flag}")


if __name__ == "__main__":
    main()
