"""Récupération par similarité vectorielle (cosinus).

Les embeddings sont L2-normalisés -> cosinus = produit scalaire. Brute-force
numpy : suffisant pour le POC (le goulot est le LLM, pas ce calcul). On pourra
brancher FAISS/Qdrant derrière la même signature sans toucher au reste.
"""

from __future__ import annotations

import numpy as np


def vector_search(
    query: np.ndarray, ids: tuple[str, ...], matrix: np.ndarray, top_k: int
) -> list[tuple[str, float]]:
    if matrix.size == 0 or not ids:
        return []
    q = np.asarray(query, dtype=np.float32)
    sims = matrix @ q
    k = min(top_k, len(ids))
    # top-k partiel puis tri exact des k retenus
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(ids[i], float(sims[i])) for i in idx]
