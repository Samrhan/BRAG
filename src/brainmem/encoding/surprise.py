"""Gating par la surprise / nouveauté (doc 01 §9, doc 02 §7.3).

Boucle hippocampe-VTA : la nouveauté filtre ce qui entre en mémoire longue et
fixe la force initiale de la trace. Calcul :

- v1 : ``surprise = 1 - max_cosine_similarity(item, mémoire_existante)``.
- v2 (optionnel) : combiner avec un score d'importance fourni par le LLM.

Décision : si ``surprise < seuil`` -> ne pas écrire (la mémoire proche absorbe).
La force initiale de la trace écrite est proportionnelle à la surprise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..retrieval.vector import vector_search


@dataclass
class GateDecision:
    write: bool
    surprise: float
    initial_strength: float
    nearest_id: Optional[str]
    nearest_sim: float


def surprise_score(item: np.ndarray, neighbor_matrix: np.ndarray) -> float:
    if neighbor_matrix.size == 0:
        return 1.0  # rien à quoi comparer -> tout nouveau
    sims = neighbor_matrix @ np.asarray(item, dtype=np.float32)
    return float(max(0.0, min(1.0, 1.0 - float(sims.max()))))


def gate(
    config,
    item_embedding: np.ndarray,
    item_text: str,
    episodic_store,
    llm=None,
) -> GateDecision:
    ids, matrix = episodic_store.embedding_matrix()
    nearest_id, nearest_sim = None, 0.0
    if matrix.size:
        top = vector_search(item_embedding, ids, matrix, 1)
        if top:
            nearest_id, nearest_sim = top[0]

    surprise = surprise_score(item_embedding, matrix)

    score = surprise
    if config.surprise_use_llm and llm is not None:
        neighbor_texts = []
        if nearest_id is not None:
            ep = episodic_store.get(nearest_id)
            if ep is not None:
                neighbor_texts = [ep.content]
        importance = llm.score_importance(item_text, neighbor_texts)
        score = 0.5 * surprise + 0.5 * importance

    write = score >= config.surprise_threshold
    initial_strength = max(config.min_initial_strength, score)
    return GateDecision(write, surprise, initial_strength, nearest_id, nearest_sim)
