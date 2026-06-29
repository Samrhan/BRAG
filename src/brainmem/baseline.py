"""RAG vectoriel pur = le TÉMOIN (doc 02 §6).

Index figé : chunk -> embed -> top-k cosinus. Aucune structure relationnelle,
aucune dynamique temporelle. Sert de point de comparaison : le système
bio-inspiré doit faire au moins aussi bien sur le multi-saut, et mieux sur le
long terme (le témoin se dégrade quand le corpus grossit).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .models import new_id
from .retrieval.vector import vector_search


class VectorRAG:
    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self._texts: dict[str, str] = {}
        self._embs: dict[str, np.ndarray] = {}
        self._cache: Optional[tuple[tuple[str, ...], np.ndarray]] = None

    def write(self, content: str) -> str:
        cid = new_id()
        self._texts[cid] = content
        self._embs[cid] = self.embedder.encode([content])[0]
        self._cache = None
        return cid

    def _matrix(self):
        if self._cache is None:
            if self._embs:
                ids = tuple(self._embs)
                mat = np.vstack([self._embs[i] for i in ids]).astype(np.float32)
            else:
                ids, mat = tuple(), np.zeros((0, 0), dtype=np.float32)
            self._cache = (ids, mat)
        return self._cache

    def read(self, query: str, top_k: int = 5, with_ids: bool = False):
        q = self.embedder.encode([query])[0]
        ids, mat = self._matrix()
        hits = vector_search(q, ids, mat, top_k)
        if with_ids:                       # (id, texte) -> scoring par INSTANCE
            return [(i, self._texts[i]) for i, _ in hits]
        return [self._texts[i] for i, _ in hits]

    def __len__(self) -> int:
        return len(self._texts)
