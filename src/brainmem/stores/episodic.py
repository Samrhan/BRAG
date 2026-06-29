"""Store épisodique = hippocampe (doc 01 §3, doc 02 §4).

Journal append-only des interactions brutes. Écriture immédiate, clé séparée par
motif. Source de vérité en mémoire (dict) pour la vitesse d'expérimentation ;
persistance SQLite optionnelle (``save``/``load``) pour le local-first.

Garde-fous :
- on ne mute jamais ``content`` (réversibilité) ;
- l'oubli *archive* (réversible), il ne ``del`` jamais ;
- la matrice d'embeddings est dérivée (cache invalidé à l'écriture).
"""

from __future__ import annotations

import sqlite3
from typing import Iterator, Optional

import numpy as np

from ..clock import Clock, system_clock
from ..models import Episode


class EpisodicStore:
    def __init__(self, clock: Clock = system_clock) -> None:
        self._clock = clock
        self._items: dict[str, Episode] = {}
        self._matrix_cache: Optional[tuple[tuple[str, ...], np.ndarray]] = None

    # --- écriture ------------------------------------------------------------
    def add(self, ep: Episode) -> Episode:
        if ep.created_at == 0.0:
            ep.created_at = self._clock()
        if ep.last_access == 0.0:
            ep.last_access = ep.created_at
        self._items[ep.id] = ep
        self._invalidate()
        return ep

    def get(self, ep_id: str) -> Optional[Episode]:
        return self._items.get(ep_id)

    def archive(self, ep_id: str) -> bool:
        """Oubli réversible : sort l'épisode de l'ensemble actif sans le détruire."""
        ep = self._items.get(ep_id)
        if ep is None or ep.archived:
            return False
        ep.archived = True
        self._invalidate()
        return True

    def unarchive(self, ep_id: str) -> bool:
        ep = self._items.get(ep_id)
        if ep is None or not ep.archived:
            return False
        ep.archived = False
        self._invalidate()
        return True

    # --- lecture -------------------------------------------------------------
    def all(self, include_archived: bool = True) -> list[Episode]:
        if include_archived:
            return list(self._items.values())
        return [e for e in self._items.values() if not e.archived]

    def active(self) -> list[Episode]:
        return self.all(include_archived=False)

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, ep_id: object) -> bool:
        return ep_id in self._items

    def __iter__(self) -> Iterator[Episode]:
        return iter(self._items.values())

    def embedding_matrix(self) -> tuple[tuple[str, ...], np.ndarray]:
        """(ids, matrice (n, dim)) des épisodes ACTIFS, pour la recherche vectorielle."""
        if self._matrix_cache is None:
            active = self.active()
            if active:
                ids = tuple(e.id for e in active)
                mat = np.vstack([e.embedding for e in active]).astype(np.float32)
            else:
                ids, mat = tuple(), np.zeros((0, 0), dtype=np.float32)
            self._matrix_cache = (ids, mat)
        return self._matrix_cache

    def _invalidate(self) -> None:
        self._matrix_cache = None

    # --- persistance SQLite (réversibilité / local-first) --------------------
    def save(self, path: str) -> None:
        con = sqlite3.connect(path)
        try:
            con.execute("DROP TABLE IF EXISTS episodes")
            con.execute(
                """CREATE TABLE episodes (
                    id TEXT PRIMARY KEY, content TEXT,
                    embedding BLOB, emb_dim INTEGER,
                    sparse_key BLOB, sparse_dim INTEGER,
                    salience REAL, strength REAL, access_count INTEGER,
                    last_access REAL, created_at REAL,
                    consolidated INTEGER, archived INTEGER,
                    source_refs TEXT, gist_refs TEXT
                )"""
            )
            rows = []
            for e in self._items.values():
                emb = np.asarray(e.embedding, dtype=np.float32)
                spk = np.asarray(e.sparse_key, dtype=np.float32)
                rows.append(
                    (
                        e.id, e.content, emb.tobytes(), emb.shape[0],
                        spk.tobytes(), spk.shape[0], e.salience, e.strength,
                        e.access_count, e.last_access, e.created_at,
                        int(e.consolidated), int(e.archived),
                        ",".join(e.source_refs), ",".join(e.gist_refs),
                    )
                )
            con.executemany(
                "INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows
            )
            con.commit()
        finally:
            con.close()

    def load(self, path: str) -> None:
        con = sqlite3.connect(path)
        try:
            cur = con.execute("SELECT * FROM episodes")
            cols = [d[0] for d in cur.description]
            for raw in cur.fetchall():
                r = dict(zip(cols, raw))
                ep = Episode(
                    id=r["id"], content=r["content"],
                    embedding=np.frombuffer(r["embedding"], dtype=np.float32).copy(),
                    sparse_key=np.frombuffer(r["sparse_key"], dtype=np.float32).copy(),
                    salience=r["salience"], strength=r["strength"],
                    access_count=r["access_count"], last_access=r["last_access"],
                    created_at=r["created_at"], consolidated=bool(r["consolidated"]),
                    archived=bool(r["archived"]),
                    source_refs=[x for x in r["source_refs"].split(",") if x],
                    gist_refs=[x for x in r["gist_refs"].split(",") if x],
                )
                self._items[ep.id] = ep
            self._invalidate()
        finally:
            con.close()
