"""Clé éparse = séparation de motif (doc 01 §1/§6, gyrus denté).

On projette l'embedding dense dans un espace haute dimension via une matrice
aléatoire FIGÉE (seed déterministe), puis on ne garde que les ``active`` plus
fortes composantes (winner-take-all). Résultat : un code épars, distribué, qui
orthogonalise les entrées proches et limite les interférences entre souvenirs
voisins. L'éparsité donne une grande capacité.

On expose ``sparse_overlap`` (recouvrement des supports) pour la séparation à
l'écriture si on en a besoin plus tard.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def _projection(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    """Matrice de projection aléatoire gaussienne, mise en cache (déterministe)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((in_dim, out_dim)).astype(np.float32)


def sparse_key(
    dense: np.ndarray, out_dim: int = 2048, active: int = 64, seed: int = 1234
) -> np.ndarray:
    """Code épars (float32, ``out_dim`` dont ``active`` non nuls)."""
    dense = np.asarray(dense, dtype=np.float32).ravel()
    proj = _projection(dense.shape[0], out_dim, seed)
    projected = dense @ proj
    out = np.zeros(out_dim, dtype=np.float32)
    if active >= out_dim:
        # pas d'éparsification possible : on renvoie quand même un vecteur
        # L2-normalisé, cohérent avec les autres chemins (norme unitaire).
        norm = np.linalg.norm(projected)
        return (projected / norm).astype(np.float32) if norm > 0 else projected.astype(np.float32)
    # top-`active` par magnitude
    idx = np.argpartition(np.abs(projected), out_dim - active)[-active:]
    out[idx] = projected[idx]
    norm = np.linalg.norm(out)
    if norm > 0:
        out /= norm
    return out


def sparse_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Recouvrement des supports (Jaccard des dimensions actives), 0..1."""
    sa = set(np.nonzero(a)[0].tolist())
    sb = set(np.nonzero(b)[0].tolist())
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
