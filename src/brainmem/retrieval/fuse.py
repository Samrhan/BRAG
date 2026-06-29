"""Fusion des scores multi-source (vecteur + PPR + force + ...).

Chaque source produit une liste (id, score) sur des échelles DIFFÉRENTES et avec
des CARDINALITÉS différentes (le PPR peut ne ramener qu'un passage, le vecteur en
ramène beaucoup). Une normalisation min-max par source est fragile : une source à
un seul élément verrait son unique hit promu à 1.0 quelle que soit sa pertinence
absolue, et dominerait la fusion.

On utilise donc la **Reciprocal Rank Fusion** (RRF), robuste à l'échelle et à la
cardinalité : un id contribue ``w_source / (K + rang)`` où ``rang`` est sa position
(1-based) dans la source. Un id absent d'une source contribue 0.
"""

from __future__ import annotations

RRF_K = 60  # constante standard ; amortit l'influence des rangs élevés


def _ranks(pairs: list[tuple[str, float]]) -> dict[str, int]:
    """Rang par compétition (1,2,2,4) : les scores égaux PARTAGENT un rang. Ainsi
    une source uniforme (p.ex. forces toutes égales) contribue identiquement à
    tous les candidats — pas de bruit de classement arbitraire sur les ex aequo."""
    ordered = sorted(pairs, key=lambda x: -x[1])
    ranks: dict[str, int] = {}
    last_score: float | None = None
    last_rank = 0
    for pos, (i, s) in enumerate(ordered, start=1):
        if last_score is None or s < last_score:
            last_rank, last_score = pos, s
        ranks[i] = last_rank
    return ranks


def fuse(
    sources: dict[str, list[tuple[str, float]]],
    weights: dict[str, float],
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    ranks = {name: _ranks(pairs) for name, pairs in sources.items()}
    all_ids: set[str] = set()
    for d in ranks.values():
        all_ids |= set(d)

    fused: list[tuple[str, float]] = []
    for i in all_ids:
        total = 0.0
        for name, ranked in ranks.items():
            if i in ranked:
                total += weights.get(name, 0.0) / (RRF_K + ranked[i])
        fused.append((i, total))
    fused.sort(key=lambda x: -x[1])
    return fused[:top_k] if top_k is not None else fused
