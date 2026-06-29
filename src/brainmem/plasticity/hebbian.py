"""Renforcement hebbien (doc 01 §2, doc 02 §7.1).

« Fire together, wire together. » À chaque récupération :
- on matérialise la décroissance de la trace puis on la renforce (``+ALPHA``),
  on incrémente ``access_count`` et on rafraîchit ``last_access`` ;
- pour chaque paire de traces co-récupérées, on renforce l'arête ``co_retrieval``
  (créée si absente) à saturation douce : ``w += LR * (1 - w)``.

Le graphe s'auto-organise autour de ce qui est réellement utilisé.
"""

from __future__ import annotations

from itertools import combinations

from ..models import Edge, EdgeType
from . import decay


def on_retrieval(retrieved, semantic_store, config, now: float) -> None:
    for ep in retrieved:
        decayed = decay.effective_strength(
            ep.strength, ep.last_access, now, config.decay_lambda
        )
        ep.strength = min(config.strength_max, decayed + config.hebbian_alpha)
        ep.access_count += 1
        ep.last_access = now

    for a, b in combinations(retrieved, 2):
        # ordre canonique -> une seule arête co_retrieval par paire
        x, y = sorted((a.id, b.id))
        semantic_store.ensure_passage(x)
        semantic_store.ensure_passage(y)
        semantic_store.reinforce_edge(
            "ps:" + x, "ps:" + y, EdgeType.CO_RETRIEVAL, config.hebbian_lr
        )
