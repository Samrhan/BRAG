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
    # Comptabilité par trace : force + access_count + last_access. TOUJOURS appliquée
    # (la consolidation — prioritize/refresh/forget — la consomme), même quand l'usage
    # ne pilote PAS le rang (B2). Sous B2 + drop_strength_source, cette force ne touche
    # pas la fusion -> usage rank-inert, seul l'effet de consolidation subsiste.
    for ep in retrieved:
        decayed = decay.effective_strength(
            ep.strength, ep.last_access, now, config.decay_lambda
        )
        ep.strength = min(config.strength_max, decayed + config.hebbian_alpha)
        ep.access_count += 1
        ep.last_access = now

    # Tissage des arêtes co_retrieval (cliques) -> canal DOMINANT du biais de
    # popularité (clique exercée draine la masse PPR). Conditionné à `usage_drives_ranker`
    # (B2 : OFF -> le PPR ne voit que le graphe write-time, pas de clique d'usage).
    if not getattr(config, "usage_drives_ranker", True):
        return
    for a, b in combinations(retrieved, 2):
        # ordre canonique -> une seule arête co_retrieval par paire
        x, y = sorted((a.id, b.id))
        semantic_store.ensure_passage(x)
        semantic_store.ensure_passage(y)
        semantic_store.reinforce_edge(
            "ps:" + x, "ps:" + y, EdgeType.CO_RETRIEVAL, config.hebbian_lr
        )
