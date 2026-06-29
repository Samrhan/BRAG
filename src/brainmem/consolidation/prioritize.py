"""Priorisation du rejeu (doc 01 §5, doc 02 §8.1).

Le rejeu hippocampique est *priorisé* : on ne re-traite pas tout uniformément, on
sélectionne les expériences saillantes / utiles / fréquentes / récemment
surprenantes.

``priority = w_sal*salience + w_util*utility + w_freq*frequency + w_surp*recent_surprise``

- ``salience``  : surprise à l'encodage (fixe).
- ``frequency`` : nb d'accès, borné en [0,1].
- ``utility``   : fréquence × récence d'accès.
- ``recent_surprise`` : saillance pondérée par la récence (saillant ET encore frais).
"""

from __future__ import annotations

import math


def priority(ep, now: float, config) -> float:
    w = config.prioritize_weights
    recency = math.exp(-config.decay_lambda * max(0.0, now - ep.last_access))
    frequency = 1.0 - math.exp(-ep.access_count / 3.0)
    utility = frequency * recency
    recent_surprise = ep.salience * recency
    return (
        w.get("salience", 0.0) * ep.salience
        + w.get("utility", 0.0) * utility
        + w.get("frequency", 0.0) * frequency
        + w.get("surprise", 0.0) * recent_surprise
    )


def select(episodes, now: float, config, limit: int | None = None) -> list:
    """Épisodes triés par priorité décroissante (les plus saillants d'abord)."""
    ranked = sorted(episodes, key=lambda e: priority(e, now, config), reverse=True)
    if limit is not None:
        return ranked[:limit]
    return ranked
