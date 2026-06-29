"""Horloge injectable.

Toute la dynamique temporelle (décroissance, rafraîchissement, fenêtre de
reconsolidation) dépend du temps. Pour rendre ces dynamiques *testables et
déterministes*, on n'appelle jamais ``time.time()`` directement dans la logique
métier : on passe une ``Clock`` (callable ``() -> float`` en secondes).
"""

from __future__ import annotations

import time
from typing import Callable

Clock = Callable[[], float]


def system_clock() -> float:
    """Horloge réelle (secondes époque)."""
    return time.time()


class FakeClock:
    """Horloge déterministe pour les tests. ``now`` avance explicitement."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = float(start)

    def __call__(self) -> float:
        return self._t

    def advance(self, dt: float) -> float:
        self._t += float(dt)
        return self._t
