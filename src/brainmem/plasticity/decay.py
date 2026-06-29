"""Décroissance des forces (doc 01 §2, doc 02 §7.2).

``strength *= exp(-lambda * dt)`` où ``dt`` est le temps écoulé depuis le dernier
« contact » de la trace (récupération ou rafraîchissement). Ce qui sert reste
fort, ce qui ne sert pas s'efface lentement.

Choix de conception : la décroissance est **paresseuse** (calculée à la lecture
via ``effective_strength``), on ne mute pas en masse à chaque tick. ``last_access``
fait office d'horodatage « as-of » : il est mis à jour à chaque récupération et à
chaque rafraîchissement, jamais par une simple passe de décroissance — ainsi la
récence reste exploitable par la priorisation.
"""

from __future__ import annotations

import math


def effective_strength(
    strength: float, last_access: float, now: float, lambda_: float
) -> float:
    dt = max(0.0, now - last_access)
    if dt <= 0 or lambda_ <= 0:
        return strength
    return strength * math.exp(-lambda_ * dt)


def effective(ep, now: float, lambda_: float) -> float:
    return effective_strength(ep.strength, ep.last_access, now, lambda_)
