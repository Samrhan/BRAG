"""brainmem — couche mémoire bio-inspirée pour RAG.

Voir ``docs/01-neurosciences-memoire.md`` (le « pourquoi ») et
``docs/02-plan-implementation.md`` (le « comment »).

Principe de conception central (issu de la dissociation engramme/poids, doc 01 §1) :
on sépare strictement l'*index/identité* d'une mémoire de son *contenu/force*.
"""

from .config import Config
from .orchestrator import Orchestrator

__all__ = ["Config", "Orchestrator"]
__version__ = "0.2.0"
