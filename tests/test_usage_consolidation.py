"""B2 — usage comme signal de CONSOLIDATION, pas de rang.

Invariants verrouillés :
  (1) DÉCOUPLAGE : avec `usage_drives_ranker=False`, une lecture-usage ne tisse PLUS
      aucune arête CO_RETRIEVAL -> le PPR ne voit que le graphe write-time (le canal
      DOMINANT du biais de popularité est coupé à la source). La comptabilité par trace
      (force/access_count) reste appliquée (la consolidation en a besoin).
  (2) PROPAGATION : sous propagation graph-locale (`refresh_propagate_hops>=1`), exercer
      un épisode rafraîchit la SURVIE de ses voisins par preuve partagée (passage ->
      phrase -> passage) ; à hops=0 le voisin n'est PAS touché (ablation décisive).
"""

from __future__ import annotations

import numpy as np

from brainmem.clock import FakeClock
from brainmem.config import Config
from brainmem.consolidation.worker import ConsolidationWorker
from brainmem.models import Episode, EdgeType
from brainmem.plasticity.hebbian import on_retrieval
from brainmem.stores.episodic import EpisodicStore
from brainmem.stores.semantic import SemanticStore

NOW = 1000.0


def _ep(eid: str, strength: float, access: int) -> Episode:
    return Episode(
        id=eid, content=eid,
        embedding=np.ones(4, dtype=np.float32), sparse_key=np.zeros(4, dtype=np.float32),
        strength=strength, access_count=access, last_access=NOW, created_at=0.0,
    )


def _coret_edges(g) -> int:
    return sum(1 for _, _, d in g.edges(data=True) if d.get("type") == EdgeType.CO_RETRIEVAL)


def test_usage_weaves_clique_by_default():
    """Comportement actuel : usage_drives_ranker=True tisse la clique co_retrieval."""
    sem = SemanticStore(FakeClock(NOW))
    cfg = Config()                                 # usage_drives_ranker True par défaut
    eps = [_ep("a", 0.5, 0), _ep("b", 0.5, 0), _ep("c", 0.5, 0)]
    on_retrieval(eps, sem, cfg, NOW)
    assert _coret_edges(sem.graph) > 0             # clique tissée (3 paires)
    for ep in eps:                                 # comptabilité par trace appliquée
        assert ep.access_count == 1


def test_usage_rank_inert_when_decoupled():
    """B2 : usage_drives_ranker=False -> AUCUNE arête co_retrieval (PPR = write-time
    pur), mais la force/access_count est TOUJOURS mise à jour (pour la consolidation)."""
    sem = SemanticStore(FakeClock(NOW))
    cfg = Config(); cfg.usage_drives_ranker = False
    eps = [_ep("a", 0.5, 0), _ep("b", 0.5, 0), _ep("c", 0.5, 0)]
    on_retrieval(eps, sem, cfg, NOW)
    assert _coret_edges(sem.graph) == 0            # canal dominant coupé à la source
    for ep in eps:                                 # consolidation toujours alimentée
        assert ep.access_count == 1
        assert ep.strength > 0.5                   # bump hebbien appliqué


def _store_with_shared_evidence():
    """Graine exercée + voisin faible partageant une phrase de preuve (CONTAINS)."""
    clock = FakeClock(NOW)
    epi = EpisodicStore(clock)
    sem = SemanticStore(clock)
    seed = _ep("seed", 0.5, 3)                     # exercé (access_count>=3) -> graine
    nb = _ep("nb", 0.1, 0)                          # voisin faible, NON exercé
    epi.add(seed); epi.add(nb)
    ph = sem.ensure_phrase("shared evidence", np.ones(4, dtype=np.float32))
    for ep in (seed, nb):                           # même phrase de preuve -> voisins
        sem.add_contains(sem.ensure_passage(ep.id), ph)
    cfg = Config()
    worker = ConsolidationWorker(epi, sem, None, None, cfg, clock)
    return epi, worker, cfg


def test_refresh_propagates_to_evidence_neighbour():
    """hops=1 : exercer `seed` élève la force du voisin `nb` qui partage la preuve."""
    epi, worker, cfg = _store_with_shared_evidence()
    cfg.refresh_propagate_hops = 1
    worker._refresh(NOW)
    assert epi.get("seed").strength > 0.5          # graine rafraîchie (high_value)
    assert epi.get("nb").strength > 0.1            # voisin protégé par propagation


def test_no_propagation_when_hops_zero():
    """Ablation décisive : hops=0 -> le voisin n'est PAS touché (le gain vient bien
    de la propagation graph-locale, pas du refresh direct ni de la pression)."""
    epi, worker, cfg = _store_with_shared_evidence()
    cfg.refresh_propagate_hops = 0
    worker._refresh(NOW)
    assert epi.get("seed").strength > 0.5          # graine toujours rafraîchie
    assert epi.get("nb").strength == 0.1           # voisin INCHANGÉ
