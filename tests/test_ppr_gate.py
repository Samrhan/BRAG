"""Gate co_retrieval query-conditionnel dans le PPR (contre le biais de popularité).

Invariants (enquête grounded) : (1) sans arête co_retrieval, le gate est INERTE
(bit-à-bit == PPR global -> ne casse pas le gain multi-saut/temporel) ; (2) avec une
clique co_retrieval exercée, le gate RÉDUIT le drain PPR qu'elle exerce sur une preuve
non-exercée.
"""

from __future__ import annotations

import networkx as nx

from brainmem.models import EdgeType
from brainmem.retrieval.ppr import personalized_pagerank


def _graph() -> nx.DiGraph:
    g = nx.DiGraph()
    for p, ep in [("ps:B", "epB"), ("ps:A", "epA"), ("ps:X", "epX")]:
        g.add_node(p, kind="passage", episode_id=ep)
    for ph in ["ph:hub", "ph:bsig", "ph:asig"]:
        g.add_node(ph, kind="phrase")
    # CONTAINS : passage -> phrase. hub partagé par A/B/X ; bsig propre à B ; asig à A.
    for ps, ph in [("ps:B", "ph:hub"), ("ps:B", "ph:bsig"), ("ps:A", "ph:hub"),
                   ("ps:A", "ph:asig"), ("ps:X", "ph:hub")]:
        g.add_edge(ps, ph, type=EdgeType.CONTAINS, weight=1.0)
    return g


def test_gate_inert_without_coretrieval():
    g = _graph()                                  # aucune arête co_retrieval
    seeds = {"ph:hub": 0.5, "ph:bsig": 0.5}
    off = personalized_pagerank(g, seeds, 0.85, gate=False)
    on = personalized_pagerank(g, seeds, 0.85, gate=True)
    assert set(off) == set(on)
    for k in off:                                  # bit-à-bit -> ne casse pas le +0.08
        assert abs(off[k] - on[k]) < 1e-12


def test_gate_reduces_exercised_clique_drain():
    g = _graph()
    # clique co_retrieval exercée A<->X (l'usage les a co-récupérés, w saturé)
    g.add_edge("ps:A", "ps:X", type=EdgeType.CO_RETRIEVAL, weight=0.9)
    g.add_edge("ps:X", "ps:A", type=EdgeType.CO_RETRIEVAL, weight=0.9)
    seeds = {"ph:hub": 0.5, "ph:bsig": 0.5}        # requête vise B (bsig) + hub partagé
    off = personalized_pagerank(g, seeds, 0.85, gate=False)
    on = personalized_pagerank(g, seeds, 0.85, gate=True)
    # le gate atténue la clique non-pertinente -> B (preuve non-exercée) garde + de masse
    assert on["ps:B"] > off["ps:B"]
    # ... et la clique exercée en capte moins
    assert on["ps:A"] < off["ps:A"]
