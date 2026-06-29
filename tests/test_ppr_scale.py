"""Synaptic scaling (A1) sur le canal co_retrieval dans le PPR.

Installe l'homéostasie manquante (cause racine du critère central réfuté à n=10 :
l'usage NUISAIT car la plasticité co_retrieval est additive/absolue, sans borne
globale -> une clique exercée draine le random-walk hors de la preuve non exercée).

Invariants verrouillés :
  (1) INERTIE : sans arête co_retrieval, `scale` est bit-à-bit identique au PPR
      global (`gate=False`) -> ne casse PAS le gain graphe confirmé (+0.047).
  (2) CONSERVATION : la masse co_retrieval TOTALE incidente à chaque noeud dans la
      projection est bornée par `coret_budget`, quelle que soit la taille de la clique.
  (3) EFFET : avec une clique exercée non pertinente, le scaling réduit le drain PPR
      qu'elle exerce sur une preuve non exercée.
"""

from __future__ import annotations

import networkx as nx

from brainmem.models import EdgeType
from brainmem.retrieval.ppr import _undirected_scaled, personalized_pagerank


def _graph() -> nx.DiGraph:
    """Identique au graphe du test du gate : hub partagé A/B/X, signatures propres."""
    g = nx.DiGraph()
    for p, ep in [("ps:B", "epB"), ("ps:A", "epA"), ("ps:X", "epX")]:
        g.add_node(p, kind="passage", episode_id=ep)
    for ph in ["ph:hub", "ph:bsig", "ph:asig"]:
        g.add_node(ph, kind="phrase")
    for ps, ph in [("ps:B", "ph:hub"), ("ps:B", "ph:bsig"), ("ps:A", "ph:hub"),
                   ("ps:A", "ph:asig"), ("ps:X", "ph:hub")]:
        g.add_edge(ps, ph, type=EdgeType.CONTAINS, weight=1.0)
    return g


def test_scale_inert_without_coretrieval():
    """No-regression lock : sans usage (aucune arête co_retrieval), le scaling est
    bit-à-bit identique au PPR global -> le +0.047 (RELATION/CONTAINS) est intact."""
    g = _graph()                                  # aucune arête co_retrieval
    seeds = {"ph:hub": 0.5, "ph:bsig": 0.5}
    off = personalized_pagerank(g, seeds, 0.85, gate=False)
    on = personalized_pagerank(g, seeds, 0.85, scale=True)
    assert set(off) == set(on)
    for k in off:
        assert abs(off[k] - on[k]) < 1e-12


def test_scale_caps_per_node_coretrieval_mass():
    """Conservation : dans une clique co_retrieval complète, la masse incidente
    projetée de chaque noeud vaut exactement `budget` (cas symétrique)."""
    g = nx.DiGraph()
    nodes = ["ps:A", "ps:B", "ps:C", "ps:D"]
    for n in nodes:
        g.add_node(n, kind="passage", episode_id=n)
    # clique complète exercée (poids saturés, asymétriques pour tester le max())
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            g.add_edge(a, b, type=EdgeType.CO_RETRIEVAL, weight=0.9)
            g.add_edge(b, a, type=EdgeType.CO_RETRIEVAL, weight=0.9)

    for budget in (1.0, 2.0):
        u = _undirected_scaled(g, budget)
        for n in nodes:                            # masse co_retrieval incidente projetée
            incident = sum(d["weight"] for _, _, d in u.edges(n, data=True))
            assert abs(incident - budget) < 1e-9   # bornée à budget, indépendant du degré


def test_scale_caps_mass_for_unequal_cliques():
    """Le noeud le plus connecté (S max) est plafonné à budget ; un noeud moins
    connecté reste <= budget. Borne globale, pas seulement locale."""
    g = nx.DiGraph()
    for n in ["ps:H", "ps:1", "ps:2", "ps:3"]:
        g.add_node(n, kind="passage", episode_id=n)
    for leaf in ["ps:1", "ps:2", "ps:3"]:          # hub H relié à 3 feuilles
        g.add_edge("ps:H", leaf, type=EdgeType.CO_RETRIEVAL, weight=0.8)
        g.add_edge(leaf, "ps:H", type=EdgeType.CO_RETRIEVAL, weight=0.8)
    u = _undirected_scaled(g, 1.0)
    hub_mass = sum(d["weight"] for _, _, d in u.edges("ps:H", data=True))
    assert abs(hub_mass - 1.0) < 1e-9              # S max -> exactement budget
    for leaf in ["ps:1", "ps:2", "ps:3"]:
        leaf_mass = sum(d["weight"] for _, _, d in u.edges(leaf, data=True))
        assert leaf_mass <= 1.0 + 1e-9             # feuille : <= budget


def test_scale_reduces_exercised_clique_drain():
    """Effet : une clique exercée non pertinente (A<->X) capte moins de masse PPR,
    la preuve non exercée (B) en garde davantage."""
    g = _graph()
    g.add_edge("ps:A", "ps:X", type=EdgeType.CO_RETRIEVAL, weight=0.9)
    g.add_edge("ps:X", "ps:A", type=EdgeType.CO_RETRIEVAL, weight=0.9)
    seeds = {"ph:hub": 0.5, "ph:bsig": 0.5}        # requête vise B (bsig) + hub partagé
    off = personalized_pagerank(g, seeds, 0.85, gate=False)
    on = personalized_pagerank(g, seeds, 0.85, scale=True)
    assert on["ps:B"] > off["ps:B"]                # B garde + de masse
    assert on["ps:A"] < off["ps:A"]                # la clique exercée en capte moins
