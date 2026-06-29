"""PageRank personnalisé sur le graphe (associatif multi-saut, façon HippoRAG 2).

Pipeline (doc 02 §6) :
1. ``query_to_triple`` : matcher la requête ENTIÈRE aux noeuds-phrases par
   embedding (pas du NER-vers-noeud) -> graines candidates.
2. (recognition memory : filtrage LLM des top-N graines, fait par l'orchestrateur)
3. ``personalized_pagerank`` : PPR avec ces graines comme personnalisation ; la
   masse de probabilité diffuse vers les passages connectés.
4. ``passage_scores`` : récolter le score PPR de chaque noeud-passage -> épisode.

On opère sur une projection NON ORIENTÉE pondérée du graphe pour que la masse
circule dans les deux sens (passage <-> phrase <-> phrase).
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np

from ..models import EdgeType
from .vector import vector_search


def query_to_triple(
    query: np.ndarray,
    phrase_ids: tuple[str, ...],
    phrase_matrix: np.ndarray,
    top: int,
) -> dict[str, float]:
    """Graines = noeuds-phrases les plus proches de la requête (similarité -> poids)."""
    hits = vector_search(query, phrase_ids, phrase_matrix, top)
    # ne garder que les similarités positives, normaliser en distribution
    hits = [(nid, s) for nid, s in hits if s > 0]
    total = sum(s for _, s in hits)
    if total <= 0:
        return {}
    return {nid: s / total for nid, s in hits}


def _undirected_weighted(graph: nx.DiGraph) -> nx.Graph:
    u = nx.Graph()
    u.add_nodes_from(graph.nodes())
    for a, b, d in graph.edges(data=True):
        w = d.get("weight", 1.0)
        if u.has_edge(a, b):
            u.edges[a, b]["weight"] += w
        else:
            u.add_edge(a, b, weight=w)
    return u


def _undirected_query_gated(graph: nx.DiGraph, seeds: dict[str, float]) -> nx.Graph:
    """Projection non-orientée où les arêtes CO_RETRIEVAL (cliques tissées par l'usage,
    `hebbian.on_retrieval`) sont CONDITIONNÉES À LA REQUÊTE.

    Le biais de popularité vient de là (enquête grounded, micro-tests) : une clique
    exercée capte la masse du random-walk et chasse la preuve non-exercée du top-5,
    surtout quand un hub partagé connecte le holdout à la clique. Le remède : ne garder
    une arête co_retrieval qu'à hauteur de la pertinence de ses extrémités POUR CETTE
    requête (activation IDF via les phrases-seeds). Les arêtes RELATION/CONTAINS — la
    vraie source du gain multi-saut/temporel (+0.08) — restent INCHANGÉES, donc sans
    arête co_retrieval la projection est bit-à-bit identique à `_undirected_weighted`.
    """
    # df[ph] = nb de passages contenant ph (arêtes CONTAINS passage->phrase) -> IDF
    n_pass = sum(1 for _, a in graph.nodes(data=True) if a.get("kind") == "passage") or 1
    df: dict[str, int] = {}
    contains_out: dict[str, list[str]] = {}            # passage -> phrases qu'il contient
    for u, v, d in graph.edges(data=True):
        if d.get("type") == EdgeType.CONTAINS:
            df[v] = df.get(v, 0) + 1
            contains_out.setdefault(u, []).append(v)
    spec = {ph: math.log(1.0 + n_pass / c) for ph, c in df.items()}
    # activation requête d'un passage = somme sur ses phrases-seeds, pondérée seed*spec
    act: dict[str, float] = {}
    for ps, phrases in contains_out.items():
        s = sum(seeds[ph] * spec.get(ph, 0.0) for ph in phrases if ph in seeds)
        if s > 0:
            act[ps] = s
    amax = max(act.values()) if act else 1.0
    u_graph = nx.Graph()
    u_graph.add_nodes_from(graph.nodes())
    for a, b, d in graph.edges(data=True):
        w = d.get("weight", 1.0)
        if d.get("type") == EdgeType.CO_RETRIEVAL:     # conditionner à la requête
            w *= max(act.get(a, 0.0), act.get(b, 0.0)) / amax
            if w <= 0:
                continue                                # clique non activée -> exclue
        if u_graph.has_edge(a, b):
            u_graph.edges[a, b]["weight"] += w
        else:
            u_graph.add_edge(a, b, weight=w)
    return u_graph


def personalized_pagerank(
    graph: nx.DiGraph, seeds: dict[str, float], alpha: float = 0.85, gate: bool = False
) -> dict[str, float]:
    if graph.number_of_nodes() == 0:
        return {}
    seeds = {n: w for n, w in seeds.items() if n in graph}
    if not seeds:
        return {}
    undirected = _undirected_query_gated(graph, seeds) if gate else _undirected_weighted(graph)
    try:
        return nx.pagerank(
            undirected, alpha=alpha, personalization=seeds, weight="weight"
        )
    except nx.PowerIterationFailedConvergence:  # pragma: no cover - robustesse
        return nx.pagerank(
            undirected, alpha=alpha, personalization=seeds, weight="weight",
            max_iter=1000, tol=1e-4,
        )


def passage_scores(
    graph: nx.DiGraph, node_scores: dict[str, float]
) -> list[tuple[str, float]]:
    """Récolte les scores PPR des noeuds-passages -> liste (episode_id, score)."""
    out = []
    for nid, score in node_scores.items():
        attrs = graph.nodes.get(nid, {})
        if attrs.get("kind") == "passage" and score > 0:
            out.append((attrs["episode_id"], float(score)))
    out.sort(key=lambda x: -x[1])
    return out
