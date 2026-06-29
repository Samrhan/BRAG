"""Récupération : vecteur, PPR, fusion."""

from __future__ import annotations

import networkx as nx
import numpy as np

from brainmem.encoding.embeddings import HashingEmbedder, encode_one
from brainmem.models import EdgeType
from brainmem.retrieval.fuse import fuse
from brainmem.retrieval.ppr import (
    passage_scores,
    personalized_pagerank,
    query_to_triple,
)
from brainmem.retrieval.vector import vector_search


def test_vector_search_orders_by_cosine():
    emb = HashingEmbedder(256)
    texts = ["red apple fruit", "blue ocean water", "green apple tree"]
    ids = tuple(str(i) for i in range(len(texts)))
    mat = np.vstack([encode_one(emb, t) for t in texts])
    q = encode_one(emb, "apple")
    hits = vector_search(q, ids, mat, top_k=3)
    assert hits[0][0] in {"0", "2"}              # les passages "apple" d'abord
    assert hits[-1][0] == "1"                    # "ocean" en dernier
    assert hits[0][1] >= hits[1][1] >= hits[2][1]


def test_vector_search_empty():
    assert vector_search(np.zeros(4, dtype=np.float32), tuple(), np.zeros((0, 0)), 5) == []


def test_ppr_reaches_connected_passage():
    # graphe : passage P1 -contains-> phrase "warsaw" -relation-> "poland"
    #          passage P2 -contains-> "poland"
    g = nx.DiGraph()
    g.add_node("ps:P1", kind="passage", episode_id="P1")
    g.add_node("ps:P2", kind="passage", episode_id="P2")
    g.add_node("ph:warsaw", kind="phrase")
    g.add_node("ph:poland", kind="phrase")
    g.add_edge("ps:P1", "ph:warsaw", weight=1.0)
    g.add_edge("ph:warsaw", "ph:poland", weight=1.0)
    g.add_edge("ps:P2", "ph:poland", weight=1.0)

    scores = personalized_pagerank(g, {"ph:warsaw": 1.0}, alpha=0.85)
    passages = dict(passage_scores(g, scores))
    # la graine "warsaw" doit faire remonter P2 (relié via poland), multi-saut
    assert "P2" in passages and passages["P2"] > 0


def test_query_to_triple_seeds():
    emb = HashingEmbedder(256)
    ids = ("ph:warsaw", "ph:tokyo")
    mat = np.vstack([encode_one(emb, "warsaw"), encode_one(emb, "tokyo")])
    seeds = query_to_triple(encode_one(emb, "warsaw"), ids, mat, top=2)
    assert "ph:warsaw" in seeds
    assert abs(sum(seeds.values()) - 1.0) < 1e-6  # distribution normalisée


def test_fuse_rrf_symmetric_sources_tie():
    sources = {
        "vector": [("a", 10.0), ("b", 0.0)],
        "ppr": [("b", 5.0), ("a", 0.0)],
    }
    fused = dict(fuse(sources, {"vector": 1.0, "ppr": 1.0}))
    # a en tête du vecteur, b en tête du PPR -> rangs symétriques -> ex aequo
    assert abs(fused["a"] - fused["b"]) < 1e-9


def test_fuse_rrf_multi_source_beats_lone_hit():
    # robustesse : un hit unique faible dans une source ne doit pas dominer un
    # item soutenu par PLUSIEURS sources (le bug de la normalisation min-max).
    sources = {
        "vector": [("a", 10.0), ("c", 1.0)],   # a rang 1, c rang 2
        "ppr": [("a", 5.0)],                    # a rang 1 ; lonely
        "lonely": [("z", 0.0001)],              # z : hit unique faible, rang 1
    }
    fused = dict(fuse(sources, {"vector": 1.0, "ppr": 1.0, "lonely": 1.0}))
    assert fused["a"] > fused["z"]              # multi-source > hit unique
    assert fused["a"] > fused["c"]
