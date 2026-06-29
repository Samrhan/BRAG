"""Stores : épisodique (append-only, archive réversible), sémantique, versions."""

from __future__ import annotations

import numpy as np

from brainmem.clock import FakeClock
from brainmem.encoding.embeddings import HashingEmbedder, encode_one
from brainmem.models import Edge, EdgeType, MemoryVersion, NodeType, SemanticNode, Episode
from brainmem.stores.episodic import EpisodicStore
from brainmem.stores.semantic import SemanticStore
from brainmem.stores.versions import VersionStore


def _episode(emb, text):
    v = encode_one(emb, text)
    return Episode(content=text, embedding=v, sparse_key=v)


def test_episodic_add_get_and_matrix(clock):
    emb = HashingEmbedder(64)
    store = EpisodicStore(clock)
    e = store.add(_episode(emb, "hello world"))
    assert store.get(e.id) is e
    assert e.created_at == 1_000.0
    ids, mat = store.embedding_matrix()
    assert ids == (e.id,) and mat.shape == (1, 64)


def test_episodic_archive_is_reversible(clock):
    emb = HashingEmbedder(64)
    store = EpisodicStore(clock)
    e = store.add(_episode(emb, "rare but critical memory"))
    assert store.archive(e.id) is True
    assert store.active() == []                 # sort de l'ensemble actif
    assert store.get(e.id) is not None          # mais n'est PAS détruit
    assert store.unarchive(e.id) is True        # réversible
    assert len(store.active()) == 1


def test_episodic_sqlite_roundtrip(clock, tmp_path):
    emb = HashingEmbedder(64)
    store = EpisodicStore(clock)
    e = store.add(_episode(emb, "persist me"))
    e.access_count = 3
    path = str(tmp_path / "ep.sqlite")
    store.save(path)
    store2 = EpisodicStore(clock)
    store2.load(path)
    loaded = store2.get(e.id)
    assert loaded is not None
    assert loaded.content == "persist me" and loaded.access_count == 3
    assert np.allclose(loaded.embedding, e.embedding)


def test_semantic_phrase_dedup_and_reinforce_saturates(clock):
    emb = HashingEmbedder(64)
    store = SemanticStore(clock)
    a = store.ensure_phrase("Marie Curie", encode_one(emb, "Marie Curie"))
    a2 = store.ensure_phrase("Marie Curie", encode_one(emb, "Marie Curie"))
    assert a == a2                               # même slug -> même noeud
    b = store.ensure_phrase("radium", encode_one(emb, "radium"))

    w0 = store.reinforce_edge(a, b, EdgeType.CO_RETRIEVAL, 0.2)
    w1 = store.reinforce_edge(a, b, EdgeType.CO_RETRIEVAL, 0.2)
    w2 = store.reinforce_edge(a, b, EdgeType.CO_RETRIEVAL, 0.2)
    assert w0 < w1 < w2 < 1.0                    # croît vers 1, saturation douce


def test_semantic_edge_decay(clock):
    emb = HashingEmbedder(64)
    store = SemanticStore(clock)
    a = store.ensure_phrase("a", encode_one(emb, "a"))
    b = store.ensure_phrase("b", encode_one(emb, "b"))
    store.reinforce_edge(a, b, EdgeType.CO_RETRIEVAL, 0.9)
    before = store.get_edge(a, b).weight
    clock.advance(10_000)
    store.decay_edges(lambda_=1e-3)
    after = store.get_edge(a, b).weight
    assert after < before                        # arête non renforcée décroît


def test_version_store_keeps_history(clock):
    vs = VersionStore()
    vs.save(MemoryVersion("n1", 1, "old", "new", "because", 0.8, 1_000.0))
    assert vs.latest("n1").content_after == "new"
    assert vs.content_before_latest("n1") == "old"   # rétablissement possible
