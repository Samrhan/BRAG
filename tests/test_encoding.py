"""Encodage : embeddings denses + clé éparse (séparation de motif)."""

from __future__ import annotations

import numpy as np

from brainmem.encoding.embeddings import HashingEmbedder, encode_one
from brainmem.encoding.sparse_key import sparse_key, sparse_overlap


def test_hashing_embedder_deterministic_and_normalized():
    emb = HashingEmbedder(dim=128)
    a = emb.encode(["the quick brown fox"])
    b = emb.encode(["the quick brown fox"])
    assert np.allclose(a, b)                      # déterminisme
    assert a.shape == (1, 128)
    assert abs(np.linalg.norm(a[0]) - 1.0) < 1e-5  # L2-normalisé


def test_hashing_similarity_orders_by_overlap():
    emb = HashingEmbedder(dim=512)
    base = encode_one(emb, "Marie Curie discovered radium")
    near = encode_one(emb, "Marie Curie discovered polonium and radium")
    far = encode_one(emb, "the weather in Tokyo is rainy today")
    assert float(base @ near) > float(base @ far)


def test_sparse_key_is_sparse_and_deterministic():
    emb = HashingEmbedder(dim=64)
    v = encode_one(emb, "pattern separation test")
    k1 = sparse_key(v, out_dim=1024, active=32, seed=7)
    k2 = sparse_key(v, out_dim=1024, active=32, seed=7)
    assert np.allclose(k1, k2)                    # déterministe (projection figée)
    assert int(np.count_nonzero(k1)) == 32        # exactement `active` dims actives


def test_sparse_separation_distinct_inputs():
    emb = HashingEmbedder(dim=64)
    a = sparse_key(encode_one(emb, "apples and oranges"), 1024, 32, 7)
    b = sparse_key(encode_one(emb, "quantum chromodynamics lecture"), 1024, 32, 7)
    # des entrées dissemblables -> supports presque disjoints (séparation de motif)
    assert sparse_overlap(a, b) < 0.2
