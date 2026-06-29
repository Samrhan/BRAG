"""Stage 1 : gating par la surprise (doc 02 §7.3)."""

from __future__ import annotations

from brainmem.encoding import surprise
from brainmem.encoding.embeddings import HashingEmbedder, encode_one
from brainmem.stores.episodic import EpisodicStore


def test_first_item_is_maximally_surprising(config, clock):
    emb = HashingEmbedder(256)
    store = EpisodicStore(clock)
    d = surprise.gate(config, encode_one(emb, "brand new fact"), "brand new fact", store)
    assert d.write is True
    assert d.surprise == 1.0                       # rien à quoi comparer


def test_duplicate_is_gated_out(orc):
    r1 = orc.write("Marie Curie discovered radium.")
    assert r1.written is True
    r2 = orc.write("Marie Curie discovered radium.")   # doublon exact
    assert r2.written is False                     # rejeté par le gating
    assert r2.merged_into == r1.episode_id         # fusionné dans la trace proche
    assert len(orc.episodic.active()) == 1         # pas d'empilement


def test_novel_item_passes(orc):
    orc.write("Marie Curie discovered radium.")
    r = orc.write("The Great Wall of China is very long.")
    assert r.written is True
    assert len(orc.episodic.active()) == 2


def test_embed_text_drives_gating_not_stored_content(orc):
    """Le gating/embedding utilise ``embed_text`` (sémantique), pas le contenu
    décoré : deux contenus DÉCORÉS différents mais même ``embed_text`` -> le 2e est
    rejeté comme doublon ; le contenu stocké reste le contenu décoré."""
    r1 = orc.write("[2023-01-01] Alice: I adopted a cat", embed_text="I adopted a cat")
    assert r1.written
    r2 = orc.write("[2023-06-15] Bob: I adopted a cat", embed_text="I adopted a cat")
    assert r2.written is False                       # même sémantique -> gated
    assert r2.merged_into == r1.episode_id
    assert orc.episodic.get(r1.episode_id).content.startswith("[2023-01-01] Alice:")


def test_initial_strength_tracks_surprise(orc):
    orc.write("Marie Curie discovered radium.")
    r = orc.write("Mount Everest is the tallest mountain on Earth.")
    ep = orc.episodic.get(r.episode_id)
    # forte surprise -> force initiale élevée (>= plancher)
    assert ep.strength >= orc.config.min_initial_strength
    assert ep.salience == r.surprise
