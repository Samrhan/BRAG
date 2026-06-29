"""Stage 1 : reconsolidation (doc 02 §7.4).

Critères : une contradiction à haute confiance ÉDITE et VERSIONNE ; à basse
confiance, ne touche à rien ; la version précédente reste récupérable ; le mode
repli ``add_only`` n'édite jamais.
"""

from __future__ import annotations

import numpy as np

from brainmem.clock import FakeClock
from brainmem.config import Config
from brainmem.encoding.embeddings import HashingEmbedder, encode_one
from brainmem.models import NodeType, SemanticNode, Verdict
from brainmem.reconsolidation import edit as recon
from brainmem.stores.semantic import SemanticStore
from brainmem.stores.versions import VersionStore

from conftest import ScriptedLLM

STORED = "paris is the capital of france"
NEW = "lyon is the capital of france"


def _setup():
    clock = FakeClock(1_000.0)
    emb = HashingEmbedder(256)
    sem = SemanticStore(clock)
    versions = VersionStore()
    node = SemanticNode(
        content=STORED, embedding=encode_one(emb, STORED),
        type=NodeType.CLAIM, confidence=0.5, version=1,
    )
    sem.add_semantic_node(node)
    return clock, emb, sem, versions, node


def test_high_confidence_contradiction_edits_and_versions():
    clock, emb, sem, versions, node = _setup()
    llm = ScriptedLLM(Verdict("contradicts", 0.8))
    action = recon.integrate(
        NEW, encode_one(emb, NEW), sem, versions, llm, emb, Config(), clock(),
        allow_create=False,
    )
    assert action.kind == "edited" and action.versioned
    updated = sem.get_semantic_node(node.id)
    assert "lyon" in updated.content                # contenu corrigé
    assert updated.version == 2
    # réversibilité : la version d'avant est récupérable
    assert versions.content_before_latest(node.id) == STORED
    assert len(versions) == 1


def test_low_confidence_does_not_edit():
    clock, emb, sem, versions, node = _setup()
    llm = ScriptedLLM(Verdict("contradicts", 0.3))   # < tau (0.6)
    action = recon.integrate(
        NEW, encode_one(emb, NEW), sem, versions, llm, emb, Config(), clock(),
        allow_create=False,
    )
    assert action.kind == "none"
    assert sem.get_semantic_node(node.id).content == STORED   # intact
    assert sem.get_semantic_node(node.id).version == 1
    assert len(versions) == 0


def test_add_only_mode_never_edits():
    clock, emb, sem, versions, node = _setup()
    cfg = Config(reconsolidation_add_only=True)
    llm = ScriptedLLM(Verdict("contradicts", 0.9))   # haute confiance...
    action = recon.integrate(
        NEW, encode_one(emb, NEW), sem, versions, llm, emb, cfg, clock(),
        allow_create=True,
    )
    assert action.kind == "created"                  # ...mais on AJOUTE, on n'édite pas
    assert sem.get_semantic_node(node.id).content == STORED   # l'original est intact
    assert sem.get_semantic_node(node.id).version == 1
    assert len(versions) == 0
    assert len(sem.semantic_nodes(NodeType.CLAIM)) == 2


def test_extends_verdict_appends_without_losing_original():
    clock, emb, sem, versions, node = _setup()
    llm = ScriptedLLM(Verdict("extends", 0.8))
    ext = "paris is the capital of france and a major european city"
    action = recon.integrate(
        ext, encode_one(emb, ext), sem, versions, llm, emb, Config(), clock(),
        allow_create=False,
    )
    assert action.kind == "edited" and action.versioned
    updated = sem.get_semantic_node(node.id)
    assert "paris" in updated.content and "major" in updated.content  # garde + étend
    assert updated.version == 2
    assert versions.content_before_latest(node.id) == STORED


def test_read_path_never_overwrites_a_fact_via_query():
    """Garde-fou [lecture] : une requête (même « contradictoire ») ne doit JAMAIS
    réécrire un fait stocké — seul l'écriture/observation édite."""
    from brainmem import Config as Cfg, Orchestrator
    from brainmem.clock import FakeClock

    orc = Orchestrator(Cfg(), embedder=HashingEmbedder(256), clock=FakeClock(1_000.0))
    orc.write("Alice leads the Apollo project.", use_gating=False)
    before = {(n.id, n.content, n.version) for n in orc.semantic.semantic_nodes()}
    v0 = len(orc.versions)
    for _ in range(3):
        orc.read("Who leads the Apollo project today?")
    after = {(n.id, n.content, n.version) for n in orc.semantic.semantic_nodes()}
    assert after == before            # aucune réécriture déclenchée par une requête
    assert len(orc.versions) == v0     # aucune version créée au rappel


def test_consistent_distinct_fact_is_kept_not_merged():
    """Garde-fou anti-dérive : un fait distinct mais cohérent n'est PAS fusionné."""
    clock, emb, sem, versions, node = _setup()
    llm = ScriptedLLM(Verdict("consistent", 0.5))
    other = "marie curie discovered radium"
    action = recon.integrate(
        other, encode_one(emb, other), sem, versions, llm, emb, Config(), clock(),
        allow_create=True,
    )
    assert action.kind == "created"                  # nouveau claim, pas de sur-fusion
    assert len(sem.semantic_nodes(NodeType.CLAIM)) == 2
