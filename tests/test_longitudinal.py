"""Critère central (Stage 2) : sur un flux croissant avec doublons et un fait qui
ÉVOLUE, le bio-inspiré (1) grossit moins vite que le témoin, (2) ne régresse pas
en précision, et (3) met effectivement à jour le fait évolué (reconsolidation),
la valeur périmée restant récupérable.

On teste des propriétés ROBUSTES (inégalités numériques + état du fait), pas des
seuils chiffrés fragiles.
"""

from __future__ import annotations

from brainmem import Config, Orchestrator
from brainmem.baseline import VectorRAG
from brainmem.clock import FakeClock
from brainmem.encoding.embeddings import HashingEmbedder
from brainmem.models import NodeType

# flux temporel : base -> bruit (quasi-doublons) -> fait évolué -> bruit
ROUNDS = [
    ["Marie Curie was born in Warsaw.",
     "Alice is the lead of the Apollo project."],
    ["Marie Curie was born in Warsaw, Poland.",          # quasi-doublons
     "Marie Curie, the scientist, was born in Warsaw.",
     "The Apollo project is about rockets."],
    ["Bob is the lead of the Apollo project.",            # le fait évolue : Alice -> Bob
     "Rockets need fuel."],
    ["Marie Curie was born in the city of Warsaw.",       # encore du bruit
     "Fuel is costly."],
]
CURIE_Q, CURIE_GOLD = "Where was Marie Curie born?", "warsaw"


def _precision(read_fn, queries):
    hits = [1.0 if any(g in p.lower() for p in read_fn(q)) else 0.0 for q, g in queries]
    return sum(hits) / len(hits)


def test_bio_store_grows_slower_and_holds_precision():
    emb = HashingEmbedder(256)
    clock = FakeClock(1_000.0)
    baseline = VectorRAG(emb)
    bio = Orchestrator(Config(), embedder=emb, clock=clock)

    for rnd in ROUNDS:
        for s in rnd:
            baseline.write(s)
            bio.write(s)
            clock.advance(5)
        bio.consolidate()
        clock.advance(60)

    # (1) le gating + la consolidation contiennent la croissance du store
    assert len(bio.episodic.active()) < len(baseline)

    # (2) pas de régression de précision (valeurs flottantes, non booléennes)
    q = [(CURIE_Q, CURIE_GOLD)]
    p_base = _precision(lambda x: baseline.read(x, 5), q)
    p_bio = _precision(lambda x: [it.content for it in bio.read(x, 5).items], q)
    assert p_bio >= p_base


def test_evolving_fact_is_reconsolidated_to_current_truth():
    """Cœur de la démonstration Stage 1+2 : un fait qui change met à jour la
    croyance sémantique (édition versionnée), l'ancienne valeur reste récupérable."""
    emb = HashingEmbedder(256)
    bio = Orchestrator(Config(), embedder=emb, clock=FakeClock(1_000.0))

    bio.write("Alice is the lead of the Apollo project.")
    bio.write("Bob is the lead of the Apollo project.")   # remplace Alice

    apollo_claims = [n for n in bio.semantic.semantic_nodes(NodeType.CLAIM)
                     if "apollo" in n.content.lower()]
    assert len(apollo_claims) == 1                        # pas de doublon empilé
    claim = apollo_claims[0]
    assert "bob" in claim.content.lower()                 # croyance à jour
    assert "alice" not in claim.content.lower()
    assert claim.version == 2                             # édition versionnée

    # réversibilité : la valeur périmée (Alice) reste récupérable
    before = bio.versions.content_before_latest(claim.id)
    assert before is not None and "alice" in before.lower()
