"""Stage 0 : write -> read de bout en bout (substrat de récupération)."""

from __future__ import annotations

from brainmem.models import NodeType


CORPUS = [
    "The Eiffel Tower is located in Paris.",
    "Paris is the capital of France.",
    "Marie Curie discovered radium.",
    "Warsaw is the capital of Poland.",
]


def test_write_builds_graph(orc):
    for s in CORPUS:
        orc.write(s, use_gating=False)
    assert len(orc.episodic) == len(CORPUS)
    # noeuds-passages + noeuds-phrases présents
    kinds = [a.get("kind") for _, a in orc.semantic.graph.nodes(data=True)]
    assert kinds.count("passage") == len(CORPUS)
    assert kinds.count("phrase") > 0


def test_read_returns_relevant_passage(orc):
    for s in CORPUS:
        orc.write(s, use_gating=False)
    res = orc.read("Where is the Eiffel Tower located?", top_k=3)
    assert "The Eiffel Tower is located in Paris." in res.passages
    assert len(res.items) <= 3


def test_read_produces_recognition_seeds(orc):
    for s in CORPUS:
        orc.write(s, use_gating=False)
    res = orc.read("radium discovered by Marie Curie", top_k=3)
    # la requête partage des tokens avec des phrases -> au moins une graine reconnue
    assert len(res.seeds) >= 1


def test_write_ignores_malformed_triples(config, embedder, clock):
    """Robustesse : un vrai LLM peut renvoyer des triplets mal formés (élément
    imbriqué, vide, longueur != 3). On les ignore au lieu de planter l'embedder."""
    from brainmem import Orchestrator
    from brainmem.llm import HeuristicLLM

    class BadLLM(HeuristicLLM):
        def extract_triples(self, text):
            return [
                ("Paris", "is", "France"),         # valide
                ("X", "rel", ["nested", "list"]),  # objet non-str
                ("", "r", "o"),                    # sujet vide
                ("a", "b"),                        # longueur != 3
            ]

    orc = Orchestrator(config, embedder=embedder, llm=BadLLM(), clock=clock)
    r = orc.write("whatever", use_gating=False, reconsolidate=False)
    assert r.written
    phrases = [a.get("text", "") for _, a in orc.semantic.graph.nodes(data=True)
               if a.get("kind") == "phrase"]
    assert any("paris" in p.lower() for p in phrases)        # le valide est passé
    assert all("nested" not in p.lower() for p in phrases)   # les mal formés écartés
