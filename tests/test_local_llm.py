"""Fournisseur LLM local (Ollama) : robustesse hors-ligne + routage hybride.

Ces tests NE nécessitent PAS de serveur Ollama : on vise un hôte injoignable pour
vérifier que tout retombe proprement sur l'heuristique déterministe.
"""

from __future__ import annotations

import pytest

from brainmem.encoding.embeddings import OllamaEmbedder
from brainmem.llm import HeuristicLLM, OllamaLLM, RoutedLLM
from brainmem.models import Verdict

UNREACHABLE = "http://127.0.0.1:1"   # port fermé -> connexion refusée immédiate


def test_ollama_falls_back_to_heuristic_when_unreachable():
    llm = OllamaLLM(model="x", host=UNREACHABLE, timeout=0.5)
    h = HeuristicLLM()
    text = "Paris is the capital of France."
    assert llm.extract_triples(text) == h.extract_triples(text)
    assert llm.recognize("apollo project", ["the apollo project", "bananas"]) == [True, False]
    assert llm.compare("paris is the capital of france",
                       "lyon is the capital of france").label == "contradicts"
    assert isinstance(llm.summarize(["alice leads apollo", "apollo led by alice"]), str)
    assert 0.0 <= llm.score_importance("brand new fact", []) <= 1.0


def test_routed_llm_sends_simple_local_and_generative_remote():
    calls = {"local": [], "remote": []}

    class Spy(HeuristicLLM):
        def __init__(self, who):
            self.who = who

        def extract_triples(self, text):
            calls[self.who].append("extract_triples")
            return []

        def compare(self, stored, context):
            calls[self.who].append("compare")
            return Verdict("consistent", 0.0)

        def summarize(self, texts):
            calls[self.who].append("summarize")
            return "gist"

        def merge(self, stored, context, verdict):
            calls[self.who].append("merge")
            return "merged"

    r = RoutedLLM(local=Spy("local"), remote=Spy("remote"))
    r.extract_triples("x")
    r.compare("a", "b")
    r.summarize(["a"])
    r.merge("a", "b", Verdict("extends", 0.9))

    assert set(calls["local"]) == {"extract_triples", "compare"}     # simples -> local
    assert set(calls["remote"]) == {"summarize", "merge"}            # génératif -> distant


def test_ollama_embedder_fails_clearly_when_unreachable():
    # l'embedder NE doit PAS basculer silencieusement (corromprait l'index) :
    # erreur explicite et actionnable.
    emb = OllamaEmbedder(host=UNREACHABLE, timeout=0.5)
    with pytest.raises(RuntimeError, match="injoignable"):
        emb.encode(["hello"])
