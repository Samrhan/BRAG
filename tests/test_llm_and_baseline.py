"""LLM heuristique (OpenIE, comparaison) + RAG témoin."""

from __future__ import annotations

from brainmem.baseline import VectorRAG
from brainmem.encoding.embeddings import HashingEmbedder
from brainmem.llm import HeuristicLLM


def test_extract_triples_basic():
    llm = HeuristicLLM()
    triples = llm.extract_triples("Paris is the capital of France.")
    assert any("paris" in s and "france" in o for s, r, o in triples)


def test_compare_value_swap_is_contradiction():
    v = HeuristicLLM().compare("paris is the capital of france",
                               "lyon is the capital of france")
    assert v.label == "contradicts" and v.confidence > 0.6


def test_compare_distinct_facts_not_contradiction():
    # garde-fou anti-dérive : deux faits différents sur le même sujet
    v = HeuristicLLM().compare("marie curie was born in warsaw",
                               "marie curie discovered radium")
    assert v.label != "contradicts"


def test_compare_negation_is_contradiction():
    v = HeuristicLLM().compare("the door is open", "the door is not open")
    assert v.label == "contradicts"


def test_compare_extension():
    v = HeuristicLLM().compare("marie curie born warsaw",
                               "marie curie born warsaw poland")
    assert v.label == "extends"


def test_summarize_non_empty():
    g = HeuristicLLM().summarize([
        "Alice leads the Apollo project.",
        "The Apollo project is led by Alice.",
    ])
    assert "apollo" in g.lower()


def test_vector_rag_retrieves():
    rag = VectorRAG(HashingEmbedder(256))
    rag.write("The Eiffel Tower is in Paris.")
    rag.write("Bananas are yellow.")
    out = rag.read("Where is the Eiffel Tower?", top_k=1)
    assert out == ["The Eiffel Tower is in Paris."]
