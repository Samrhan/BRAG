"""Routage par tâche : tâches simples/fréquentes -> heuristique, qualité -> LLM."""

from __future__ import annotations

from brainmem.config import Config
from brainmem.llm import HeuristicLLM, TaskRoutedLLM, _model_tag, get_llm
from brainmem.models import Verdict


class Tagged(HeuristicLLM):
    """HeuristicLLM qui étiquette ses sorties pour tracer quel backend a répondu."""

    def __init__(self, tag: str):
        self.tag = tag

    def extract_triples(self, text):
        return [(self.tag, "x", "y")]

    def recognize(self, query, candidates):
        return [self.tag == "smart"] * len(candidates)

    def summarize(self, texts):
        return self.tag

    def compare(self, stored, context):
        return Verdict(label=self.tag, confidence=1.0)


def test_routes_named_tasks_to_simple_rest_to_smart():
    llm = TaskRoutedLLM(Tagged("smart"), Tagged("simple"), {"recognize", "compare"})
    # routées vers l'heuristique (simple)
    assert llm.recognize("q", ["a"]) == [False]            # simple.recognize
    assert llm.compare("a", "b").label == "simple"
    # gardées sur le vrai modèle (smart)
    assert llm.extract_triples("t") == [("smart", "x", "y")]
    assert llm.summarize(["t"]) == "smart"


def test_empty_routing_sends_everything_to_smart():
    llm = TaskRoutedLLM(Tagged("smart"), Tagged("simple"), set())
    assert llm.compare("a", "b").label == "smart"
    assert llm.recognize("q", ["a", "b"]) == [True, True]


def test_get_llm_wraps_when_configured():
    cfg = Config()
    cfg.llm = "heuristic"
    cfg.route_to_heuristic = ("recognize",)
    llm = get_llm(cfg)
    assert isinstance(llm, TaskRoutedLLM)
    assert llm.heuristic_tasks == {"recognize"}


def test_get_llm_no_wrap_when_routing_empty():
    cfg = Config()
    cfg.llm = "heuristic"
    cfg.route_to_heuristic = ()
    assert not isinstance(get_llm(cfg), TaskRoutedLLM)


def test_config_default_routes_simple_tasks():
    # défaut mesuré-meilleur : recognize/compare/score_importance -> heuristique
    cfg = Config()
    assert "recognize" in cfg.route_to_heuristic
    cfg.llm = "heuristic"
    assert isinstance(get_llm(cfg), TaskRoutedLLM)


def test_model_tag_distinguishes_routed_namespace():
    cfg = Config()
    cfg.llm = "ollama"
    cfg.ollama_model = "qwen2.5:7b"
    full = _model_tag(cfg)
    cfg.route_to_heuristic = ("recognize", "compare")
    routed = _model_tag(cfg)
    assert full != routed            # cache séparé : pas de collision full/routed
    assert "qwen2.5:7b" in routed
