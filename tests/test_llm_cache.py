"""Cache LLM disque : mémoïsation déterministe (reproductibilité de l'éval)."""

from __future__ import annotations

from brainmem.llm import CachedLLM, HeuristicLLM
from brainmem.models import Verdict


class CountingLLM(HeuristicLLM):
    def __init__(self):
        self.calls = 0

    def extract_triples(self, text):
        self.calls += 1
        return super().extract_triples(text)


def test_cache_memoizes_within_session(tmp_path):
    inner = CountingLLM()
    llm = CachedLLM(inner, str(tmp_path / "c.jsonl"), "tag")
    t1 = llm.extract_triples("Paris is the capital of France.")
    t2 = llm.extract_triples("Paris is the capital of France.")
    assert t1 == t2
    assert inner.calls == 1                      # 2e appel servi par le cache
    assert all(isinstance(x, tuple) and len(x) == 3 for x in t1)  # tuples reconstruits


def test_cache_persists_across_instances(tmp_path):
    path = str(tmp_path / "c.jsonl")
    inner1 = CountingLLM()
    first = CachedLLM(inner1, path, "tag").extract_triples("Marie Curie discovered radium.")

    inner2 = CountingLLM()
    again = CachedLLM(inner2, path, "tag").extract_triples("Marie Curie discovered radium.")
    assert again == first
    assert inner2.calls == 0                     # relu depuis le disque, inner jamais appelé


def test_cache_key_includes_model_tag(tmp_path):
    path = str(tmp_path / "c.jsonl")
    CachedLLM(CountingLLM(), path, "model-A").extract_triples("X is Y.")
    inner_b = CountingLLM()
    CachedLLM(inner_b, path, "model-B").extract_triples("X is Y.")   # tag différent
    assert inner_b.calls == 1                     # pas de collision entre modèles


def test_cache_tolerates_truncated_last_line(tmp_path):
    # simule un process tué en plein write : dernière ligne JSON incomplète
    path = tmp_path / "c.jsonl"
    path.write_text('{"k": "abc", "v": [["a", "b", "c"]]}\n{"k": "trunc", "v": [[')
    llm = CachedLLM(HeuristicLLM(), str(path), "tag")
    assert "abc" in llm._mem          # l'entrée valide est chargée
    assert "trunc" not in llm._mem    # la ligne tronquée est ignorée, pas de crash


def test_cache_roundtrips_verdict(tmp_path):
    llm = CachedLLM(HeuristicLLM(), str(tmp_path / "c.jsonl"), "tag")
    v1 = llm.compare("paris is the capital of france", "lyon is the capital of france")
    v2 = llm.compare("paris is the capital of france", "lyon is the capital of france")
    assert isinstance(v1, Verdict) and v1.label == v2.label and v1.confidence == v2.confidence
