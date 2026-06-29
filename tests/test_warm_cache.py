"""Pré-chauffe parallèle du cache d'extraction : correction + thread-safety.

L'optimisation de vitesse ne doit RIEN changer aux sémantiques : warm puis lecture
== lecture séquentielle. Tests déterministes (HeuristicLLM, pas de réseau).
"""

from __future__ import annotations

import threading

from brainmem.llm import CachedLLM, HeuristicLLM, warm_extract_cache


class CountingLLM(HeuristicLLM):
    """Compte les extractions (thread-safe) pour vérifier « 1 calcul par clé »."""

    def __init__(self):
        self.calls = 0
        self._lk = threading.Lock()

    def extract_triples(self, text):
        with self._lk:
            self.calls += 1
        return super().extract_triples(text)


def _texts(n):
    return [f"Person{i} discovered element number {i} in year {2000 + i}." for i in range(n)]


def test_warm_then_read_equals_sequential(tmp_path):
    path = str(tmp_path / "c.jsonl")
    contents = _texts(20)

    inner = CountingLLM()
    cached = CachedLLM(inner, path, "tag")
    warmed = warm_extract_cache(cached, contents, workers=4)
    assert warmed == 20                       # 20 contenus uniques chauffés
    assert inner.calls == 20                  # exactement 1 extraction par contenu

    # lectures suivantes = cache-hits purs (aucun nouvel appel inner)
    got = [cached.extract_triples(c) for c in contents]
    assert inner.calls == 20

    # ... et identiques à une extraction directe (sémantiques inchangées)
    ref = HeuristicLLM()
    assert got == [ref.extract_triples(c) for c in contents]


def test_warm_dedups_duplicates(tmp_path):
    inner = CountingLLM()
    cached = CachedLLM(inner, str(tmp_path / "c.jsonl"), "tag")
    contents = _texts(5) * 3                   # chaque contenu répété 3×
    warmed = warm_extract_cache(cached, contents, workers=4)
    assert warmed == 5                         # dédupliqué
    assert inner.calls == 5                     # pas de recalcul des doublons


def test_warm_is_threadsafe_no_file_corruption(tmp_path):
    path = tmp_path / "c.jsonl"
    inner = CountingLLM()
    cached = CachedLLM(inner, str(path), "tag")
    warm_extract_cache(cached, _texts(60), workers=8)
    assert inner.calls == 60
    # le JSONL doit contenir 60 lignes VALIDES (écritures concurrentes non entrelacées)
    import json
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    assert len(lines) == 60
    for ln in lines:
        json.loads(ln)                          # ne lève pas -> pas de corruption


def test_warm_is_noop_without_cache_or_single_worker(tmp_path):
    # workers<=1 -> no-op
    cached = CachedLLM(CountingLLM(), str(tmp_path / "c.jsonl"), "tag")
    assert warm_extract_cache(cached, _texts(5), workers=1) == 0
    # LLM non caché -> no-op (le travail parallèle serait jeté)
    plain = CountingLLM()
    assert warm_extract_cache(plain, _texts(5), workers=4) == 0
    assert plain.calls == 0
