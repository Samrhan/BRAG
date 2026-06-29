"""Smoke hors-ligne du harnais longitudinal LoCoMo (fakes déterministes)."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))

from datasets import locomo            # noqa: E402
import benchmark_locomo as B           # noqa: E402
from brainmem import Config            # noqa: E402
from brainmem.encoding.embeddings import get_embedder  # noqa: E402

from test_locomo_loader import SAMPLE2  # réutilise le fixture


def _run():
    conv = locomo.prepare_conversation(SAMPLE2)
    cfg = Config()                      # hashing + heuristic : déterministe
    return conv, B.run_conversation(conv, cfg, get_embedder(cfg), top_k=5)


def test_harness_runs_and_fields_present():
    conv, H = _run()
    assert len(H) == len(conv["sessions"])     # un jalon par session
    for h in H:
        for arm in ("bio", "tem"):
            assert h[arm]["store"] >= 1
            assert 0.0 <= h[arm]["recall"] <= 1.0
            assert 0.0 <= h[arm]["dup"] <= 1.0
    # le store témoin grossit avec les tours ; le bio reste >= 1
    assert H[-1]["tem"]["store"] >= H[0]["tem"]["store"]


def test_harness_is_reproducible():
    _, H1 = _run()
    _, H2 = _run()
    assert [h["bio"]["recall"] for h in H1] == [h["bio"]["recall"] for h in H2]
    assert [h["tem"]["recall"] for h in H1] == [h["tem"]["recall"] for h in H2]
    assert [h["bio"]["store"] for h in H1] == [h["bio"]["store"] for h in H2]


def test_bootstrap_ci_deterministic_and_signed():
    # graine fixe -> reproductible
    assert B.bootstrap_ci([0.2] * 50) == B.bootstrap_ci([0.2] * 50)
    # effet positif net -> IC95 strictement > 0
    pt, lo, hi = B.bootstrap_ci([0.3] * 200)
    assert abs(pt - 0.3) < 1e-9 and lo > 0
    # signal symétrique autour de 0 -> IC inclut 0
    pt, lo, hi = B.bootstrap_ci(([0.5] * 100) + ([-0.5] * 100))
    assert lo < 0 < hi
    # vide -> neutre
    assert B.bootstrap_ci([]) == (0.0, 0.0, 0.0)
