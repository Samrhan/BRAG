from __future__ import annotations

import numpy as np
import pytest

from brainmem import Config, Orchestrator
from brainmem.clock import FakeClock
from brainmem.encoding.embeddings import HashingEmbedder
from brainmem.llm import HeuristicLLM
from brainmem.models import Verdict


class ScriptedLLM(HeuristicLLM):
    """LLM déterministe dont on force le verdict de ``compare`` (tests de
    reconsolidation). Le reste est hérité de ``HeuristicLLM``."""

    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict

    def compare(self, stored: str, context: str) -> Verdict:
        return self.verdict


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(1_000.0)


@pytest.fixture
def config() -> Config:
    return Config()


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=256)


@pytest.fixture
def orc(config, embedder, clock) -> Orchestrator:
    return Orchestrator(config, embedder=embedder, clock=clock)
