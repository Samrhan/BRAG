"""Parsing du dataset MuSiQue (hors-ligne)."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
from datasets import musique  # noqa: E402

FAKE_ROWS = [
    {
        "answerable": True,
        "question": "Q1?",
        "question_decomposition": [{}, {}, {}],   # 3 sauts
        "paragraphs": [
            {"idx": 0, "title": "A", "paragraph_text": "alpha text", "is_supporting": True},
            {"idx": 1, "title": "B", "paragraph_text": "beta text", "is_supporting": False},
            {"idx": 2, "title": "C", "paragraph_text": "gamma text", "is_supporting": True},
        ],
    },
    {
        "answerable": False,                       # question non répondable -> ignorée
        "question": "unanswerable?",
        "paragraphs": [
            {"idx": 0, "title": "D", "paragraph_text": "delta", "is_supporting": False},
        ],
    },
]


def test_parse_rows_gold_is_supporting_paragraphs():
    corpus, qa = musique.parse_rows(FAKE_ROWS)
    assert set(corpus) == {"alpha text", "beta text", "gamma text"}  # row non répondable exclu
    assert len(qa) == 1
    q, gold = qa[0]
    assert q == "Q1?"
    assert set(gold) == {"alpha text", "gamma text"}   # les 2 paragraphes support
