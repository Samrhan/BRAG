"""Parsing du dataset HotpotQA (hors-ligne : on teste la transformation, pas le réseau)."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
from datasets import hotpot  # noqa: E402

FAKE_ROWS = [
    {
        "question": "Q1?",
        "supporting_facts": {"title": ["A", "C"], "sent_id": [0, 0]},
        "context": {
            "title": ["A", "B", "C"],
            "sentences": [["a1.", "a2."], ["b1."], ["c1."]],
        },
    },
    {
        "question": "Q2?",
        "supporting_facts": {"title": ["B"], "sent_id": [0]},
        "context": {
            "title": ["B", "D"],
            "sentences": [["b1."], []],          # D : paragraphe vide -> ignoré
        },
    },
]


def test_parse_rows_builds_corpus_and_gold():
    corpus, qa = hotpot.parse_rows(FAKE_ROWS)
    # corpus = union dédupliquée par titre, paragraphes vides exclus (D)
    assert set(corpus) == {"a1. a2.", "b1.", "c1."}
    assert len(qa) == 2

    q1, gold1 = qa[0]
    assert q1 == "Q1?"
    assert set(gold1) == {"a1. a2.", "c1."}      # supporting facts A & C

    q2, gold2 = qa[1]
    assert set(gold2) == {"b1."}                  # B seulement (D vide)


def test_parse_rows_skips_question_without_usable_gold():
    rows = [{
        "question": "orphan?",
        "supporting_facts": {"title": ["Z"], "sent_id": [0]},  # Z absent du contexte
        "context": {"title": ["A"], "sentences": [["a1."]]},
    }]
    corpus, qa = hotpot.parse_rows(rows)
    assert corpus == ["a1."]
    assert qa == []                               # pas d'or exploitable -> question écartée
