"""Parsing LoCoMo (hors-ligne : sessions ordonnées, evidence, catégories)."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
from datasets import locomo  # noqa: E402

FAKE_SAMPLE = {
    "conversation": {
        "speaker_a": "Alice", "speaker_b": "Bob",
        "session_1_date_time": "1 Jan 2023",
        "session_1": [
            {"speaker": "Alice", "dia_id": "D1:1", "text": "hi"},
            {"speaker": "Bob", "dia_id": "D1:2", "text": "hello there"},
            {"speaker": "Bob", "dia_id": "D1:3", "text": "", "blip_caption": "a photo of a dog"},
        ],
        "session_2_date_time": "2 Jan 2023",
        "session_2": [
            {"speaker": "Alice", "dia_id": "D2:1", "text": "bye"},
        ],
    },
    "qa": [
        {"question": "Q?", "answer": "A", "evidence": ["D1:2"], "category": 4},
        {"question": "adv?", "answer": "Not mentioned", "evidence": [], "category": 5},
    ],
}


def test_parse_sessions_in_temporal_order():
    sessions, qa = locomo.parse_sample(FAKE_SAMPLE)
    assert [s["session"] for s in sessions] == [1, 2]
    assert sessions[0]["date_time"] == "1 Jan 2023"


def test_parse_turns_and_image_caption_fallback():
    sessions, _ = locomo.parse_sample(FAKE_SAMPLE)
    s1 = sessions[0]
    # le tour-image (texte vide) retombe sur blip_caption
    assert [t["text"] for t in s1["turns"]] == ["hi", "hello there", "a photo of a dog"]
    assert s1["turns"][0]["dia_id"] == "D1:1"


def test_parse_qa_evidence_and_category():
    _, qa = locomo.parse_sample(FAKE_SAMPLE)
    assert len(qa) == 2
    assert qa[0]["evidence"] == ["D1:2"] and qa[0]["category"] == 4
    assert qa[1]["category"] == 5 and qa[1]["evidence"] == []   # adversarial : pas d'evidence


# --- load_conversations (format harnais) ------------------------------------
SAMPLE2 = {
    "sample_id": "c0",
    "conversation": {
        "speaker_a": "Alice", "speaker_b": "Bob",
        "session_1_date_time": "1:00 pm on 8 May, 2023",
        "session_1": [
            {"speaker": "Alice", "dia_id": "D1:1", "text": "hi"},
            {"speaker": "Bob", "dia_id": "D1:2", "text": "I like coffee"},
        ],
        "session_2_date_time": "2:00 pm on 15 May, 2023",   # une semaine plus tard
        "session_2": [
            {"speaker": "Alice", "dia_id": "D2:1", "text": "I moved to Paris"},
        ],
    },
    "qa": [
        {"question": "What does Bob like?", "answer": "coffee", "evidence": ["D1:2"], "category": 4},
        {"question": "multi", "answer": "x", "evidence": ["D1:2", "D2:1"], "category": 1},
        {"question": "adv", "answer": "Not mentioned", "evidence": ["D1:1"], "category": 5},
        {"question": "unresolvable", "answer": "y", "evidence": ["D9:9"], "category": 4},
        {"question": "empty", "answer": "z", "evidence": [], "category": 4},
    ],
}


def test_epoch_parses_and_orders():
    e1 = locomo._epoch("1:00 pm on 8 May, 2023")
    e2 = locomo._epoch("2:00 pm on 15 May, 2023")
    assert e2 > e1                                   # écart inter-session positif (7 jours)


def test_prepare_conversation_filters_and_computes_need():
    conv = locomo.prepare_conversation(SAMPLE2)
    assert [s["session"] for s in conv["sessions"]] == [1, 2]
    assert conv["sessions"][1]["epoch"] > conv["sessions"][0]["epoch"]

    # empty-evidence + unresolvable (D9:9) -> écartées
    assert conv["dropped"] == 2
    assert len(conv["qa"]) == 2 and len(conv["qa_adv"]) == 1   # cat5 séparée

    by_cat = {q["cat"]: q for q in conv["qa"]}
    assert by_cat[4]["need"] == 1 and by_cat[4]["gold"] == {"D1:2"}
    assert by_cat[1]["need"] == 2 and by_cat[1]["gold"] == {"D1:2", "D2:1"}   # multi-saut
    assert conv["qa_adv"][0]["cat"] == 5


def test_max_sessions_drops_late_sessions_and_trims_orphaned_evidence():
    conv = locomo.prepare_conversation(SAMPLE2, max_sessions=1)
    assert len(conv["sessions"]) == 1
    # la question multi-saut garde son evidence RÉSOLUBLE (D1:2), D2:1 (orphelin) retiré
    by_cat = {q["cat"]: q for q in conv["qa"]}
    assert by_cat[1]["gold"] == {"D1:2"} and by_cat[1]["need"] == 1
