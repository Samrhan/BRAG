"""Chargeur MuSiQue (multi-saut 2-4, DUR) — un VRAI dataset (doc 02 §10).

MuSiQue est plus difficile que HotpotQA : 20 paragraphes par question (donc
beaucoup plus de distracteurs) et des questions compositionnelles 2-4 sauts. C'est
là que le retrouveur dense a le plus de marge à perdre, donc le meilleur test de
l'apport du graphe/PPR.

Même mécanique que ``hotpot`` : API « dataset viewer » HF (HTTP, sans dépendance),
cache local. Or d'une question = ses paragraphes ``is_supporting``.
"""

from __future__ import annotations

import json
import pathlib
import urllib.parse
import urllib.request

_API = "https://datasets-server.huggingface.co/rows"
_CACHE = pathlib.Path(__file__).resolve().parent / ".cache"


def _fetch_rows(n: int, dataset: str, config: str, split: str) -> list[dict]:
    _CACHE.mkdir(exist_ok=True)
    cache_file = _CACHE / f"{dataset.replace('/', '_')}_{config}_{split}_{n}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    rows: list[dict] = []
    offset = 0
    while len(rows) < n:
        length = min(100, n - len(rows))
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split,
             "offset": offset, "length": length}
        )
        req = urllib.request.Request(
            f"{_API}?{qs}", headers={"User-Agent": "brainmem-eval"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    rows = rows[:n]
    cache_file.write_text(json.dumps(rows))
    return rows


def parse_rows(rows: list[dict]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """``(corpus, [(question, [passages_or]), ...])``. Pur (testable hors-ligne).

    On déduplique le corpus par TEXTE de paragraphe ; on ignore les questions non
    répondables ou sans paragraphe support."""
    corpus: dict[str, str] = {}              # texte -> texte (dédup par contenu)
    qa: list[tuple[str, list[str]]] = []
    for r in rows:
        if not r.get("answerable", True):
            continue
        gold: list[str] = []
        for p in r["paragraphs"]:
            text = (p.get("paragraph_text") or "").strip()
            if not text:
                continue
            corpus[text] = text
            if p.get("is_supporting"):
                gold.append(text)
        if gold:
            qa.append((r["question"], gold))
    return list(corpus.values()), qa


def load(
    n_questions: int = 20,
    min_hops: int | None = None,
    dataset: str = "dgslibisey/MuSiQue",
    config: str = "default",
    split: str = "validation",
) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """``min_hops`` filtre par nombre de sauts (longueur de la décomposition) :
    3-4 = le plus dur. ``None`` = tous. Sur-échantillonne (×3) si filtrage."""
    fetch = n_questions if not min_hops else n_questions * 3
    rows = _fetch_rows(fetch, dataset, config, split)
    if min_hops:
        rows = [r for r in rows
                if len(r.get("question_decomposition", [])) >= min_hops][:n_questions]
    return parse_rows(rows)
