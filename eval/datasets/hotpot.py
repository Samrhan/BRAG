"""Chargeur HotpotQA (multi-saut) — un VRAI dataset (doc 02 §10).

Récupère les lignes via l'API « dataset viewer » de Hugging Face (HTTP simple,
AUCUNE dépendance : juste ``urllib``). Chaque question porte ~10 paragraphes
(titre + phrases) dont 2 sont les « supporting facts » (l'or). On en fait un
corpus poolé + des paires (question, passages-or) au format attendu par
``benchmark_qa`` — exactement le setup d'évaluation de récupération de HippoRAG.

Cache local sous ``eval/datasets/.cache/`` pour des relances rapides.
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
    """Transforme les lignes brutes HotpotQA en ``(corpus, [(question, or)])``.

    Pur (sans réseau) -> testable hors-ligne. Le corpus est l'union dédupliquée
    par titre des paragraphes ; l'or d'une question = ses « supporting facts ».
    """
    corpus: dict[str, str] = {}              # titre -> texte (dédup global)
    qa: list[tuple[str, list[str]]] = []
    for r in rows:
        titles = r["context"]["title"]
        sentences = r["context"]["sentences"]
        local: dict[str, str] = {}
        for title, sents in zip(titles, sentences):
            text = " ".join(sents).strip()
            if not text:
                continue
            corpus[title] = text
            local[title] = text
        gold_titles = set(r["supporting_facts"]["title"])
        gold = [local[t] for t in gold_titles if t in local]
        if gold:                              # on ignore les questions sans or exploitable
            qa.append((r["question"], gold))
    return list(corpus.values()), qa


def load(
    n_questions: int = 20,
    qtype: str | None = None,
    dataset: str = "hotpotqa/hotpot_qa",
    config: str = "distractor",
    split: str = "validation",
) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Retourne ``(corpus_passages, [(question, [passages_or]), ...])``.

    Le corpus est l'union (dédupliquée par titre) des paragraphes de toutes les
    questions échantillonnées : les distracteurs des autres questions forment le
    bruit réaliste. L'or d'une question = ses paragraphes « supporting facts ».

    ``qtype`` filtre par type HotpotQA : ``"bridge"`` (vrai multi-saut, où le
    graphe/PPR aide) ou ``"comparison"`` (récupération indépendante). ``None`` =
    tous. On sur-échantillonne (×3) puis on filtre pour atteindre ``n_questions``.
    """
    fetch = n_questions if not qtype else n_questions * 3
    rows = _fetch_rows(fetch, dataset, config, split)
    if qtype:
        rows = [r for r in rows if r.get("type") == qtype][:n_questions]
    return parse_rows(rows)
