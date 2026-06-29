"""Chargeur LoCoMo — conversations très longues multi-sessions (Stage 2).

LoCoMo (Maharana et al. 2024) : 10 conversations entre deux locuteurs, étalées sur
de nombreuses sessions DATÉES (jours différents), avec des QA dont l'« evidence »
pointe les tours de dialogue qui portent la réponse. Idéal pour le critère central
Stage 2 : un flux d'interactions qui grossit dans le temps.

Source : fichier JSON unique du dépôt officiel (téléchargé + caché, sans dépendance).
Le parsing renvoie les sessions EN ORDRE TEMPOREL (tours avec ``dia_id``) et les QA
(question, réponse, evidence = dia_ids, catégorie). Le harnais décide quoi en faire.

Catégories LoCoMo : 1=multi-saut, 2=temporel, 3=open-domain (savoir du monde),
4=single-saut, 5=adversarial (« non mentionné » / sans evidence exploitable).
"""

from __future__ import annotations

import json
import pathlib
import re
import urllib.request
from datetime import datetime

_CACHE = pathlib.Path(__file__).resolve().parent / ".cache"
_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
_FILE = _CACHE / "locomo10.json"

_SESSION_RE = re.compile(r"^session_(\d+)$")
_DATE_FMT = "%I:%M %p on %d %B, %Y"   # ex. "1:56 pm on 8 May, 2023"


def _epoch(date_str: str) -> float:
    """Horodatage (s) d'une date de session. Lève si illisible — un axe temporel
    aplati tuerait la décroissance et les questions temporelles (cat 2)."""
    return datetime.strptime(date_str.strip(), _DATE_FMT).timestamp()


def _need(evidence) -> int:
    """Session la plus tardive parmi les dia_ids d'evidence (« D{sess}:{turn} »)."""
    return max(int(e.split(":")[0].lstrip("D")) for e in evidence)


def _load_raw() -> list[dict]:
    if not _FILE.exists():
        _CACHE.mkdir(exist_ok=True)
        req = urllib.request.Request(_URL, headers={"User-Agent": "brainmem-eval"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            _FILE.write_bytes(resp.read())
    return json.loads(_FILE.read_text())


def _turn_text(turn: dict) -> str:
    # certains tours sont des images : on retombe sur la légende si pas de texte
    return (turn.get("text") or turn.get("blip_caption") or turn.get("caption") or "").strip()


def parse_sample(sample: dict) -> tuple[list[dict], list[dict]]:
    """``(sessions, qa)``. Pur (testable hors-ligne).

    ``sessions`` : liste ORDONNÉE de ``{session:int, date_time:str, turns:[...]}``,
    chaque tour = ``{dia_id, speaker, text}`` (texte non vide).
    ``qa`` : liste de ``{question, answer, evidence:[dia_id], category:int}``.
    """
    conv = sample["conversation"]
    sess_keys = sorted(
        (k for k in conv if _SESSION_RE.match(k)),
        key=lambda k: int(_SESSION_RE.match(k).group(1)),
    )
    sessions: list[dict] = []
    for k in sess_keys:
        idx = int(_SESSION_RE.match(k).group(1))
        turns = []
        for t in conv[k]:
            text = _turn_text(t)
            if not text:
                continue
            turns.append({
                "dia_id": t.get("dia_id", ""),
                "speaker": t.get("speaker", ""),
                "text": text,
            })
        if turns:
            sessions.append({
                "session": idx,
                "date_time": conv.get(f"{k}_date_time", ""),
                "turns": turns,
            })

    qa = []
    for q in sample.get("qa", []):
        qa.append({
            "question": str(q.get("question", "")),
            "answer": str(q.get("answer", "")),
            "evidence": [str(e) for e in (q.get("evidence") or [])],
            "category": q.get("category"),
        })
    return sessions, qa


def load(sample_idx: int = 0) -> tuple[list[dict], list[dict]]:
    return parse_sample(_load_raw()[sample_idx])


def num_samples() -> int:
    return len(_load_raw())


def prepare_conversation(
    sample: dict, max_sessions: int | None = None, include_adversarial: bool = False
) -> dict:
    """Met UNE conversation au format harnais (pur, testable hors-ligne) :

    - ``sessions`` ordonnées + ``epoch`` (vrai écart inter-session pour l'horloge) ;
    - ``qa`` : chaque question -> ``{question, gold:set(dia_ids résolubles), cat,
      need:int}``. On filtre l'evidence aux dia_ids RÉELLEMENT présents (après
      troncature de sessions) et on écarte les questions sans evidence résoluble.
    - les questions adversariales (cat 5) vont dans ``qa_adv`` (hors entête), sauf
      ``include_adversarial`` (leur evidence existe mais la réponse est « non
      mentionné » : les noter dans le recall principal confondrait couverture et
      répondabilité)."""
    sessions, qa = parse_sample(sample)
    if max_sessions is not None:
        sessions = sessions[:max_sessions]   # on coupe des sessions ENTIÈRES tardives
    for s in sessions:
        s["epoch"] = _epoch(s["date_time"])
    dia_ok = {t["dia_id"] for s in sessions for t in s["turns"]}

    clean, adv, dropped = [], [], 0
    for q in qa:
        resolvable = [e for e in q["evidence"] if e in dia_ok]
        if not resolvable:
            dropped += 1
            continue
        item = {
            "question": q["question"], "gold": set(resolvable),
            "cat": q["category"], "need": _need(resolvable),
        }
        # Seule la cat-5 (adversarial, « non mentionné ») sort de l'entête : sa
        # réponse est non répondable, donc un fort evidence-recall y confondrait
        # couverture et répondabilité. La cat-3 (open-domain) RESTE dans l'entête :
        # on mesure l'evidence-recall (récupère-t-on les tours-or, qui SONT dans la
        # conversation), pas la justesse de réponse — c'est bien ancré conversation.
        if q["category"] == 5 and not include_adversarial:
            adv.append(item)
        else:
            clean.append(item)
    conv = sample["conversation"]
    return {
        "id": sample.get("sample_id", "conv"),
        "speakers": (conv.get("speaker_a"), conv.get("speaker_b")),
        "sessions": sessions, "qa": clean, "qa_adv": adv, "dropped": dropped,
    }


def load_conversations(
    conv_ids: list[int] | None = None, n: int = 1,
    max_sessions: int | None = None, include_adversarial: bool = False,
) -> list[dict]:
    raw = _load_raw()
    ids = conv_ids if conv_ids is not None else list(range(min(n, len(raw))))
    return [prepare_conversation(raw[i], max_sessions, include_adversarial) for i in ids]
