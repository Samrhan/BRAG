"""Fournisseur LLM, interchangeable.

L'orchestration LLM doit rester MINCE et remplaçable (doc 02 §principes : « le
goulot est le LLM, pas notre calcul »). On définit un protocole ``LLMClient`` et
deux implémentations :

- ``HeuristicLLM`` : déterministe, sans réseau, à base de règles. Fait tourner et
  tester tout le système hors-ligne. C'est le DÉFAUT.
- ``AnthropicLLM`` : vrai LLM via le SDK Anthropic (import paresseux).

Tâches LLM du système (doc 02) : extraction de triplets (OpenIE), recognition
memory (filtrage de graines PPR), score d'importance (gating v2), comparaison
pour la reconsolidation, résumé sémantique (abstraction), fusion au rappel.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import threading
import urllib.error
import urllib.request
from typing import Iterable, Protocol, Sequence, runtime_checkable

from .models import Verdict

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_SENT_RE = re.compile(r"[^.!?\n]+[.!?]?")

# Petite liste de mots-outils (EN + FR), suffisante pour le POC.
_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "at", "is", "are", "was", "were",
    "be", "been", "and", "or", "for", "with", "by", "as", "it", "its", "this",
    "that", "these", "those", "from", "into", "their", "his", "her", "they",
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "à", "au",
    "aux", "dans", "sur", "est", "sont", "était", "ce", "ces", "son", "sa",
    "ses", "leur", "leurs", "il", "elle", "ils", "elles", "qui", "que",
}
_NEG = {"not", "no", "never", "n't", "ne", "pas", "plus", "aucun", "non", "jamais"}

# Verbes/prépositions de liaison pour une OpenIE naïve.
_LINKS = [
    "is the", "are the", "is a", "are a",
    "is", "are", "was", "were", "has", "have", "had",
    "contains", "includes", "located in", "located", "lives in", "lives",
    "works at", "works for", "works", "wrote", "created", "founded", "born in",
    "born", "likes", "like", "prefers", "prefer", "loves", "enjoys", "uses",
    "discovered", "invented", "married", "studied", "leads", "led by",
    "capital of", "part of", "member of", "in", "of", "by",
]


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _content(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in _STOP]


def _content_set(text: str) -> set[str]:
    return set(_content(text))


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.findall(text) if s.strip()]


def _has_neg(text: str) -> bool:
    return bool(_NEG & set(_tokens(text)))


@runtime_checkable
class LLMClient(Protocol):
    def extract_triples(self, text: str) -> list[tuple[str, str, str]]: ...
    def recognize(self, query: str, candidates: Sequence[str]) -> list[bool]: ...
    def score_importance(self, text: str, neighbors: Sequence[str]) -> float: ...
    def compare(self, stored: str, context: str) -> Verdict: ...
    def summarize(self, texts: Sequence[str]) -> str: ...
    def merge(self, stored: str, context: str, verdict: Verdict) -> str: ...


class HeuristicLLM:
    """Implémentation déterministe à base de règles (pas de réseau)."""

    # --- OpenIE naïve --------------------------------------------------------
    def extract_triples(self, text: str) -> list[tuple[str, str, str]]:
        triples: list[tuple[str, str, str]] = []
        for sent in _sentences(text):
            low = sent.lower()
            for link in _LINKS:
                pat = f" {link} "
                idx = low.find(pat)
                if idx == -1:
                    continue
                subj = sent[:idx].strip()
                obj = sent[idx + len(pat):].strip().rstrip(".!?")
                subj_c = " ".join(_content(subj))
                obj_c = " ".join(_content(obj))
                if subj_c and obj_c:
                    triples.append((subj_c, link.strip(), obj_c))
                break  # un triplet par phrase suffit pour le POC
        return triples

    # --- Recognition memory : garder les candidats liés à la requête ---------
    def recognize(self, query: str, candidates: Sequence[str]) -> list[bool]:
        q = _content_set(query)
        return [bool(q & _content_set(c)) for c in candidates]

    # --- Score d'importance (gating v2) --------------------------------------
    def score_importance(self, text: str, neighbors: Sequence[str]) -> float:
        novel = _content_set(text)
        for n in neighbors:
            novel -= _content_set(n)
        unique = len(novel)
        return max(0.0, min(1.0, unique / 8.0))

    # --- Comparaison pour la reconsolidation ---------------------------------
    def compare(self, stored: str, context: str) -> Verdict:
        a, b = _content_set(stored), _content_set(context)
        if not a or not b:
            return Verdict("consistent", 0.0)
        shared = a & b
        only_a, only_b = a - b, b - a

        # Négation divergente sur un sujet partagé -> contradiction franche.
        if (_has_neg(stored) != _has_neg(context)) and shared:
            return Verdict("contradicts", 0.85)
        # Échange de valeur : même énoncé (fort contexte partagé) où UNE seule
        # spécificité diffère de part et d'autre (« capital is Paris » -> « Lyon »).
        # Une divergence plus large = deux faits DIFFÉRENTS sur le même sujet,
        # pas une contradiction (évite la sur-fusion / dérive).
        if len(shared) >= 2 and len(only_a) <= 1 and len(only_b) <= 1 and only_a and only_b:
            conf = min(0.9, 0.5 + 0.1 * len(shared))
            return Verdict("contradicts", conf)
        # B = sur-ensemble de A -> extension.
        if shared and only_b and not only_a:
            conf = min(0.9, 0.3 + 0.1 * len(only_b))
            return Verdict("extends", conf)
        jac = len(shared) / len(a | b)
        return Verdict("consistent", jac)

    # --- Résumé sémantique (abstraction / gist) ------------------------------
    def summarize(self, texts: Sequence[str]) -> str:
        sents: list[str] = []
        for t in texts:
            sents.extend(_sentences(t))
        if not sents:
            return ""
        # fréquence des tokens de contenu sur l'ensemble de la grappe
        freq: dict[str, int] = {}
        for s in sents:
            for tok in set(_content(s)):
                freq[tok] = freq.get(tok, 0) + 1

        def score(s: str) -> float:
            toks = _content(s)
            return sum(freq.get(t, 0) for t in toks) / (len(toks) + 1)

        # phrases uniques, classées par centralité ; on garde les plus représentatives
        seen: set[str] = set()
        uniq: list[str] = []
        for s in sorted(sents, key=score, reverse=True):
            key = " ".join(sorted(_content_set(s)))
            if key and key not in seen:
                seen.add(key)
                uniq.append(s)
        gist = " ".join(uniq[:3])
        return gist

    # --- Fusion au rappel (reconsolidation) ----------------------------------
    def merge(self, stored: str, context: str, verdict: Verdict) -> str:
        if verdict.label == "extends":
            extra = [
                s for s in _sentences(context)
                if _content_set(s) - _content_set(stored)
            ]
            return " ".join([stored.rstrip(".") + "."] + extra).strip()
        if verdict.label == "contradicts":
            # le nouveau (qui a passé le seuil de confiance) corrige l'ancien
            return context.strip()
        return stored


class AnthropicLLM:
    """Vrai LLM via le SDK Anthropic (dépendance optionnelle, import paresseux)."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001") -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dépend de l'install
            raise ImportError(
                "anthropic n'est pas installé. Installez l'extra : "
                "pip install -e '.[anthropic]', ou utilisez config.llm='heuristic'."
            ) from exc
        self._client = anthropic.Anthropic()
        self._model = model
        self._fallback = HeuristicLLM()

    def _ask_json(self, system: str, user: str):  # pragma: no cover - réseau
        import json

        msg = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            start, end = text.find("["), text.rfind("]")
        return json.loads(text[start : end + 1])

    def extract_triples(self, text: str):  # pragma: no cover - réseau
        try:
            data = self._ask_json(
                "Extract factual (subject, relation, object) triples. Keep the "
                "original language and surface terms; do not translate. "
                'JSON: {"triples": [["s","r","o"], ...]}.',
                text,
            )
            return [tuple(t) for t in data.get("triples", []) if len(t) == 3]
        except Exception:
            return self._fallback.extract_triples(text)

    def recognize(self, query: str, candidates):  # pragma: no cover - réseau
        return self._fallback.recognize(query, candidates)

    def score_importance(self, text: str, neighbors):  # pragma: no cover
        return self._fallback.score_importance(text, neighbors)

    def compare(self, stored: str, context: str) -> Verdict:  # pragma: no cover
        try:
            data = self._ask_json(
                "Compare le FAIT STOCKÉ au CONTEXTE. Réponds en JSON : "
                '{"label": "consistent|contradicts|extends", "confidence": 0..1}.',
                f"STOCKÉ: {stored}\nCONTEXTE: {context}",
            )
            return Verdict(str(data["label"]), float(data["confidence"]))
        except Exception:
            return self._fallback.compare(stored, context)

    def summarize(self, texts) -> str:  # pragma: no cover - réseau
        try:
            joined = "\n- ".join(texts)
            data = self._ask_json(
                "Summarize these episodes into one decontextualized semantic fact "
                '(the gist), in the same language as the episodes. JSON: {"summary": "..."}.',
                "- " + joined,
            )
            return str(data.get("summary", "")).strip() or self._fallback.summarize(texts)
        except Exception:
            return self._fallback.summarize(texts)

    def merge(self, stored: str, context: str, verdict: Verdict) -> str:  # pragma: no cover
        if verdict.label == "contradicts":
            return context.strip()           # la nouvelle valeur EST la résolution
        try:
            data = self._ask_json(
                "Combine the stored fact with the new context that extends it, into one "
                "standalone factual statement in the same language as the input. No "
                'meta-commentary. JSON: {"merged": "..."}.',
                f"STORED: {stored}\nCONTEXT: {context}",
            )
            return str(data.get("merged", "")).strip() or self._fallback.merge(stored, context, verdict)
        except Exception:
            return self._fallback.merge(stored, context, verdict)


class OllamaLLM:
    """LLM LOCAL via Ollama (M-series, hors-ligne, gratuit).

    Parle à l'API HTTP locale d'Ollama (``http://localhost:11434``) — AUCUNE
    dépendance Python (stdlib ``urllib``). Pensé pour router les tâches simples /
    fréquentes sur le M5 plutôt que de payer un appel distant (doc 02 §2).

    Robustesse : si le serveur est injoignable ou répond mal, chaque méthode
    retombe sur ``HeuristicLLM`` (déterministe) — le système ne casse jamais.
    On force ``format=json`` + ``temperature=0`` pour des sorties structurées et
    quasi déterministes.

    Pré-requis : installer Ollama puis ``ollama pull <model>`` (cf. README).
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b",   # défaut mesuré (cf. eval/diagnose_local_llm.py)
        host: str = "http://localhost:11434",
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._fallback = HeuristicLLM()

    # --- transport -----------------------------------------------------------
    def _generate_json(self, system: str, user: str) -> dict:
        payload = {
            "model": self.model,
            "prompt": user,
            "system": system,
            "stream": False,
            "format": "json",
            # num_predict borne la longueur de génération -> latence prévisible
            # (évite qu'un passage dense parte en longue énumération de triplets).
            "options": {"temperature": 0.0, "num_predict": 512},
        }
        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return json.loads(body["response"])

    # --- tâches « simples » : idéales pour le local --------------------------
    def extract_triples(self, text: str) -> list[tuple[str, str, str]]:
        try:
            # Instructions en anglais + « même langue que l'entrée » : un petit
            # modèle calque sinon sa sortie sur la langue du system prompt.
            data = self._generate_json(
                "Extract factual (subject, relation, object) triples from the text. "
                "Keep the ORIGINAL language and surface terms; do NOT translate. "
                'Respond STRICTLY as JSON: {"triples": [["subject","relation","object"]]}.',
                text,
            )
            out = [tuple(t) for t in data.get("triples", []) if len(t) == 3]
            return out or self._fallback.extract_triples(text)
        except Exception:
            return self._fallback.extract_triples(text)

    def recognize(self, query: str, candidates: Sequence[str]) -> list[bool]:
        if not candidates:
            return []
        try:
            data = self._generate_json(
                "For each candidate, decide if it is RELEVANT to answer the query. "
                'Respond as JSON: {"keep": [true, false, ...]} with the SAME length '
                "as the candidates list.",
                json.dumps({"query": query, "candidates": list(candidates)}),
            )
            keep = data.get("keep", [])
            if isinstance(keep, list) and len(keep) == len(candidates):
                return [bool(x) for x in keep]
            return self._fallback.recognize(query, candidates)
        except Exception:
            return self._fallback.recognize(query, candidates)

    def score_importance(self, text: str, neighbors: Sequence[str]) -> float:
        try:
            data = self._generate_json(
                "Rate from 0 to 1 the importance/novelty of the info vs the neighbors. "
                'Respond as JSON: {"importance": 0.0-1.0}.',
                json.dumps({"text": text, "neighbors": list(neighbors)}),
            )
            return max(0.0, min(1.0, float(data["importance"])))
        except Exception:
            return self._fallback.score_importance(text, neighbors)

    def compare(self, stored: str, context: str) -> Verdict:
        try:
            data = self._generate_json(
                "Compare the STORED fact to the current CONTEXT. Is the context "
                "consistent with it, does it contradict it, or extend it? Respond as "
                'JSON: {"label": "consistent|contradicts|extends", "confidence": 0.0-1.0}.',
                f"STORED: {stored}\nCONTEXT: {context}",
            )
            label = str(data["label"]).lower()
            if label not in ("consistent", "contradicts", "extends"):
                raise ValueError("label invalide")
            return Verdict(label, max(0.0, min(1.0, float(data["confidence"]))))
        except Exception:
            return self._fallback.compare(stored, context)

    # --- tâches génératives : qualité du gist / de la fusion -----------------
    def summarize(self, texts: Sequence[str]) -> str:
        try:
            data = self._generate_json(
                "Summarize these episodes into ONE decontextualized semantic fact "
                "(the gist): facts, preferences, regularities. Write in the SAME "
                'language as the episodes. Respond as JSON: {"summary": "..."}.',
                "- " + "\n- ".join(texts),
            )
            return str(data.get("summary", "")).strip() or self._fallback.summarize(texts)
        except Exception:
            return self._fallback.summarize(texts)

    def merge(self, stored: str, context: str, verdict: Verdict) -> str:
        # Contradiction : la nouvelle observation REMPLACE l'ancienne valeur ; la
        # résolution EST le nouveau fait. On ne laisse pas un petit modèle
        # « commenter » la contradiction -> déterministe et fiable.
        if verdict.label == "contradicts":
            return context.strip()
        try:
            data = self._generate_json(
                "Combine the stored fact with the new context that EXTENDS it, into "
                "ONE standalone factual statement, in the SAME language as the input. "
                'No meta-commentary. Respond as JSON: {"merged": "..."}.',
                f"STORED: {stored}\nCONTEXT: {context}",
            )
            return str(data.get("merged", "")).strip() or self._fallback.merge(
                stored, context, verdict
            )
        except Exception:
            return self._fallback.merge(stored, context, verdict)


class RoutedLLM:
    """Routeur hybride (doc 02 §2 : « tâches simples routables vers Ollama »).

    Tâches fréquentes/structurées (extraction, recognition, scoring, comparaison)
    -> client LOCAL (coût ~nul) ; tâches génératives où la qualité compte (résumé
    sémantique, fusion de croyances) -> client DISTANT. Chaque client respecte le
    protocole ``LLMClient`` ; n'importe quelle paire est routable.
    """

    _SIMPLE = {"extract_triples", "recognize", "score_importance", "compare"}

    def __init__(self, local: LLMClient, remote: LLMClient) -> None:
        self.local = local
        self.remote = remote

    def extract_triples(self, text: str):
        return self.local.extract_triples(text)

    def recognize(self, query: str, candidates: Sequence[str]):
        return self.local.recognize(query, candidates)

    def score_importance(self, text: str, neighbors: Sequence[str]) -> float:
        return self.local.score_importance(text, neighbors)

    def compare(self, stored: str, context: str) -> Verdict:
        return self.local.compare(stored, context)

    def summarize(self, texts: Sequence[str]) -> str:
        return self.remote.summarize(texts)

    def merge(self, stored: str, context: str, verdict: Verdict) -> str:
        return self.remote.merge(stored, context, verdict)


class CachedLLM:
    """Cache disque (JSONL) autour d'un ``LLMClient`` -> REPRODUCTIBILITÉ + coût.

    Les appels LLM (extraction de triplets, recognition, comparaison...) varient
    d'un run à l'autre même à température 0 (non-déterminisme GPU), ce qui rend la
    mesure graphe-vs-vecteur bruitée. En mémoïsant chaque appel par hachage de ses
    arguments (+ tag du modèle), un corpus ré-indexé produit EXACTEMENT le même
    graphe : les comparaisons deviennent reproductibles, et les re-runs instantanés.

    Le cache est append-only (une ligne JSON par entrée) : robuste aux interruptions.
    """

    def __init__(self, inner: LLMClient, path: str, model_tag: str) -> None:
        self.inner = inner
        self.path = path
        self.model_tag = model_tag
        self._mem: dict[str, object] = {}
        self._lock = threading.Lock()   # thread-safe -> autorise un pré-chauffe parallèle
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:                       # tolère une dernière ligne tronquée
                        rec = json.loads(line)  # (process tué en plein write)
                    except json.JSONDecodeError:
                        continue
                    self._mem[rec["k"]] = rec["v"]

    def _key(self, *parts) -> str:
        payload = json.dumps([self.model_tag, *parts], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _get_or_call(self, key: str, compute):
        # Double-checked : le compute() LENT (appel LLM) tourne HORS verrou -> des
        # appels concurrents s'exécutent en parallèle ; seules les écritures
        # mémoire/disque sont sérialisées (lignes JSONL jamais entrelacées).
        with self._lock:
            if key in self._mem:
                return self._mem[key]
        value = compute()
        with self._lock:
            if key in self._mem:                 # un autre thread a fini avant nous
                return self._mem[key]
            self._mem[key] = value
            if self.path:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")
        return value

    def extract_triples(self, text: str) -> list[tuple[str, str, str]]:
        v = self._get_or_call(
            self._key("extract_triples", text),
            lambda: [list(t) for t in self.inner.extract_triples(text)],
        )
        return [tuple(t) for t in v]

    def recognize(self, query: str, candidates: Sequence[str]) -> list[bool]:
        return self._get_or_call(
            self._key("recognize", query, list(candidates)),
            lambda: list(self.inner.recognize(query, candidates)),
        )

    def score_importance(self, text: str, neighbors: Sequence[str]) -> float:
        return self._get_or_call(
            self._key("score_importance", text, list(neighbors)),
            lambda: float(self.inner.score_importance(text, neighbors)),
        )

    def compare(self, stored: str, context: str) -> Verdict:
        v = self._get_or_call(
            self._key("compare", stored, context),
            lambda: {"label": (r := self.inner.compare(stored, context)).label,
                     "confidence": r.confidence},
        )
        return Verdict(v["label"], v["confidence"])

    def summarize(self, texts: Sequence[str]) -> str:
        return self._get_or_call(
            self._key("summarize", list(texts)),
            lambda: self.inner.summarize(texts),
        )

    def merge(self, stored: str, context: str, verdict: Verdict) -> str:
        return self._get_or_call(
            self._key("merge", stored, context, verdict.label, round(verdict.confidence, 4)),
            lambda: self.inner.merge(stored, context, verdict),
        )


class TaskRoutedLLM:
    """Route CHAQUE tâche LLM vers le backend adapté (doc 02 §2).

    Idée mesurée sur LoCoMo : les tâches simples ET fréquentes — `recognize`
    (filtre de pertinence avant le PPR, ~1460 appels/conversation), `compare`,
    `score_importance` — n'ont pas besoin d'un vrai LLM ; l'heuristique
    déterministe les fait gratuitement et instantanément. Les tâches sensibles à
    la qualité — `extract_triples` (le graphe), `summarize` (le gist, meilleure
    source de récup), `merge` — restent sur un vrai modèle. Énorme gain de vitesse
    sans perte de qualité sur ce qui compte.

    ``heuristic_tasks`` : noms de méthodes routées vers ``simple`` ; le reste va
    vers ``smart``.
    """

    def __init__(self, smart: LLMClient, simple: LLMClient, heuristic_tasks) -> None:
        self.smart = smart
        self.simple = simple
        self.heuristic_tasks = set(heuristic_tasks)

    def _b(self, name: str) -> LLMClient:
        return self.simple if name in self.heuristic_tasks else self.smart

    def extract_triples(self, text: str):
        return self._b("extract_triples").extract_triples(text)

    def recognize(self, query: str, candidates):
        return self._b("recognize").recognize(query, candidates)

    def score_importance(self, text: str, neighbors) -> float:
        return self._b("score_importance").score_importance(text, neighbors)

    def compare(self, stored: str, context: str) -> Verdict:
        return self._b("compare").compare(stored, context)

    def summarize(self, texts) -> str:
        return self._b("summarize").summarize(texts)

    def merge(self, stored: str, context: str, verdict: Verdict) -> str:
        return self._b("merge").merge(stored, context, verdict)


def _model_tag(config) -> str:
    base = {
        "heuristic": "heuristic",
        "anthropic": config.anthropic_model,
        "ollama": config.ollama_model,
        "routed": f"routed:{config.ollama_model}+{config.anthropic_model}",
    }.get(config.llm, config.llm)
    routed = getattr(config, "route_to_heuristic", ())
    if routed:  # cache namespace distinct du run « full » (sinon collision)
        base += "|h:" + ",".join(sorted(routed))
    return base


def get_llm(config) -> LLMClient:
    inner = _build_llm(config)
    routed = getattr(config, "route_to_heuristic", ())
    if routed:
        inner = TaskRoutedLLM(inner, HeuristicLLM(), routed)
    cache = getattr(config, "llm_cache", "")
    if cache:
        return CachedLLM(inner, cache, _model_tag(config))
    return inner


def warm_extract_cache(llm, contents: Iterable[str], workers: int = 4) -> int:
    """Pré-chauffe le cache d'extraction EN PARALLÈLE avant l'ingestion séquentielle.

    `extract_triples` est une fonction PURE du texte (indépendante de l'état du
    store) -> on peut l'exécuter en parallèle pour TOUS les tours d'avance, ce qui
    remplit le cache LLM. La passe d'ingestion séquentielle — gating/reconsolidation,
    ORDRE-DÉPENDANTE et donc INCHANGÉE — ne fait alors que des cache-hits : latence
    LLM d'extraction ~0. Les sémantiques (gating, surprise, graphe) sont identiques
    bit à bit à un run séquentiel : on ne fait que DÉPLACER *quand* l'extraction est
    calculée, pas *quoi*.

    No-op si le LLM n'est pas caché (sinon le travail parallèle serait jeté puis
    refait en séquentiel) ou si ``workers<=1``. Le gain réel exige un serveur Ollama
    concurrent : démarrer ``ollama serve`` avec ``OLLAMA_NUM_PARALLEL>=workers``
    (sinon les requêtes se sérialisent côté serveur). Retourne le nombre de contenus
    uniques chauffés.
    """
    if workers <= 1 or not isinstance(llm, CachedLLM):
        return 0
    seen: set[str] = set()
    uniq: list[str] = []
    for c in contents:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    if not uniq:
        return 0

    def _one(text: str) -> None:
        try:
            llm.extract_triples(text)
        except Exception:           # un échec sera recalculé en séquentiel
            pass                    # (extract_triples a déjà son propre repli)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, uniq))
    return len(uniq)


def _build_llm(config) -> LLMClient:
    if config.llm == "heuristic":
        return HeuristicLLM()
    if config.llm == "anthropic":
        return AnthropicLLM(model=config.anthropic_model)
    if config.llm == "ollama":
        return OllamaLLM(model=config.ollama_model, host=config.ollama_host)
    if config.llm == "routed":
        return RoutedLLM(
            local=OllamaLLM(model=config.ollama_model, host=config.ollama_host),
            remote=AnthropicLLM(model=config.anthropic_model),
        )
    raise ValueError(f"llm inconnu : {config.llm!r}")
