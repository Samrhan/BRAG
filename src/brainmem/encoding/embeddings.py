"""Embeddings denses (codage distribué).

Deux implémentations derrière le même protocole :

- ``HashingEmbedder`` : déterministe, sans dépendance, sans réseau. Hashing de
  tokens + bigrammes signés -> vecteur L2-normalisé. La similarité cosinus
  reflète le recouvrement lexical : suffisant pour le POC, les tests et le mode
  hors-ligne. C'est le DÉFAUT.
- ``SentenceTransformerEmbedder`` : vrai modèle (``sentence-transformers``),
  importé paresseusement. À activer quand on veut de la sémantique réelle.

Le goulot d'un vrai système est le modèle ; on le rend interchangeable pour ne
pas se coupler à un fournisseur (doc 02 §principes).
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@runtime_checkable
class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Retourne une matrice (n, dim) de vecteurs L2-normalisés (float32)."""
        ...


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


def encode_one(embedder: Embedder, text: str) -> np.ndarray:
    return embedder.encode([text])[0]


def _tokens(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    # bigrammes pour capter un peu d'ordre/de contexte
    bigrams = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return toks + bigrams


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    h = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    n = int.from_bytes(h, "little")
    bucket = n % dim
    sign = 1.0 if (n >> 63) & 1 else -1.0
    return bucket, sign


class HashingEmbedder:
    """Embedder déterministe par hachage de features (feature hashing)."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim doit être > 0")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for feat in _tokens(text):
                bucket, sign = _hash_feature(feat, self._dim)
                out[i, bucket] += sign
        return _normalize_rows(out)


class SentenceTransformerEmbedder:
    """Vrai modèle, importé paresseusement (dépendance optionnelle)."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dépend de l'install
            raise ImportError(
                "sentence-transformers n'est pas installé. "
                "Installez l'extra : pip install -e '.[embeddings]', "
                "ou utilisez config.embedder='hashing'."
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True
        )
        return vecs.astype(np.float32)


class OllamaEmbedder:
    """Embeddings LOCAUX via Ollama (stdlib ``urllib``, aucune dépendance Python).

    Stack 100% local sur le M5 sans installer torch/sentence-transformers. La
    dimension est sondée paresseusement au premier encodage (puis mise en cache).
    Pré-requis : ``ollama pull <model>`` (p.ex. ``nomic-embed-text``, ``bge-m3``).
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str = "http://localhost:11434",
        timeout: float = 60.0,
    ) -> None:
        self._model = model
        self._host = host.rstrip("/")
        self._timeout = timeout
        self._dim: int | None = None

    def _embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        import json
        import urllib.error
        import urllib.request

        # /api/embed accepte une LISTE en entrée -> 1 seul aller-retour HTTP.
        payload = {"model": self._model, "input": list(texts)}
        req = urllib.request.Request(
            f"{self._host}/api/embed",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # Contrairement au LLM, l'embedder NE retombe PAS sur un autre fournisseur :
        # changer d'espace vectoriel en cours de route corromprait l'index. On
        # échoue donc avec un message actionnable.
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # serveur JOIGNABLE mais requête rejetée (entrée invalide, modèle absent…)
            detail = exc.read().decode("utf-8", "ignore")[:200]
            raise RuntimeError(
                f"OllamaEmbedder : requête rejetée par {self._host}/api/embed "
                f"(HTTP {exc.code}). Modèle '{self._model}' tiré ? Détail: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise RuntimeError(
                f"OllamaEmbedder : serveur injoignable sur {self._host}. "
                f"Démarrez-le (`ollama serve`) et tirez le modèle "
                f"(`ollama pull {self._model}`). L'embedder ne peut pas basculer "
                "vers un autre fournisseur sans corrompre l'espace vectoriel."
            ) from exc
        return np.asarray(body["embeddings"], dtype=np.float32)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self._embed_batch(["dimension probe"]).shape[1])
        return self._dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim if self._dim else 0), dtype=np.float32)
        mat = self._embed_batch(texts)
        self._dim = int(mat.shape[1])
        return _normalize_rows(mat)


def get_embedder(config) -> Embedder:
    """Fabrique selon la config."""
    if config.embedder == "hashing":
        return HashingEmbedder(dim=config.embedding_dim)
    if config.embedder == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name=config.embedding_model)
    if config.embedder == "ollama":
        return OllamaEmbedder(model=config.ollama_embed_model, host=config.ollama_host)
    raise ValueError(f"embedder inconnu : {config.embedder!r}")
