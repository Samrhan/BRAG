"""Modèles de données (doc 02 §4).

Principe non négociable (CLAUDE.md, doc 01 §1) : séparer l'*index/identité* d'une
mémoire de son *contenu/force*. Concrètement : ``id`` + ``embedding`` + ``sparse_key``
forment l'index ; ``strength`` est un scalaire mutable séparé.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


def new_id() -> str:
    return uuid.uuid4().hex


class NodeType(str, Enum):
    ENTITY = "entity"
    CLAIM = "claim"
    SUMMARY = "summary"      # le « gist » produit par la consolidation (Stage 2)
    PASSAGE = "passage"      # noeud-passage (codage dense, façon HippoRAG 2)


class EdgeType(str, Enum):
    RELATION = "relation"        # triplet sujet -> objet
    CONTEXT = "context"
    CO_RETRIEVAL = "co_retrieval"  # renforcé par co-récupération (hebbien)
    SYNONYM = "synonym"
    CONTAINS = "contains"        # passage -> phrase/entité
    DERIVED = "derived"          # résumé -> épisode source


@dataclass
class Episode:
    """Trace épisodique brute (store rapide = hippocampe).

    Append-only : on ne mute jamais ``content`` (réversibilité). On mute la
    *force* et les compteurs d'accès ; l'oubli n'archive (réversible), il ne
    supprime pas.
    """

    content: str
    embedding: np.ndarray
    sparse_key: np.ndarray
    salience: float = 1.0           # surprise/nouveauté à l'encodage (FIXE)
    strength: float = 1.0           # force mutable (décroît, monte au rappel)
    access_count: int = 0
    id: str = field(default_factory=new_id)
    last_access: float = 0.0
    created_at: float = 0.0
    consolidated: bool = False      # déjà abstrait par le worker ?
    archived: bool = False          # oubli réversible (cold tier)
    source_refs: list[str] = field(default_factory=list)
    gist_refs: list[str] = field(default_factory=list)  # résumés qui le couvrent


@dataclass
class SemanticNode:
    """Noeud du store lent (néocortex) : entité, claim ou résumé (gist)."""

    content: str
    embedding: np.ndarray
    type: NodeType = NodeType.CLAIM
    strength: float = 1.0
    confidence: float = 0.5         # 0..1, gating de reconsolidation
    derived_from: list[str] = field(default_factory=list)  # épisodes sources
    version: int = 1
    id: str = field(default_factory=new_id)
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class Edge:
    src: str
    dst: str
    type: EdgeType = EdgeType.RELATION
    weight: float = 1.0
    last_reinforced: float = 0.0


@dataclass
class MemoryVersion:
    """Audit de reconsolidation : chaque édition en place est versionnée avant."""

    node_id: str
    version: int
    content_before: str
    content_after: str
    reason: str
    confidence_at_edit: float
    timestamp: float


@dataclass
class Verdict:
    """Résultat de la comparaison LLM stored vs contexte (reconsolidation)."""

    label: str        # "consistent" | "contradicts" | "extends"
    confidence: float  # 0..1

    @property
    def actionable(self) -> bool:
        return self.label in ("contradicts", "extends")
