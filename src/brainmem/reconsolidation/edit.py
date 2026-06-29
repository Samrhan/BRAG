"""Reconsolidation : édition en place au rappel (doc 01 §7, doc 02 §7.4).

Quand une mémoire sémantique est réactivée ET que le contexte courant la
**contredit** ou l'**étend**, on ouvre une brève « fenêtre labile » et on édite
la mémoire en place au lieu d'empiler un doublon.

Garde-fous NON NÉGOCIABLES (CLAUDE.md) :
- provenance conservée (``derived_from``) ;
- versioning AVANT toute écriture (``MemoryVersion``, réversible) ;
- édition seulement si ``confidence > tau`` ;
- mode repli ``add_only`` : on n'édite jamais, on ajoute un noeud.

La reconsolidation cible la couche SÉMANTIQUE (claims/résumés), jamais les
épisodes bruts (append-only). C'est la traduction directe de la dissociation
épisodique/sémantique.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..models import MemoryVersion, NodeType, SemanticNode, Verdict
from ..retrieval.vector import vector_search

_CANDIDATE_TYPES = (NodeType.CLAIM, NodeType.SUMMARY)


@dataclass
class ReconAction:
    kind: str                 # "created" | "reinforced" | "edited" | "none"
    node_id: Optional[str]
    verdict: Optional[Verdict] = None
    versioned: bool = False


def _best_candidate(semantic_store, embedding: np.ndarray):
    nodes = [n for n in semantic_store.semantic_nodes() if n.type in _CANDIDATE_TYPES]
    if not nodes:
        return None, 0.0
    ids = tuple(n.id for n in nodes)
    mat = np.vstack([n.embedding for n in nodes]).astype(np.float32)
    hits = vector_search(embedding, ids, mat, 1)
    if not hits:
        return None, 0.0
    nid, sim = hits[0]
    by_id = {n.id: n for n in nodes}
    return by_id[nid], sim


def _create_claim(
    semantic_store, content: str, embedding: np.ndarray, confidence: float,
    derived_from: Optional[str], now: float,
) -> SemanticNode:
    node = SemanticNode(
        content=content, embedding=np.asarray(embedding, dtype=np.float32),
        type=NodeType.CLAIM, confidence=confidence,
        derived_from=[derived_from] if derived_from else [],
        created_at=now, updated_at=now,
    )
    semantic_store.add_semantic_node(node)
    return node


def integrate(
    context_text: str,
    context_embedding: np.ndarray,
    semantic_store,
    version_store,
    llm,
    embedder,
    config,
    now: float,
    *,
    allow_create: bool,
    allow_edit: bool = True,
    derived_from: Optional[str] = None,
    initial_confidence: float = 0.5,
) -> ReconAction:
    """Intègre une observation dans la couche sémantique.

    - si une mémoire proche existe et est COHÉRENTE : on la renforce (pas de doublon) ;
    - si elle est CONTREDITE/ÉTENDUE avec confiance > tau ET ``allow_edit`` :
      versioning + édition ;
    - sinon, en mode écriture (``allow_create``), on crée un nouveau claim ;
      en mode rappel pur, on ne touche à rien.

    ``allow_edit=False`` (chemin de LECTURE) : une simple requête n'est PAS une
    assertion ; on interdit l'édition destructive d'un fait stocké par une requête
    qui « contredit » par hasard. La lecture ne peut que renforcer (consolider la
    croyance au rappel), jamais réécrire.
    """
    cand, sim = _best_candidate(semantic_store, context_embedding)

    if cand is None or sim < config.reconsolidation_sim_floor:
        if allow_create:
            node = _create_claim(
                semantic_store, context_text, context_embedding,
                initial_confidence, derived_from, now,
            )
            return ReconAction("created", node.id)
        return ReconAction("none", None)

    verdict = llm.compare(cand.content, context_text)

    # Cohérent : deux cas.
    # - vrai quasi-doublon (sim très haute) -> renforcer la croyance, pas de doublon ;
    # - fait distinct mais cohérent (sim modérée) -> on CRÉE un nouveau claim, sinon
    #   on perdrait l'information (sur-fusion = perte de faits).
    if verdict.label == "consistent":
        if sim >= config.claim_dedup_sim:
            cand.confidence = min(1.0, max(cand.confidence, sim))
            if derived_from and derived_from not in cand.derived_from:
                cand.derived_from.append(derived_from)
            semantic_store.update_semantic_node(cand)
            return ReconAction("reinforced", cand.id, verdict)
        if allow_create:
            node = _create_claim(
                semantic_store, context_text, context_embedding,
                initial_confidence, derived_from, now,
            )
            return ReconAction("created", node.id, verdict)
        return ReconAction("none", cand.id, verdict)

    # Contradiction/extension à confiance suffisante -> fenêtre labile : éditer.
    if (
        verdict.actionable
        and verdict.confidence > config.reconsolidation_tau
        and not config.reconsolidation_add_only
        and allow_edit
    ):
        merged = llm.merge(cand.content, context_text, verdict)
        version_store.save(
            MemoryVersion(
                node_id=cand.id, version=cand.version,
                content_before=cand.content, content_after=merged,
                reason=f"reconsolidation/{verdict.label}: {context_text[:120]}",
                confidence_at_edit=verdict.confidence, timestamp=now,
            )
        )
        cand.content = merged
        cand.embedding = embedder.encode([merged])[0]
        cand.confidence = verdict.confidence
        cand.version += 1
        if derived_from and derived_from not in cand.derived_from:
            cand.derived_from.append(derived_from)
        semantic_store.update_semantic_node(cand)
        return ReconAction("edited", cand.id, verdict, versioned=True)

    # Actionnable mais sous le seuil, OU mode repli add_only : ne pas éditer.
    if allow_create:
        node = _create_claim(
            semantic_store, context_text, context_embedding,
            initial_confidence, derived_from, now,
        )
        return ReconAction("created", node.id, verdict)
    return ReconAction("none", cand.id, verdict)
