"""Abstraction épisode -> sémantique (doc 01 §4, doc 02 §8.2).

Consolidation systémique : on regroupe les épisodes liés et, pour chaque grappe,
on demande au LLM un **résumé sémantique décontextualisé** (le gist). On écrit un
``SemanticNode(type=summary)`` avec ``derived_from`` vers les épisodes sources.

On GARDE LES DEUX NIVEAUX : on n'efface pas les épisodes bruts, on ajoute la
couche gist (les épisodes sont marqués ``consolidated`` et pointent leur gist).
La récupération choisira selon la requête (détail épisodique vs résumé).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models import NodeType, SemanticNode


@dataclass
class AbstractionResult:
    summaries: list = field(default_factory=list)
    consolidated_ids: list = field(default_factory=list)


def cluster_episodes(episodes, config) -> list[list]:
    """Regroupement glouton par similarité d'embedding (cosinus >= seuil)."""
    clusters: list[list] = []
    centroids: list[np.ndarray] = []
    for ep in episodes:
        emb = np.asarray(ep.embedding, dtype=np.float32)
        best_i, best_sim = -1, config.cluster_sim_threshold
        for i, c in enumerate(centroids):
            sim = float(c @ emb)
            if sim >= best_sim:
                best_i, best_sim = i, sim
        if best_i == -1:
            clusters.append([ep])
            centroids.append(emb.copy())
        else:
            clusters[best_i].append(ep)
            c = np.mean([e.embedding for e in clusters[best_i]], axis=0)
            n = np.linalg.norm(c)
            centroids[best_i] = (c / n).astype(np.float32) if n > 0 else c
    return clusters


def abstract_clusters(
    clusters, semantic_store, llm, embedder, config, now: float
) -> AbstractionResult:
    result = AbstractionResult()
    for cluster in clusters:
        if len(cluster) < config.cluster_min_size:
            continue
        contents = [ep.content for ep in cluster]
        gist = llm.summarize(contents)
        if not gist.strip():
            continue
        emb = embedder.encode([gist])[0]
        salience = float(np.mean([ep.salience for ep in cluster]))
        node = SemanticNode(
            content=gist, embedding=np.asarray(emb, dtype=np.float32),
            type=NodeType.SUMMARY, confidence=min(1.0, 0.5 + 0.1 * len(cluster)),
            strength=min(1.0, salience), derived_from=[ep.id for ep in cluster],
            created_at=now, updated_at=now,
        )
        semantic_store.add_semantic_node(node)  # crée les arêtes DERIVED -> passages
        result.summaries.append(node)
        for ep in cluster:
            ep.consolidated = True
            if node.id not in ep.gist_refs:
                ep.gist_refs.append(node.id)
            result.consolidated_ids.append(ep.id)
    return result


def merge_synonyms(semantic_store, threshold: float = 0.97) -> int:
    """Fusionne les noeuds-phrases quasi-identiques (réorganisation du graphe).

    Seuil élevé par prudence (sur-fusion = dérive). Réversibilité : la fusion
    redirige les arêtes, elle ne perd pas la connectivité.
    """
    ids, mat, _ = semantic_store.phrase_matrix()
    if len(ids) < 2:
        return 0
    merged = 0
    dropped: set[str] = set()
    for i in range(len(ids)):
        if ids[i] in dropped:
            continue
        for j in range(i + 1, len(ids)):
            if ids[j] in dropped:
                continue
            if float(mat[i] @ mat[j]) >= threshold:
                semantic_store.merge_phrases(ids[i], ids[j])
                dropped.add(ids[j])
                merged += 1
    return merged
