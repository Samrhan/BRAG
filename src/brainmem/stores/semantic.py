"""Store sémantique = néocortex (doc 01 §3/§4, doc 02 §4).

Un graphe ``networkx`` qui porte deux choses :

1. Le *graphe de connaissances* façon HippoRAG : noeuds-phrases (entités/relations)
   + noeuds-passages reliés par des arêtes ``contains``. Sert au PPR.
2. La *couche sémantique* : noeuds ``SemanticNode`` (claims, résumés/gist) que la
   consolidation crée et que la reconsolidation édite.

Les arêtes portent un poids renforcé par co-récupération (hebbien) et qui décroît
sinon. Identités déterministes pour les phrases/passages -> les mentions répétées
convergent vers le même noeud (séparation/fusion de motif).
"""

from __future__ import annotations

import math
import re
from typing import Optional

import networkx as nx
import numpy as np

from ..clock import Clock, system_clock
from ..models import Edge, EdgeType, NodeType, SemanticNode

_WS = re.compile(r"\s+")


def _slug(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


class SemanticStore:
    def __init__(self, clock: Clock = system_clock) -> None:
        self._clock = clock
        self.graph = nx.DiGraph()
        self._phrase_cache: Optional[tuple] = None
        self._sem_cache: dict = {}

    # --- noeuds-phrases (graphe de connaissances) ----------------------------
    def ensure_phrase(self, text: str, embedding: np.ndarray) -> str:
        node_id = "ph:" + _slug(text)
        if node_id not in self.graph:
            self.graph.add_node(
                node_id, kind="phrase", text=text,
                embedding=np.asarray(embedding, dtype=np.float32),
            )
            self._phrase_cache = None
        return node_id

    def ensure_passage(self, episode_id: str) -> str:
        node_id = "ps:" + episode_id
        if node_id not in self.graph:
            self.graph.add_node(node_id, kind="passage", episode_id=episode_id)
        return node_id

    def passage_episode(self, node_id: str) -> Optional[str]:
        if node_id in self.graph and self.graph.nodes[node_id].get("kind") == "passage":
            return self.graph.nodes[node_id]["episode_id"]
        return None

    # --- arêtes --------------------------------------------------------------
    def _set_edge(self, src: str, dst: str, etype: EdgeType, weight: float) -> None:
        now = self._clock()
        self.graph.add_edge(src, dst, type=etype, weight=float(weight), last_reinforced=now)

    def add_relation(self, src_phrase: str, dst_phrase: str, weight: float = 1.0) -> None:
        self._set_edge(src_phrase, dst_phrase, EdgeType.RELATION, weight)

    def add_contains(self, passage_id: str, phrase_id: str, weight: float = 1.0) -> None:
        self._set_edge(passage_id, phrase_id, EdgeType.CONTAINS, weight)

    def get_edge(self, src: str, dst: str) -> Optional[Edge]:
        if self.graph.has_edge(src, dst):
            d = self.graph.edges[src, dst]
            return Edge(src, dst, d.get("type", EdgeType.RELATION),
                        d.get("weight", 1.0), d.get("last_reinforced", 0.0))
        return None

    def reinforce_edge(self, a: str, b: str, etype: EdgeType, lr: float) -> float:
        """Renforcement hebbien à saturation douce : w += lr * (1 - w)."""
        now = self._clock()
        if self.graph.has_edge(a, b):
            d = self.graph.edges[a, b]
            w = d.get("weight", 0.0)
            w = w + lr * (1.0 - w)
            d["weight"], d["last_reinforced"] = w, now
        else:
            w = lr  # depuis 0 : w = 0 + lr*(1-0)
            self.graph.add_edge(a, b, type=etype, weight=w, last_reinforced=now)
        return w

    def decay_edges(self, lambda_: float) -> int:
        """Décroissance temporelle des poids d'arête non renforcés.

        ``last_reinforced`` sert d'horodatage « as-of » : on l'avance à ``now``
        après matérialisation, sinon une passe de worker re-décroîtrait sur tout
        l'intervalle écoulé depuis le dernier RENFORCEMENT à chaque appel
        (décroissance composée à tort).
        """
        now = self._clock()
        n = 0
        for _, _, d in self.graph.edges(data=True):
            dt = max(0.0, now - d.get("last_reinforced", now))
            if dt > 0 and lambda_ > 0:
                d["weight"] = d.get("weight", 0.0) * math.exp(-lambda_ * dt)
                d["last_reinforced"] = now
                n += 1
        return n

    def combine_edge(self, src: str, dst: str, etype: EdgeType, weight: float) -> float:
        """Absorbe un poids d'arête (fusion de noeuds) : combinaison directe des
        poids, BORNÉE à 1.0. À ne pas confondre avec ``reinforce_edge`` dont le
        4e argument est un *taux d'apprentissage*."""
        now = self._clock()
        if self.graph.has_edge(src, dst):
            d = self.graph.edges[src, dst]
            w = min(1.0, d.get("weight", 0.0) + weight)
            d["weight"], d["last_reinforced"] = w, now
        else:
            w = min(1.0, weight)
            self.graph.add_edge(src, dst, type=etype, weight=w, last_reinforced=now)
        return w

    # --- noeuds sémantiques (claims, résumés/gist) ---------------------------
    def add_semantic_node(self, node: SemanticNode) -> SemanticNode:
        if node.created_at == 0.0:
            node.created_at = self._clock()
        node.updated_at = node.updated_at or node.created_at
        nid = "sn:" + node.id
        self.graph.add_node(nid, kind="semantic", data=node)
        # lien de provenance vers les passages sources (réversibilité/traçabilité)
        for ep_id in node.derived_from:
            pid = self.ensure_passage(ep_id)
            self._set_edge(nid, pid, EdgeType.DERIVED, 1.0)
        self._sem_cache.pop(node.type, None)
        return node

    def get_semantic_node(self, node_id: str) -> Optional[SemanticNode]:
        nid = node_id if node_id.startswith("sn:") else "sn:" + node_id
        if nid in self.graph and self.graph.nodes[nid].get("kind") == "semantic":
            return self.graph.nodes[nid]["data"]
        return None

    def update_semantic_node(self, node: SemanticNode) -> None:
        node.updated_at = self._clock()
        self.graph.nodes["sn:" + node.id]["data"] = node
        self._sem_cache.pop(node.type, None)

    def semantic_nodes(self, type_: Optional[NodeType] = None) -> list[SemanticNode]:
        out = []
        for _, attrs in self.graph.nodes(data=True):
            if attrs.get("kind") == "semantic":
                node: SemanticNode = attrs["data"]
                if type_ is None or node.type == type_:
                    out.append(node)
        return out

    def semantic_matrix(self, type_: Optional[NodeType] = None):
        """(ids, matrice) des noeuds sémantiques, pour la récupération du gist /
        la sélection des candidats à la reconsolidation."""
        nodes = self.semantic_nodes(type_)
        if not nodes:
            return tuple(), np.zeros((0, 0), dtype=np.float32)
        ids = tuple(n.id for n in nodes)
        mat = np.vstack([n.embedding for n in nodes]).astype(np.float32)
        return ids, mat

    # --- matrices pour la récupération ---------------------------------------
    def phrase_matrix(self):
        """(node_ids, matrice, textes) des noeuds-phrases pour le query-to-triple."""
        if self._phrase_cache is None:
            ids, embs, texts = [], [], []
            for nid, attrs in self.graph.nodes(data=True):
                if attrs.get("kind") == "phrase":
                    ids.append(nid)
                    embs.append(attrs["embedding"])
                    texts.append(attrs["text"])
            mat = (np.vstack(embs).astype(np.float32) if embs
                   else np.zeros((0, 0), dtype=np.float32))
            self._phrase_cache = (tuple(ids), mat, tuple(texts))
        return self._phrase_cache

    # --- fusion de synonymes (Stage 2) ---------------------------------------
    def merge_phrases(self, keep_id: str, drop_id: str) -> None:
        """Fusionne deux noeuds-phrases synonymes : redirige les arêtes vers
        ``keep_id`` puis retire ``drop_id``. Réorganisation du graphe."""
        if keep_id not in self.graph or drop_id not in self.graph or keep_id == drop_id:
            return
        for pred in list(self.graph.predecessors(drop_id)):
            d = self.graph.edges[pred, drop_id]
            self.combine_edge(pred, keep_id, d.get("type", EdgeType.RELATION),
                              d.get("weight", 0.0))
        for succ in list(self.graph.successors(drop_id)):
            d = self.graph.edges[drop_id, succ]
            self.combine_edge(keep_id, succ, d.get("type", EdgeType.RELATION),
                              d.get("weight", 0.0))
        self.graph.remove_node(drop_id)
        self._phrase_cache = None
