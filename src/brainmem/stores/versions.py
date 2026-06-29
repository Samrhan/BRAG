"""Store de versions = audit de reconsolidation (doc 02 §4, §7).

Garde-fou non négociable : toute édition en place d'une mémoire est VERSIONNÉE
avant d'écraser quoi que ce soit. La version précédente reste récupérable
(réversibilité). On conserve la provenance (la requête/le contexte qui a
déclenché l'édition) et la confiance au moment de l'édition.
"""

from __future__ import annotations

from typing import Optional

from ..models import MemoryVersion


class VersionStore:
    def __init__(self) -> None:
        self._by_node: dict[str, list[MemoryVersion]] = {}

    def save(self, version: MemoryVersion) -> MemoryVersion:
        self._by_node.setdefault(version.node_id, []).append(version)
        return version

    def history(self, node_id: str) -> list[MemoryVersion]:
        return list(self._by_node.get(node_id, []))

    def latest(self, node_id: str) -> Optional[MemoryVersion]:
        h = self._by_node.get(node_id)
        return h[-1] if h else None

    def content_before_latest(self, node_id: str) -> Optional[str]:
        """Permet de *rétablir* l'état d'avant la dernière édition (réversibilité)."""
        v = self.latest(node_id)
        return v.content_before if v else None

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_node.values())
