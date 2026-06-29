"""Worker de consolidation = « sommeil » offline (doc 01 §5, doc 02 §8.5).

Batch qui réorganise la mémoire et la fait s'améliorer avec l'usage. Une passe
(``run_once``) enchaîne :

1. décroissance des arêtes (matérialisée) ;
2. priorisation des épisodes (rejeu priorisé) ;
3. abstraction épisode -> sémantique (gist) ;
4. rafraîchissement des mémoires à forte valeur (auto-entretien, anti-oubli) ;
5. oubli adaptatif réversible (compression vers le gist) ;
6. fusion de synonymes (réorganisation du graphe).

Concurrence : un verrou sérialise les passes (en Python on sérialise ; en Rust
plus tard, vrai accès concurrent worker/online).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from ..clock import Clock, system_clock
from ..plasticity import decay
from . import abstract, forget, prioritize


@dataclass
class ConsolidationReport:
    episodes_considered: int = 0
    clusters: int = 0
    summaries_created: int = 0
    episodes_consolidated: int = 0
    memories_refreshed: int = 0
    episodes_archived: int = 0
    episodes_protected: int = 0
    edges_decayed: int = 0
    synonyms_merged: int = 0


class ConsolidationWorker:
    def __init__(
        self, episodic_store, semantic_store, llm, embedder, config,
        clock: Clock = system_clock,
    ) -> None:
        self.episodic = episodic_store
        self.semantic = semantic_store
        self.llm = llm
        self.embedder = embedder
        self.config = config
        self._clock = clock
        self._lock = threading.Lock()

    def pending(self) -> int:
        """Nb d'épisodes actifs non encore consolidés (déclencheur possible)."""
        return sum(1 for e in self.episodic.active() if not e.consolidated)

    def run_once(self) -> ConsolidationReport:
        with self._lock:
            now = self._clock()
            report = ConsolidationReport()

            # 1. décroissance des arêtes non renforcées
            report.edges_decayed = self.semantic.decay_edges(
                self.config.edge_decay_lambda
            )

            # 2. priorisation (on re-traite en priorité le non-consolidé)
            candidates = [e for e in self.episodic.active() if not e.consolidated]
            selected = prioritize.select(
                candidates, now, self.config,
                limit=self.config.consolidate_max_episodes,
            )
            report.episodes_considered = len(selected)

            # 3. abstraction épisode -> sémantique
            clusters = abstract.cluster_episodes(selected, self.config)
            report.clusters = len(clusters)
            abstraction = abstract.abstract_clusters(
                clusters, self.semantic, self.llm, self.embedder, self.config, now
            )
            report.summaries_created = len(abstraction.summaries)
            report.episodes_consolidated = len(abstraction.consolidated_ids)

            # 4. rafraîchissement des mémoires à forte valeur (anti-oubli)
            report.memories_refreshed = self._refresh(now)

            # 5. oubli adaptatif réversible
            fr = forget.forget(self.episodic, self.config, now)
            report.episodes_archived = len(fr.archived_ids)
            report.episodes_protected = fr.protected

            # 6. fusion de synonymes
            report.synonyms_merged = abstract.merge_synonyms(
                self.semantic, self.config.synonym_merge_threshold
            )

            return report

    def _refresh(self, now: float) -> int:
        n = 0
        for ep in self.episodic.active():
            eff = decay.effective(ep, now, self.config.decay_lambda)
            high_value = (
                eff >= self.config.refresh_value_threshold
                or ep.access_count >= 3
            )
            if high_value:
                ep.strength = min(
                    self.config.strength_max, eff + self.config.refresh_amount
                )
                ep.last_access = now
                n += 1
        return n
