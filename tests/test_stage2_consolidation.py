"""Stage 2 : worker de consolidation — abstraction, oubli réversible, rafraîchissement."""

from __future__ import annotations

import numpy as np

from brainmem.clock import FakeClock
from brainmem.config import Config
from brainmem.consolidation import abstract, forget
from brainmem.consolidation.worker import ConsolidationWorker
from brainmem.encoding.embeddings import HashingEmbedder, encode_one
from brainmem.llm import HeuristicLLM
from brainmem.models import Episode, NodeType
from brainmem.stores.episodic import EpisodicStore
from brainmem.stores.semantic import SemanticStore

CLUSTER = [
    "Alice is the leader of the Apollo project.",
    "Alice leads the Apollo project team.",
    "The Apollo project is led by Alice.",
]


def _ep(emb, text, **kw):
    v = encode_one(emb, text)
    return Episode(content=text, embedding=v, sparse_key=v,
                   created_at=1_000.0, last_access=1_000.0, **kw)


def test_abstract_creates_gist_and_keeps_episodes():
    emb = HashingEmbedder(256)
    sem = SemanticStore(FakeClock(1_000.0))
    cfg = Config(cluster_sim_threshold=0.4)
    eps = [_ep(emb, t) for t in CLUSTER]

    clusters = abstract.cluster_episodes(eps, cfg)
    assert any(len(c) >= 2 for c in clusters)       # les quasi-doublons se regroupent

    result = abstract.abstract_clusters(clusters, sem, HeuristicLLM(), emb, cfg, now=1_000.0)
    assert len(result.summaries) >= 1
    summ = result.summaries[0]
    assert summ.type == NodeType.SUMMARY
    assert len(summ.derived_from) >= 2              # lié aux épisodes sources
    # le gist doit être CORRECT : porter les tokens saillants de la grappe (§8.2)
    low = summ.content.lower()
    assert "alice" in low and "apollo" in low
    # on GARDE les deux niveaux : épisodes marqués consolidés, PAS supprimés
    for e in eps:
        if e.id in result.consolidated_ids:
            assert e.consolidated and summ.id in e.gist_refs


def test_forget_archives_only_redundant_protects_unique():
    emb = HashingEmbedder(64)
    store = EpisodicStore(FakeClock(2_000.0))
    cfg = Config(forget_strength_threshold=0.25)

    # paire de quasi-doublons faibles + couverts -> UNE seule copie archivée
    dup_a = _ep(emb, "we met at the cafe on tuesday", strength=0.1,
                consolidated=True, gist_refs=["g1"])
    dup_b = _ep(emb, "we met at the cafe on tuesday", strength=0.1,
                consolidated=True, gist_refs=["g1"])
    # épisode UNIQUE faible + couvert -> PROTÉGÉ (aucun doublon, info unique)
    uniq = _ep(emb, "the rocket launch is scheduled for friday", strength=0.1,
               consolidated=True, gist_refs=["g2"])
    rare = _ep(emb, "grandma uses cardamom in the recipe", strength=0.1)  # non couvert
    for e in (dup_a, dup_b, uniq, rare):
        store.add(e)

    result = forget.forget(store, cfg, now=2_000.0)
    assert len(result.archived_ids) == 1                 # un seul de la paire
    archived = result.archived_ids[0]
    assert archived in (dup_a.id, dup_b.id)

    active = {e.id for e in store.active()}
    assert len({dup_a.id, dup_b.id} & active) == 1       # une copie survit
    assert uniq.id in active and rare.id in active        # uniques JAMAIS perdus
    # oubli réversible
    assert store.get(archived) is not None and store.unarchive(archived) is True


def test_refresh_triggers_on_frequency_and_value_branches():
    emb = HashingEmbedder(64)
    store = EpisodicStore(FakeClock(1_000.0))
    worker = ConsolidationWorker(store, SemanticStore(FakeClock(1_000.0)),
                                 HeuristicLLM(), emb, Config(), FakeClock(1_000.0))
    freq = _ep(emb, "frequently used fact", strength=0.5, access_count=5)   # branche fréquence
    val = _ep(emb, "highly salient fact", strength=0.9, access_count=0)     # branche valeur (eff>=0.7)
    store.add(freq); store.add(val)
    n = worker._refresh(now=1_000.0)
    assert n == 2
    assert freq.strength > 0.5 and val.strength > 0.9


def test_refresh_rescues_decaying_high_value_from_forgetting():
    """§8.4 : le rafraîchissement maintient une mémoire à forte valeur AU-DESSUS
    du seuil d'oubli. Même scénario, avec vs sans refresh."""
    import math
    emb = HashingEmbedder(64)
    cfg = Config()                                   # decay_lambda=1e-6, seuil oubli=0.25
    # dt tel que la force effective tombe à ~0.2 (< seuil) sans intervention
    dt = math.log(5.0) / cfg.decay_lambda
    now = 1_000.0 + dt

    def make_store():
        s = EpisodicStore(FakeClock(now))
        ep = _ep(emb, "important recurring fact", strength=1.0, access_count=5,
                 consolidated=True, gist_refs=["g1"])  # forte valeur ET couvert
        ep.last_access = 1_000.0
        # un quasi-doublon faible : rend `ep` archivable (l'info survivrait)
        dup = _ep(emb, "important recurring fact", strength=0.1,
                  consolidated=True, gist_refs=["g1"])
        dup.last_access = 1_000.0
        s.add(ep); s.add(dup)
        return s, ep

    # sans refresh -> ep est faible ET redondant -> archivé
    s1, ep1 = make_store()
    assert ep1.id in forget.forget(s1, cfg, now).archived_ids

    # avec refresh d'abord -> ep redevient fort -> n'est plus faible -> SAUVÉ
    s2, ep2 = make_store()
    worker = ConsolidationWorker(s2, SemanticStore(FakeClock(now)),
                                 HeuristicLLM(), emb, cfg, FakeClock(now))
    worker._refresh(now)
    assert ep2.id not in forget.forget(s2, cfg, now).archived_ids
    assert ep2.id in {e.id for e in s2.active()}


def test_worker_run_once_consolidates():
    emb = HashingEmbedder(256)
    clock = FakeClock(1_000.0)
    store = EpisodicStore(clock)
    sem = SemanticStore(clock)
    cfg = Config(cluster_sim_threshold=0.4)
    for t in CLUSTER:
        p = store.add(_ep(emb, t))
        sem.ensure_passage(p.id)
    # paire de quasi-doublons faibles + couverts -> une copie archivée (oubli)
    weak = _ep(emb, "obsolete redundant note", strength=0.1,
               consolidated=True, gist_refs=["g0"])
    weak_dup = _ep(emb, "obsolete redundant note", strength=0.1,
                   consolidated=True, gist_refs=["g0"])
    # un épisode à forte valeur -> doit être rafraîchi
    hot = _ep(emb, "load-bearing recurring fact", strength=0.6, access_count=5)
    store.add(weak); store.add(weak_dup); store.add(hot)
    worker = ConsolidationWorker(store, sem, HeuristicLLM(), emb, cfg, clock)

    report = worker.run_once()
    assert report.summaries_created >= 1            # abstraction
    assert report.episodes_consolidated >= 2
    assert len(sem.semantic_nodes(NodeType.SUMMARY)) >= 1
    assert report.episodes_archived >= 1            # oubli réversible (un doublon)
    archived_dup = weak.archived or weak_dup.archived
    assert archived_dup                              # une copie archivée
    assert not (weak.archived and weak_dup.archived)  # l'autre survit (info gardée)
    assert report.memories_refreshed >= 1           # rafraîchissement
