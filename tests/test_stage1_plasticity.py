"""Stage 1 : renforcement hebbien + décroissance (doc 02 §7.1/§7.2)."""

from __future__ import annotations

from brainmem.encoding.embeddings import HashingEmbedder, encode_one
from brainmem.models import Episode, EdgeType
from brainmem.plasticity import decay, hebbian
from brainmem.stores.semantic import SemanticStore


def _ep(emb, text, **kw):
    v = encode_one(emb, text)
    return Episode(content=text, embedding=v, sparse_key=v, last_access=1_000.0, **kw)


def test_on_retrieval_bumps_strength_and_access(config, clock):
    emb = HashingEmbedder(64)
    sem = SemanticStore(clock)
    e1 = _ep(emb, "a", strength=0.4)
    e2 = _ep(emb, "b", strength=0.4)
    hebbian.on_retrieval([e1, e2], sem, config, now=1_000.0)
    assert e1.strength > 0.4 and e1.access_count == 1
    assert e1.last_access == 1_000.0


def test_co_retrieval_edge_strengthens_with_repetition(config, clock):
    emb = HashingEmbedder(64)
    sem = SemanticStore(clock)
    e1 = _ep(emb, "warsaw"); e2 = _ep(emb, "poland")
    weights = []
    for _ in range(4):
        hebbian.on_retrieval([e1, e2], sem, config, now=1_000.0)
        x, y = sorted((e1.id, e2.id))
        weights.append(sem.get_edge("ps:" + x, "ps:" + y).weight)
    # croissance STRICTEMENT monotone (un poids constant ne doit pas passer)
    assert all(weights[i] < weights[i + 1] for i in range(len(weights) - 1))
    assert weights[0] > 0.0
    assert weights[-1] < 1.0                         # saturation douce


def test_co_retrieval_edge_lifts_partner_in_ranking(config, clock):
    """§7.1 : après co-récupération, le partenaire « remonte au classement ».

    On compare le score PPR du partenaire AVEC vs SANS l'arête co_retrieval,
    graine identique : l'arête renforcée doit lui amener davantage de masse.
    """
    from brainmem.retrieval.ppr import passage_scores, personalized_pagerank

    emb = HashingEmbedder(64)
    e1 = _ep(emb, "alpha"); e2 = _ep(emb, "beta")

    # sans renforcement : graphe avec seulement les passages (pas d'arête)
    bare = SemanticStore(clock)
    bare.ensure_passage(e1.id); bare.ensure_passage(e2.id)
    seeds = {"ps:" + e1.id: 1.0}
    s_before = dict(passage_scores(
        bare.graph, personalized_pagerank(bare.graph, seeds, config.ppr_alpha)
    )).get(e2.id, 0.0)

    # avec co-récupération répétée : l'arête e1<->e2 existe et est forte
    sem = SemanticStore(clock)
    for _ in range(4):
        hebbian.on_retrieval([e1, e2], sem, config, now=1_000.0)
    s_after = dict(passage_scores(
        sem.graph, personalized_pagerank(sem.graph, seeds, config.ppr_alpha)
    )).get(e2.id, 0.0)

    assert s_after > s_before                        # le partenaire remonte


def test_read_mutate_false_is_noninvasive(orc):
    """`mutate=False` (lecture d'évaluation) ne doit RIEN changer dans le store."""
    orc.write("Marie Curie discovered radium.", use_gating=False)
    orc.write("Warsaw is the capital of Poland.", use_gating=False)
    before = {e.id: (e.strength, e.access_count) for e in orc.episodic.active()}
    edges_before = orc.semantic.graph.number_of_edges()

    orc.read("radium discovered", top_k=2, mutate=False)
    after = {e.id: (e.strength, e.access_count) for e in orc.episodic.active()}
    assert after == before                              # forces/accès inchangés
    assert orc.semantic.graph.number_of_edges() == edges_before  # pas d'arête co_retrieval

    orc.read("radium discovered", top_k=2, mutate=True)  # contrôle : mutate change l'état
    after2 = {e.id: (e.strength, e.access_count) for e in orc.episodic.active()}
    assert after2 != before


def test_decay_reduces_effective_strength():
    s0 = 1.0
    s_later = decay.effective_strength(s0, last_access=0.0, now=10_000.0, lambda_=1e-3)
    assert s_later < s0
    # sans temps écoulé, pas de décroissance
    assert decay.effective_strength(s0, 5.0, 5.0, 1e-3) == s0


def test_retrieval_materializes_decay_then_bumps(config, clock):
    emb = HashingEmbedder(64)
    sem = SemanticStore(clock)
    e = _ep(emb, "a", strength=1.0)
    e.last_access = 0.0
    # beaucoup de temps écoulé : la décroissance est matérialisée puis on ajoute ALPHA
    hebbian.on_retrieval([e], sem, config, now=1.0 / config.decay_lambda)
    assert e.strength < 1.0                          # la décroissance a mordu
