"""Orchestrateur : API ``write`` / ``read`` et glue LLM (doc 02 §3, §6).

Flux d'écriture : item -> gating par surprise -> (si retenu) trace épisodique +
clé éparse -> extraction de triplets -> graphe -> intégration reconsolidation-aware
de la couche sémantique (créer ou éditer, jamais empiler un doublon).

Flux de lecture : requête -> récupération multi-source (vecteur sur épisodes ET
résumés + query-to-triple -> recognition memory -> PPR) -> fusion -> renforcement
hebbien -> reconsolidation au rappel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .clock import Clock, system_clock
from .config import Config
from .consolidation.worker import ConsolidationReport, ConsolidationWorker
from .encoding import surprise
from .encoding.embeddings import get_embedder
from .encoding.sparse_key import sparse_key
from .llm import get_llm
from .models import Episode, NodeType
from .plasticity import decay, hebbian
from .reconsolidation import edit as recon
from .retrieval.fuse import fuse
from .retrieval.ppr import passage_scores, personalized_pagerank, query_to_triple
from .retrieval.vector import vector_search
from .stores.episodic import EpisodicStore
from .stores.semantic import SemanticStore
from .stores.versions import VersionStore


@dataclass
class WriteResult:
    written: bool
    episode_id: Optional[str]
    surprise: float
    merged_into: Optional[str] = None
    recon: list = field(default_factory=list)


@dataclass
class RetrievedItem:
    kind: str            # "episode" | "summary"
    id: str
    content: str
    score: float
    source: str          # provenance dominante (info)


@dataclass
class ReadResult:
    query: str
    items: list          # list[RetrievedItem]
    seeds: dict = field(default_factory=dict)
    recon: Optional[recon.ReconAction] = None

    @property
    def passages(self) -> list[str]:
        return [it.content for it in self.items]


class Orchestrator:
    def __init__(
        self,
        config: Optional[Config] = None,
        embedder=None,
        llm=None,
        clock: Clock = system_clock,
    ) -> None:
        self.config = (config or Config()).validate()
        self.clock = clock
        self.embedder = embedder or get_embedder(self.config)
        self.llm = llm or get_llm(self.config)
        self.episodic = EpisodicStore(clock)
        self.semantic = SemanticStore(clock)
        self.versions = VersionStore()
        self.worker = ConsolidationWorker(
            self.episodic, self.semantic, self.llm, self.embedder, self.config, clock
        )

    # === ÉCRITURE ============================================================
    def write(
        self, content: str, source_refs: Optional[list[str]] = None,
        use_gating: bool = True, reconsolidate: bool = True,
        embed_text: Optional[str] = None,
    ) -> WriteResult:
        """``reconsolidate=False`` : ingestion en masse d'un corpus statique. On
        construit l'épisode + le graphe (triplets) mais on SAUTE l'intégration de
        la couche sémantique (claims), qui déclenche un ``compare`` LLM par triplet
        — coûteux et inutile pour de la récupération sur corpus figé (la
        reconsolidation est une dynamique d'écriture en ligne, pas d'indexation).

        ``embed_text`` : texte SÉMANTIQUE utilisé pour l'embedding (gating de
        surprise + récupération). Par défaut = ``content``. À fournir quand
        ``content`` porte des métadonnées répétitives (horodatage, locuteur…) qui
        gonfleraient la similarité inter-items et feraient sur-déclencher le gating :
        on embedde alors le contenu épuré, tout en stockant/extrayant le contenu
        décoré. (Mesuré sur LoCoMo : préfixe « [date] locuteur: » -> 76% de tours
        rejetés à tort vs 2% sur le texte brut.)"""
        now = self.clock()
        emb = self.embedder.encode([embed_text if embed_text is not None else content])[0]

        # --- Stage 1 : gating par la surprise --------------------------------
        decision = (
            surprise.gate(self.config, emb, content, self.episodic, self.llm)
            if use_gating else None
        )
        forced_recon = None
        if decision is not None and not decision.write:
            # quasi-doublon : on renforce la mémoire proche au lieu d'empiler
            nearest = (
                self.episodic.get(decision.nearest_id)
                if decision.nearest_id else None
            )
            if nearest is not None:
                eff = decay.effective_strength(
                    nearest.strength, nearest.last_access, now, self.config.decay_lambda
                )
                nearest.strength = min(
                    self.config.strength_max, eff + self.config.hebbian_alpha
                )
                nearest.access_count += 1
                nearest.last_access = now
            if not reconsolidate:
                return WriteResult(False, None, decision.surprise, decision.nearest_id)
            # même lexicalement proche, le contenu peut CONTREDIRE/ÉTENDRE une
            # croyance : on passe par la reconsolidation (sans créer de claim).
            action = recon.integrate(
                content, emb, self.semantic, self.versions, self.llm,
                self.embedder, self.config, now,
                allow_create=False, derived_from=decision.nearest_id,
            )
            if action.kind != "edited":
                # vrai doublon : rien de saillant, on s'arrête là.
                return WriteResult(False, None, decision.surprise,
                                   decision.nearest_id, recon=[action])
            # Une contradiction/extension d'une croyance est une SURPRISE au sens
            # « erreur de prédiction » (doc 01 §9), pas un simple doublon lexical :
            # trop saillante pour être jetée -> on stocke l'épisode quand même.
            forced_recon = action

        salience = decision.surprise if decision is not None else 1.0
        strength = decision.initial_strength if decision is not None else 1.0
        if forced_recon is not None:
            salience = max(salience, 0.8)
            strength = max(strength, salience)

        # --- trace épisodique (store rapide) ---------------------------------
        # NB : la clé éparse est stockée comme INDEX de l'engramme (doc 01 §1).
        # Son usage actif (séparation à l'écriture, complétion adressable par
        # contenu type Hopfield/VSA) relève du Stage 3 — elle est calculée ici
        # pour que l'identité de la trace soit complète dès l'encodage.
        ep = Episode(
            content=content, embedding=emb,
            sparse_key=sparse_key(
                emb, self.config.sparse_dim, self.config.sparse_active,
                self.config.sparse_seed,
            ),
            salience=salience, strength=strength,
            source_refs=list(source_refs or []), created_at=now, last_access=now,
        )
        self.episodic.add(ep)
        passage = self.semantic.ensure_passage(ep.id)

        # --- Stage 0 : triplets -> graphe de connaissances -------------------
        # On filtre les triplets malformés (élément non-str ou vide) : un vrai LLM
        # peut renvoyer un objet imbriqué -> protège l'embedder et le graphe.
        triples = [
            t for t in self.llm.extract_triples(content)
            if len(t) == 3 and all(isinstance(x, str) and x.strip() for x in t)
        ]
        claim_texts: list[str] = []
        if triples:
            # embeddings de toutes les phrases (sujets/objets) en UN appel batché
            phrase_texts = [p for s, r, o in triples for p in (s, o)]
            phrase_embs = self.embedder.encode(phrase_texts)
            for i, (s, r, o) in enumerate(triples):
                sp = self.semantic.ensure_phrase(s, phrase_embs[2 * i])
                op = self.semantic.ensure_phrase(o, phrase_embs[2 * i + 1])
                self.semantic.add_relation(sp, op)
                self.semantic.add_contains(passage, sp)
                self.semantic.add_contains(passage, op)
                claim_texts.append(f"{s} {r} {o}")
        if not claim_texts:
            claim_texts = [content]

        # ingestion en masse : graphe construit, on saute la couche claims (LLM)
        if not reconsolidate:
            return WriteResult(True, ep.id, salience, recon=[])

        # --- Stage 1 : intégration reconsolidation-aware de la couche sémantique
        if forced_recon is not None:
            # la croyance a déjà été éditée dans la branche de gating ; on lie juste
            # la provenance épisodique et on évite de ré-empiler un claim doublon.
            node = self.semantic.get_semantic_node(forced_recon.node_id) if forced_recon.node_id else None
            if node is not None and ep.id not in node.derived_from:
                node.derived_from.append(ep.id)
                self.semantic.update_semantic_node(node)
            return WriteResult(True, ep.id, salience, recon=[forced_recon])

        actions = []
        for ct in claim_texts:
            c_emb = self.embedder.encode([ct])[0]
            actions.append(
                recon.integrate(
                    ct, c_emb, self.semantic, self.versions, self.llm,
                    self.embedder, self.config, now,
                    allow_create=True, derived_from=ep.id,
                    initial_confidence=min(1.0, salience),
                )
            )
        return WriteResult(True, ep.id, salience, recon=actions)

    # === LECTURE =============================================================
    def read(
        self, query: str, top_k: Optional[int] = None, mutate: bool = True
    ) -> ReadResult:
        """``mutate=False`` : lecture NON INVASIVE (pas de renforcement hebbien ni
        de reconsolidation au rappel). À utiliser pour l'ÉVALUATION : on mesure
        l'état produit par le flux d'écriture + consolidation sans que les requêtes
        de mesure ne perturbent le système évalué."""
        now = self.clock()
        k = top_k or self.config.top_k
        pool = max(k * 4, k)
        q_emb = self.embedder.encode([query])[0]

        # --- source vectorielle : épisodes actifs ET résumés (gist) ----------
        ep_ids, ep_mat = self.episodic.embedding_matrix()
        ep_hits = [("episode:" + i, s)
                   for i, s in vector_search(q_emb, ep_ids, ep_mat, pool)]
        sum_hits = []
        if self.config.retrieve_summaries:
            sum_ids, sum_mat = self.semantic.semantic_matrix(NodeType.SUMMARY)
            sum_hits = [("summary:" + i, s)
                        for i, s in vector_search(q_emb, sum_ids, sum_mat, pool)]

        # --- source graphe : query-to-triple -> recognition -> PPR -----------
        phrase_ids, phrase_mat, phrase_txt = self.semantic.phrase_matrix()
        seeds_raw = query_to_triple(q_emb, phrase_ids, phrase_mat, self.config.seed_top)
        seeds = self._recognition_filter(query, seeds_raw, phrase_txt, phrase_ids)
        node_scores = personalized_pagerank(
            self.semantic.graph, seeds, self.config.ppr_alpha,
            gate=self.config.ppr_coretrieval_gate,
            scale=self.config.ppr_coretrieval_scale,
            coret_budget=self.config.coret_budget,
        )
        ppr_hits = [("episode:" + ep_id, s)
                    for ep_id, s in passage_scores(self.semantic.graph, node_scores)[:pool]]

        # --- source force : re-classe les candidats par force EFFECTIVE -------
        # (renforcement hebbien - décroissance). « Ce qui sert reste fort » influe
        # donc sur le classement, parmi les candidats déjà jugés pertinents.
        cand_ep_ids = {nsid.split(":", 1)[1] for nsid, _ in ep_hits + ppr_hits}
        strength_hits = []
        if not self.config.drop_strength_source:       # 2e canal du biais de popularité
            for rid in cand_ep_ids:
                ep = self.episodic.get(rid)
                if ep is not None and not ep.archived:
                    strength_hits.append(
                        ("episode:" + rid,
                         decay.effective(ep, now, self.config.decay_lambda))
                    )

        # --- fusion ----------------------------------------------------------
        # Le gist (résumés) a sa PROPRE source de fusion (sinon il serait noyé dans
        # "vector" avec les épisodes, démotés car cumulant vector+ppr+strength). NB :
        # sous barème honnête le gist N'AIDE PAS l'evidence-recall (cf. CLAUDE.md, défaut
        # poids 1) ; on le garde retrouvable sans le laisser dominer.
        fused = fuse(
            {"vector": ep_hits, "summary": sum_hits,
             "ppr": ppr_hits, "strength": strength_hits},
            self.config.fuse_weights, top_k=k,
        )

        items: list[RetrievedItem] = []
        retrieved_eps: list[Episode] = []
        for nsid, score in fused:
            kind, _, rid = nsid.partition(":")
            if kind == "episode":
                ep = self.episodic.get(rid)
                if ep is None or ep.archived:
                    continue
                items.append(RetrievedItem("episode", rid, ep.content, score, "fused"))
                retrieved_eps.append(ep)
            else:
                node = self.semantic.get_semantic_node(rid)
                if node is None:
                    continue
                items.append(RetrievedItem("summary", rid, node.content, score, "gist"))

        recon_action = None
        if mutate:
            # --- Stage 1 : renforcement hebbien des traces co-récupérées -----
            hebbian.on_retrieval(retrieved_eps, self.semantic, self.config, now)
            # --- Stage 1 : reconsolidation au rappel (contexte = requête) ----
            # allow_edit=False : une requête peut RENFORCER une croyance au rappel,
            # jamais la réécrire (une question n'est pas une assertion).
            recon_action = recon.integrate(
                query, q_emb, self.semantic, self.versions, self.llm,
                self.embedder, self.config, now, allow_create=False, allow_edit=False,
            )
        return ReadResult(query, items, seeds, recon_action)

    # === CONSOLIDATION =======================================================
    def consolidate(self) -> ConsolidationReport:
        """Lance une passe du worker « sommeil »."""
        return self.worker.run_once()

    # --- recognition memory --------------------------------------------------
    def _recognition_filter(
        self, query: str, seeds_raw: dict, phrase_txt, phrase_ids
    ) -> dict:
        if not seeds_raw:
            return {}
        text_by_id = dict(zip(phrase_ids, phrase_txt))
        top = sorted(seeds_raw.items(), key=lambda kv: -kv[1])[: self.config.recognition_top]
        cand_ids = [nid for nid, _ in top]
        cand_txt = [text_by_id.get(nid, "") for nid in cand_ids]
        keep = self.llm.recognize(query, cand_txt)
        seeds = {nid: seeds_raw[nid] for nid, k in zip(cand_ids, keep) if k}
        total = sum(seeds.values())
        if total > 0:
            seeds = {nid: w / total for nid, w in seeds.items()}
        return seeds
