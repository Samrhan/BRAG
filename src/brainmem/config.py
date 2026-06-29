"""Configuration centrale.

Tous les seuils, taux et poids des dynamiques bio-inspirées sont ici, pour qu'on
puisse les *mesurer* et les *tuner* (doc 02 §principes : « tout est mesurable »).
Les valeurs par défaut sont raisonnables pour le POC, pas optimisées.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    # --- Fournisseurs (hors-ligne par défaut, déterministes) -----------------
    embedder: str = "hashing"              # "hashing" | "sentence-transformers" | "ollama"
    embedding_model: str = "BAAI/bge-m3"   # si embedder == "sentence-transformers"
    embedding_dim: int = 256               # dimension dense du HashingEmbedder
    llm: str = "heuristic"                 # "heuristic" | "anthropic" | "ollama" | "routed"
    anthropic_model: str = "claude-haiku-4-5-20251001"

    # LLM/embeddings LOCAUX via Ollama (M-series, hors-ligne, gratuit).
    # Pré-requis : installer Ollama puis `ollama pull <model>` (cf. README).
    ollama_host: str = "http://localhost:11434"
    # qwen2.5:7b > llama3.1:8b pour l'extraction (mesuré, eval/diagnose_local_llm) :
    # même classe de vitesse (2.1 vs 2.4 s/appel), 0 % de triplets malformés (vs 1 %),
    # et surtout il RÉSOUT le locuteur en sujet — (Caroline, went to, …) au lieu de
    # (I, went to, …) — au lieu de coller des pronoms qui fragmentent le graphe.
    ollama_model: str = "qwen2.5:7b"         # ~7B : confortable en 24 Go
    ollama_embed_model: str = "nomic-embed-text"

    # Cache disque des appels LLM (chemin .jsonl). Vide = pas de cache. Memoïse
    # extraction/recognition/etc. -> graphe extrait DÉTERMINISTE d'un run à l'autre
    # (évaluation reproductible) et re-runs quasi instantanés.
    llm_cache: str = ""

    # Tâches LLM routées vers l'HEURISTIQUE (gratuit, instantané) plutôt que vers
    # le vrai modèle. `recognize` (filtre de pertinence avant le PPR, ~1460
    # appels/conv) est simple ET fréquent -> goulot de latence. Mesuré sur LoCoMo
    # conv-0 (6 sessions) : router recognize/compare/score_importance rend le run
    # 3× PLUS RAPIDE (299 s vs 902 s) ET MEILLEUR en recall (bio 0.77 vs 0.73) ET
    # le fait dégrader MOINS (pente cohorte fixe -0.037 vs -0.096) — le filtre LLM
    # mis-filtrait à mesure que le graphe grossissait. On garde extract/summarize/
    # merge sur le vrai modèle (qualité du graphe + du gist). Surcouchable.
    route_to_heuristic: tuple = ("recognize", "compare", "score_importance")

    # Pré-chauffe PARALLÈLE du cache d'extraction avant l'ingestion séquentielle
    # (`warm_extract_cache`). 1 = désactivé. >1 = N threads qui extraient tous les
    # tours d'avance pour remplir le cache ; l'ingestion ordre-dépendante reste
    # séquentielle et inchangée. Gain réel SEULEMENT si `ollama serve` tourne avec
    # `OLLAMA_NUM_PARALLEL>=N` (sinon les requêtes se sérialisent côté serveur).
    warm_extract_workers: int = 1

    # --- Clé éparse (séparation de motif, doc 01 §1/§6) ----------------------
    sparse_dim: int = 2048
    sparse_active: int = 64                # nb de dimensions actives (winner-take-all)
    sparse_seed: int = 1234               # projection aléatoire figée -> déterminisme

    # --- Plasticité (Stage 1) ------------------------------------------------
    hebbian_alpha: float = 0.1             # bump de force par récupération
    hebbian_lr: float = 0.2               # taux d'apprentissage des arêtes co_retrieval
    strength_max: float = 1.0
    # Décroissance par seconde. Demi-vie ~80 jours (1e-7) : adaptée à une mémoire
    # à long terme (une conversation s'étale sur des semaines). 1e-6 (~8 jours)
    # était trop agressif -> tout devenait « faible » et candidat à l'oubli.
    decay_lambda: float = 1e-7
    edge_decay_lambda: float = 5e-8        # décroissance des poids d'arête par seconde

    # --- Gating par la surprise (Stage 1) ------------------------------------
    surprise_threshold: float = 0.15       # en dessous -> fusion/rejet
    surprise_use_llm: bool = False         # v2 : combiner avec un score d'importance LLM
    min_initial_strength: float = 0.2      # plancher de force initiale même si peu surprenant

    # --- Reconsolidation (Stage 1) -------------------------------------------
    reconsolidation_tau: float = 0.6       # seuil de confiance pour éditer en place
    reconsolidation_add_only: bool = False # repli : n'ajoute que des noeuds, n'édite jamais
    reconsolidation_sim_floor: float = 0.35  # similarité min pour ouvrir la fenêtre labile
    claim_dedup_sim: float = 0.9           # au-dessus -> vrai doublon (fusion) ; en dessous,
                                           # fait distinct mais cohérent -> nouveau claim

    # --- Récupération (Stage 0) ----------------------------------------------
    top_k: int = 5
    retrieve_summaries: bool = True        # inclure les résumés (gist) dans la récupération
    recognition_top: int = 5               # recognition memory : filtrer les top-N triplets
    ppr_alpha: float = 0.85                # damping du PageRank personnalisé
    seed_top: int = 10                     # nb de graines query-to-triple avant filtrage
    # Conditionner les arêtes CO_RETRIEVAL (tissées par l'usage) à la requête dans le
    # PPR (gate IDF). Contre le biais de popularité : sans usage (pas de clique) c'est
    # bit-à-bit identique au PPR actuel ; avec usage, une clique exercée ne capte plus
    # la masse PPR des requêtes non liées. Cause racine = canal co_retrieval->PPR
    # (enquête grounded). DÉFAUT ON : déterministiquement INERTE sans usage (test
    # verrouillé bit-à-bit -> ne touche pas le +0.08), corrige un défaut réel sous usage
    # (B' : usage passe de nuisible à AIDANT). Surcouchable via BRAINMEM_PPR_COGATE.
    ppr_coretrieval_gate: bool = True
    # SYNAPTIC SCALING (A1) sur le canal co_retrieval->PPR — installe l'homéostasie
    # MANQUANTE qui est la cause racine du critère central réfuté à n=10 (l'usage
    # NUISAIT car la plasticité co_retrieval est additive/absolue, sans normalisation).
    # `_undirected_scaled` borne la masse co_retrieval totale incidente à chaque noeud
    # à `coret_budget`. PRIME sur le gate (même canal, un seul appliqué à la fois).
    # DÉTERMINISTIQUEMENT INERTE sans usage (aucune arête co_retrieval -> projection
    # bit-à-bit identique à `_undirected_weighted` -> ne touche pas le +0.047 confirmé ;
    # test verrouillé). Off par défaut -> falsification A/B via BRAINMEM_PPR_COSCALE.
    ppr_coretrieval_scale: bool = False
    coret_budget: float = 1.0              # budget de masse co_retrieval par noeud
    # Retirer la source "strength" de la fusion. 2e canal (marginal) du biais de
    # popularité : la force globale entre dans la fusion (poids 0.2) ; RRF la réduit à
    # un tie-break d'un cran, mais sur LoCoMo (75% gold singleton, marges nulles) ça
    # peut évincer la preuve non-exercée. À empiler APRÈS le gate co_retrieval pour
    # mesurer le biais résiduel. Off par défaut -> A/B via BRAINMEM_DROP_STRENGTH.
    drop_strength_source: bool = False
    # Poids de fusion. La récupération DENSE est le signal PRIMAIRE (fiable,
    # déterministe) ; le graphe/PPR n'est qu'une AUGMENTATION LÉGÈRE. Mesuré (éval
    # reproductible, cache LLM) sur toy/HotpotQA/MuSiQue : à poids égal un PPR bruité
    # fait chuter sous le vecteur (MuSiQue 0.45 vs 0.60) ; à 0.5 encore en dessous
    # (0.55) ; à 0.25 le graphe ÉGALE le vecteur sur l'easy (toy/HotpotQA) et le
    # DÉPASSE sur le dur (MuSiQue 0.65 vs 0.60). 0.25 est ≥ vecteur partout : on le
    # prend par défaut. "strength" re-classe par force effective (doc 02 §7.2).
    # "summary" (gist) à poids 1 (RE-TUNÉ sous barème honnête). L'ancien poids 2 était
    # calé sur un barème CASSÉ (crédit gist asymétrique, cf. CLAUDE.md) ; re-mesuré sous
    # le barème symétrique `best` (eval/diagnose_locomo.py, conv-0) : le gist N'AIDE PAS
    # l'evidence-recall (w≤1 -> 0.308, identique à gist=0) et est CATASTROPHIQUE à w=2
    # (0.096 : il inonde le top-5 et chasse les épisodes/graphe porteurs de preuve). Le
    # vrai gain du bio vient du GRAPHE/PPR (épisodes 0.232 -> +ppr 0.308, concentré sur
    # multi-saut+temporel), PAS du gist. On garde le gist retrouvable à poids 1 (les deux
    # niveaux de mémoire restent, cf. règle CLAUDE.md ; sa valeur éventuelle est pour la
    # synthèse de réponse, non mesurée ici), sans le laisser dominer. ppr 0.25 = le gain réel.
    fuse_weights: dict = field(
        default_factory=lambda: {"vector": 1.0, "summary": 1.0, "ppr": 0.25, "strength": 0.2}
    )

    # --- Consolidation (Stage 2) ---------------------------------------------
    # priority = w_salience*salience + w_utility*utility + w_freq*freq + w_surprise*surprise
    prioritize_weights: dict = field(
        default_factory=lambda: {
            "salience": 0.3,
            "utility": 0.3,
            "frequency": 0.2,
            "surprise": 0.2,
        }
    )
    consolidate_max_episodes: int = 50     # nb d'épisodes re-traités par passe
    cluster_sim_threshold: float = 0.55    # seuil de regroupement par embedding
    cluster_min_size: int = 2              # taille mini d'une grappe pour abstraire
    synonym_merge_threshold: float = 0.97  # cosinus mini pour fusionner deux phrases
    forget_strength_threshold: float = 0.25  # en dessous -> candidat à l'oubli
    forget_min_age: float = 0.0            # âge mini (s) avant de pouvoir oublier
    forget_redundancy_sim: float = 0.92    # on n'archive un épisode QUE si un quasi-
                                           # doublon (cosinus >=) survit -> jamais de
                                           # perte d'info unique (réversibilité)
    refresh_value_threshold: float = 0.7   # au-dessus -> mémoire « à forte valeur »
    refresh_amount: float = 0.1            # re-renforcement des mémoires durables
    # --- B2 : usage-comme-signal-de-consolidation (pas de rang) --------------
    # Le critère central « s'améliore avec l'usage » a été réfuté à n=10 parce que
    # l'usage alimentait le RANG en direct (clique co_retrieval->PPR + force->fusion)
    # sans homéostasie -> biais de popularité. B2 retire l'usage du ranker et lui
    # donne son SEUL effet via le worker offline (survie/refresh), mesuré SOUS
    # pression d'oubli (là où la consolidation a un rôle à jouer).
    #
    # (1) Découplage du ranker (prérequis B1) : si False, `hebbian.on_retrieval` ne
    # tisse PLUS d'arête co_retrieval -> le PPR ne voit que le graphe write-time
    # (RELATION/CONTAINS), identique à un store jamais exercé. La force/access_count
    # continue d'être mise à jour (la consolidation en a besoin), mais ne touche pas
    # le rang (cumuler avec drop_strength_source=True). DÉFAUT True = comportement
    # actuel inchangé. B2 le met à False via BRAINMEM_USAGE_DRIVES_RANKER=0.
    usage_drives_ranker: bool = True
    # (2) Propagation graph-locale du refresh : depuis chaque épisode EXERCÉ, le
    # worker rafraîchit aussi (à `refresh_amount * refresh_propagate`) les épisodes
    # VOISINS par la preuve partagée (passage -> phrase CONTAINS -> passage), le long
    # des arêtes write-time UNIQUEMENT (n'ajoute/retire aucune arête -> topologie PPR
    # intacte). C'est l'analogue homéostatique du biais de popularité : exercer une
    # preuve élève la SURVIE de ses voisins de graphe, pas leur rang. 0 = off (défaut).
    refresh_propagate_hops: int = 0
    refresh_propagate: float = 0.5         # fraction de refresh_amount pour les voisins
    refresh_access_min: int = 3            # access_count mini pour être graine de propagation

    def validate(self) -> "Config":
        if self.sparse_active > self.sparse_dim:
            raise ValueError("sparse_active ne peut pas dépasser sparse_dim")
        if not 0.0 < self.ppr_alpha < 1.0:
            raise ValueError("ppr_alpha doit être dans ]0, 1[")
        if self.cluster_min_size < 1:
            raise ValueError("cluster_min_size >= 1")
        return self
