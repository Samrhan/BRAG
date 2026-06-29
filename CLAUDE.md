# CLAUDE.md

Manuel d'opération pour l'agent de code sur ce dépôt. À lire au début de chaque session.
Court par design : les détails sont dans `docs/`, pas ici.

## Ce qu'on construit

Une couche mémoire bio-inspirée pour un système de type RAG. L'innovation n'est pas dans la
récupération mais dans les **dynamiques temporelles** : la mémoire consolide, abstrait,
renforce ce qui sert, réécrit au rappel (reconsolidation) et oublie activement. Objectif
mesurable du projet : le système doit **s'améliorer avec l'usage** là où un RAG classique se
dégrade quand le corpus grossit.

## Documents de référence (lire avant de coder)

- `docs/01-neurosciences-memoire.md` : le contexte conceptuel. Pourquoi chaque composant
  existe, avec la correspondance biologie → primitive logicielle. À lire pour comprendre
  l'intention d'un module avant de le modifier.
- `docs/02-plan-implementation.md` : la feuille de route exécutable. Architecture, modèle de
  données, découpage des modules, stages avec pseudocode, critères de succès, tests. C'est
  la source de vérité pour *quoi* construire et *dans quel ordre*.

En cas de doute sur l'intention d'un composant, le `01` prime pour le « pourquoi », le `02`
prime pour le « comment ».

## Règles non négociables

1. **Avancement par stage.** On ne passe au stage suivant que si le critère de succès du
   stage courant (défini dans le `02`) est atteint ET que les tests passent. Ne pas
   anticiper sur un stage futur.
2. **Réversibilité.** Aucune opération destructive non réversible. L'oubli compresse ou
   archive, il ne supprime jamais dur. La reconsolidation versionne avant d'éditer.
3. **Tout ajout de dynamique doit être mesuré.** Une brique bio-inspirée qui dégrade une
   métrique sans en améliorer une autre est retirée, pas conservée « au cas où ».
4. **Pas d'optimisation prématurée.** Rester en Python jusqu'au gel du design (fin Stage 2).
   Le goulot est le LLM, pas notre calcul : ne pas micro-optimiser notre code tant que les
   appels LLM dominent la latence.
5. **Garde-fous de la reconsolidation toujours présents.** Provenance conservée, version
   incrémentée, seuil de confiance respecté. Jamais d'édition en place sous le seuil.

## Stack

- Stages 0 à 2 : Python 3.11+. Embeddings via `sentence-transformers` (local sur M5
  MPS/MLX si possible). Vectoriel FAISS ou Qdrant local. Graphe `networkx` (PPR intégré).
  LLM via SDK Anthropic, tâches simples routables vers Ollama. Persistance SQLite.
- Stage 3+ : réécriture du **cœur chaud uniquement** en Rust (store, récupération,
  ordonnanceur), quand le design est figé. C++ seulement sur besoin spécifique avéré.

## Conventions de code

- Style : suivre PEP 8, type hints obligatoires sur les signatures publiques.
- Un module = une responsabilité, conforme au découpage de `src/brainmem/` dans le `02`.
- Séparer strictement : l'**index/identité** d'une mémoire de son **contenu/force** (c'est
  un principe de conception issu de la dissociation engramme/poids, voir `01` section 1).
- Garder les **deux niveaux** de mémoire (épisodes bruts + résumés sémantiques). Ne jamais
  remplacer les épisodes par leur abstraction ; on ajoute la couche gist, on n'écrase pas.
- Toute écriture en mémoire longue passe par le gating de surprise. Toute lecture déclenche
  le renforcement hebbien des traces et arêtes touchées.

## Commandes

```bash
# install
pip install -e .

# tests
pytest

# benchmarks QA (garde anti-régression, Stages 0-1)
python eval/benchmark_qa.py

# benchmark longitudinal (critère central, Stage 2)
python eval/benchmark_longitudinal.py
```

## État d'avancement

Tenir à jour la case du stage courant ici à chaque session.

- [x] Stage 0 : baseline RAG vectoriel + graphe/PPR — *implémenté + testé*
- [x] Stage 1 : hebbien, décroissance, surprise, reconsolidation — *implémenté + testé*
- [x] Stage 2 : worker de consolidation + benchmark longitudinal — *implémenté + testé*
- [ ] Stage 3 : frontière (Hopfield/VSA/predictive coding) + portage Rust
- [ ] Stage 4 : contexte comme mémoire de travail minimale (budget tokens, working set, rappel borné)

> Note de validation : le code des Stages 0-2 tourne hors-ligne avec des
> fournisseurs déterministes (`HashingEmbedder`, `HeuristicLLM`) et passe la suite
> de tests (`pytest`).
>
> Mesuré avec de VRAIS embeddings/LLM locaux (Ollama : `nomic-embed-text` +
> `qwen2.5:7b`), éval rendue REPRODUCTIBLE par le cache LLM (`BRAINMEM_LLM_CACHE`
> -> graphe extrait déterministe ; un re-run donne des chiffres identiques en ~25 s).
> - **Stage 0 (récupération)** — Recall@5, balayage des poids de fusion via
>   `eval/diagnose_fusion.py` :
>   - HotpotQA bridge (dense FORT, vecteur 0.95) : le graphe ÉGALE le vecteur — pas
>     de marge à gagner quand le dense réussit déjà.
>   - MuSiQue (DUR, 20 distracteurs/q, vecteur 0.60) : une augmentation LÉGÈRE du
>     graphe DÉPASSE le vecteur (`ppr 0.25` → 0.65) ; l'équipoids le fait CHUTER
>     (`ppr 1.0` → 0.45 : le PPR bruité noie le signal dense ; `ppr 0.5` → 0.55).
>   Conclusion : le graphe aide là où le dense a de la marge, à condition d'un poids
>   LÉGER. Défaut fixé à `ppr 0.25` (≥ vecteur sur toy/HotpotQA/MuSiQue). Caveat :
>   N=10 questions — à confirmer à plus grand N.
> - **Stage 2 (longitudinal, jouet)** : direction tenue — le témoin se dégrade
>   (store 3→11, doublons 0→55%), le bio contient (store 3→7, doublons ≤29%,
>   précision tenue). MAIS jouet conçu AVEC des doublons -> favorable par construction.
> - **Stage 2 (longitudinal, RÉEL : LoCoMo, `eval/benchmark_locomo.py`)** — conv-0,
>   19 sessions, 419 tours, evidence-recall@5 (mesure NON INVASIVE), n=1 :
>   - ❌ **ARTEFACT DE BARÈME (trouvé par revue red/blue, corrigé).** Le claim initial
>     « le gist écrase le témoin / est la MEILLEURE source » (0.39 vs 0.22) était un
>     artefact de `_score_bio` : un slot RÉSUMÉ était crédité de l'UNION des dia_ids de
>     TOUS ses épisodes-source (~jusqu'à 50), un slot épisode/témoin d'1 seul. Or 75% du
>     gold est singleton -> un gist fourre-tout scorait recall~1 sans révéler la preuve
>     (précision bio mesurée ~1%, jamais affichée avant). Corrigé : barème `best` (défaut,
>     `BRAINMEM_LOCOMO_GIST_CREDIT`) crédite au plus 1 dia/slot (source la mieux appariée
>     à la question) -> symétrique au témoin ; colonne précision ajoutée à la trajectoire.
>   - ❗ **Re-mesuré (MÊME graphe, conv-0 19 sessions) — l'avantage du gist S'INVERSE.** Sous
>     `best`, au défaut `gist=2` : bio 0.51→**0.10** vs témoin **0.22**. Le `gist=2` était calé
>     SUR le barème cassé -> INVALIDE (il pousse dans le top-k des gists qui abstraient la preuve).
>   - ✅ **Re-tuné honnêtement (A, `eval/diagnose_locomo.py`, barème `best`).** En balayant les
>     poids : le GIST n'aide PAS l'evidence-recall (w≤1 -> 0.308 = identique à gist=0) et est
>     catastrophique à w=2 (0.096) ; le VRAI gain vient du **GRAPHE/PPR** — épisodes seuls 0.232
>     (≈ témoin 0.225) -> +ppr 0.25 = **0.308** (+0.08, +37% rel.), concentré sur multi-saut
>     (c1 0.03→0.08) et temporel (c2 0.30→0.57). Défaut re-tuné **`gist 2→1`**. Conclusion HONNÊTE :
>     le bio bat un RAG vectoriel nu MODESTEMENT, **par le graphe, pas par le gist** ; la
>     consolidation/gist ne se justifie pas sur l'evidence-recall (valeur éventuelle = synthèse
>     de réponse, non mesurée). n=1 conv-0 -> à confirmer à n=10.
>   - ❌ **Critère central « s'améliore avec l'usage » — TESTÉ proprement (B), NON soutenu.**
>     Le scoring `mutate=False` neutralise les dynamiques d'usage -> on a bâti le protocole dédié
>     `eval/benchmark_usage.py` : à chaque jalon on EXERCE `bio_usage` via `read(mutate=True)`
>     (×3) sur une cohorte USAGE, puis on score un HOLD-OUT DISJOINT (vs `bio_control` ingéré à
>     l'identique, sans usage). Le chemin de lecture est sûr (`allow_edit=False` -> l'usage
>     RENFORCE, n'édite pas). Résultat (conv-0, barème best, config honnête) : `bio_usage` est
>     SOUS `bio_control` à **17/19 jalons** (médiane Δ -0.032 ; final 0.304 vs 0.329 ; l'écart
>     apparaît dès la session 2). L'usage NUIT légèrement : renforcer des traces (force + arêtes
>     co_retrieval) les rend globalement plus récupérables -> **biais de POPULARITÉ** qui chasse
>     la preuve des questions non-exercées. La pente d'usage moins négative (-0.001 vs -0.007) est
>     un artefact de convergence (usage chute plus vite tôt), pas un gain. Variante DÉCISIVE
>     entité-partagée (B', `BRAINMEM_USAGE_SPLIT=shared` : usage/holdout partagent la preuve ->
>     meilleur cas du mécanisme) : MÊME RÉSULTAT — `bio_usage` sous `bio_control` (médiane Δ
>     -0.033, usage>control 4/19, final 0.291 vs 0.298). DEUX designs (aléatoire + partagé),
>     deux fois négatif : le biais de popularité (106 questions exercées renforcent un énorme
>     ensemble de traces) noie le bénéfice ciblé. Conclusion AVANT re-conception : critère central
>     non soutenu, même dans son meilleur cas.
>   - 🔬 **Enquête grounded (workflow red/blue + micro-tests sur les vraies fonctions `fuse`/`hebbian`)
>     sur POURQUOI l'usage nuit.** Cause racine = plasticité GLOBALE/absolue sans homéostasie, sur
>     DEUX canaux : (1) DOMINANT `co_retrieval -> PPR` (poids 0.25) — les cliques tissées par
>     `on_retrieval` captent la masse du random-walk (micro-test : preuve gold connectée 0.066->0.041,
>     rang 1/7 -> dernier) ; B' preuve-partagée est le PIRE cas (le drain exige une composante connectée
>     au seed), pas le meilleur. (2) MARGINAL `strength` (poids 0.2) — la fusion RRF rang-seul la réduit
>     à un tie-break d'un cran (l'ampleur du bump est inerte ; toutes les variantes « canal force »
>     prouvées byte-identiques -> écartées).
>   - 🔬 **Re-conception (grounded) — positive à n=1 (conv-0), NE GÉNÉRALISE PAS (cf. n=10 plus bas).** (1) Gate co_retrieval query-conditionnel (IDF) dans
>     le PPR (`ppr.py::_undirected_query_gated`, `config.ppr_coretrieval_gate`, DÉFAUT ON) : déterministiquement
>     INERTE sans usage (test verrouillé bit-à-bit -> +0.08 intact, no-regression 0.308 confirmé) ; sous
>     usage il coupe le drain des cliques non-pertinentes. (2) Retrait source `strength` de la fusion
>     (`config.drop_strength_source`, flag) : canal résiduel, la force pilote encore la consolidation
>     (access_count), seul son rôle inerte+nuisible au RANG est retiré. RÉSULTAT (conv-0, barème best,
>     +0.08 préservé) — l'usage passe de NUISIBLE à AIDANT dans le régime cible :
>     B' (preuve-partagée) médiane Δ(usage-control) -0.033 (origine) -> 0.000 (gate) -> **+0.014** (gate+drop),
>     usage>control 4/19 -> **10/19**, final usage 0.291<0.298 -> **0.333>0.287** ; verdict auto « USAGE AIDE ».
>     B (aléatoire) -0.032 -> -0.015, final usage 0.304<0.329 -> **0.314>0.300**. **Premier support mesurable
>     du critère central** : quand usage et requêtes PARTAGENT de la preuve (cas réaliste), exercer la
>     mémoire AIDE la récupération de questions liées. Outils : `BRAINMEM_PPR_COGATE`/
>     `BRAINMEM_DROP_STRENGTH`, `BRAINMEM_USAGE_SPLIT=shared|random`.
>   - 🟢 **n=10 — RÉCUP graphe CONFIRMÉE significative.** `eval/benchmark_locomo.py` n=10, IC95
>     bootstrap apparié : Δ(bio−témoin) = **+0.047, IC95 [+0.031, +0.063]** (exclut 0 -> SIGNIFICATIF),
>     bio>témoin dans **9/10** conversations. Le gain de récupération augmentée par le graphe (façon
>     HippoRAG) TIENT à n=10. C'est le résultat solide du projet.
>   - 🔴 **n=10 — critère central « s'améliore avec l'usage » RÉFUTÉ.** `eval/benchmark_usage.py` n=10,
>     full redesign (gate+drop_strength), IC95 bootstrap apparié : preuve-partagée Δ(usage−control) =
>     **−0.031, IC95 [−0.053, −0.007] SIGNIFICATIF (<0)**, usage>control **2/10** convs ; aléatoire
>     **−0.053 [−0.070, −0.037]**, 1/10. Le positif de conv-0 (+0.014) était du **bruit n=1** : il ne
>     généralise pas. Même re-conçues (biais de popularité atténué), les dynamiques d'usage RESTENT
>     nettes-négatives sur 10 conversations. **Conclusion honnête : la nouveauté bio-temporelle (gist +
>     dynamiques d'usage) n'est PAS soutenue ; la valeur confirmée du projet est la récupération
>     augmentée par le graphe.** Pistes restantes (non testées) : homéostasie plus agressive, ou
>     repenser l'usage comme signal de CONSOLIDATION (pas de rang de récupération).
>   - AUCUN gain de compression : LoCoMo non redondant (`dup`=0).
>   - Bugs corrigés via LoCoMo : (a) préfixe « [date] locuteur: » gonflait la similarité ->
>     76% des tours rejetés -> `write(embed_text=...)` ; (b) l'oubli archivait des tours
>     UNIQUES -> `forget_redundancy_sim` ; (c) demi-vie 8j->80j ; (d) BARÈME gist asymétrique
>     (ci-dessus). Bugs OUVERTS (revue red/blue, NON corrigés) : compare/recognize heuristiques
>     aveugles à la négation (chemin PAR DÉFAUT depuis le routage) ; quasi-doublon « contredisant »
>     réécrit un claim en place (`allow_edit`) ; oubli garde-fou purement embedding-cosine ;
>     cat-5 adversariale jamais évaluée.
>   - **n=1 ; NO-GO sur n=10** tant que barème+poids ne sont pas re-tunés honnêtement et qu'un
>     protocole de falsification n'est pas pré-enregistré (cf. synthèse red/blue).
> - **Optimisation LLM local (conv-0, 6 sessions, `eval/diagnose_local_llm.py`)** —
>   alternative au coût Claude. Deux leviers MESURÉS, gagnants sur tous les axes :
>   - **Modèle** : `qwen2.5:7b` > `llama3.1:8b` pour l'extraction — même vitesse
>     (2.1 vs 2.4 s/appel), 0 % malformés (vs 1 %), et RÉSOUT le locuteur en sujet
>     `(Caroline, went to, …)` au lieu de pronoms `(I, went to, …)` qui fragmentent
>     le graphe. Le 3b trop faible (15 % malformés). Défaut -> `qwen2.5:7b`.
>   - **Routage par tâche** (`route_to_heuristic`, `TaskRoutedLLM`) : `recognize`
>     (filtre pré-PPR, ~1460 appels/conv), `compare`, `score_importance` -> heuristique
>     déterministe ; `extract`/`summarize`/`merge` -> vrai modèle. Gain RÉEL = **vitesse 3×**
>     (299 s vs 902 s, 6 sessions). Le « meilleur recall 0.77 vs 0.73 / dégrade moins » était
>     sous le barème CASSÉ (union) ET confondu par la divergence d'extraction entre bras
>     (revue red/blue) -> NON FIABLE, retiré. Défaut -> les 3 routées, justifié par la VITESSE.
>   - **Parallélisation** (`warm_extract_cache`, `warm_extract_workers`) : l'extraction
>     est le coût LLM dominant ET une fonction PURE du texte -> on l'exécute en
>     PARALLÈLE pour tous les tours d'avance (remplit le cache) ; l'ingestion
>     ordre-dépendante (gating/reconso) reste séquentielle et INCHANGÉE. Mesuré
>     (serveur Ollama `OLLAMA_NUM_PARALLEL=4`) : **1,92× plus rapide** (282 s -> 147 s),
>     recall **identique bit à bit** à chaque jalon (preuve : on déplace *quand*
>     l'extraction tourne, pas *quoi*). `CachedLLM` rendu thread-safe (verrou ; appel
>     LLM hors verrou). Exige un serveur concurrent (défaut Ollama `-np 1` sérialise).
>   - Bilan : qwen2.5:7b + routage + warm parallèle = gratuit, ~**6× plus rapide** que
>     l'ancien défaut llama-full (902 s -> ~147 s). C'est un gain de VITESSE/COÛT, pas de
>     qualité : la qualité de récup reste à ré-établir sous barème honnête (cf. ci-dessus).
>
> Outils : `BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama BRAINMEM_LLM_CACHE=… python
> eval/benchmark_*.py` ; `eval/diagnose_fusion.py` (balaie la fusion). Datasets QA :
> `toy` | `hotpot` | `musique` (`BRAINMEM_QA_DATASET`) ; longitudinal : `locomo`.
> Reste à faire : LoCoMo n=10 (verdict pente apparié) ; comprendre pourquoi la
> consolidation n'aide pas l'evidence-recall (le gist déplace-t-il l'evidence ?).

## Pièges connus (voir `01` section 12 et `02` section 12)

- Ne pas simuler la biochimie (CaMKII, PKMζ). On prend le principe (rafraîchir les mémoires
  durables), pas la chimie.
- Ne pas partir sur Neural Turing Machine / DNC comme store (difficile à entraîner, passe
  mal à l'échelle).
- Ne pas survendre les analogies cerveau → logiciel : ce sont des métaphores de conception,
  pas des équivalences mécanistes.
- Le benchmark longitudinal est le maillon sans recette éprouvée : c'est lui qui valide le
  projet, le construire avec soin avant de conclure quoi que ce soit sur le Stage 2.