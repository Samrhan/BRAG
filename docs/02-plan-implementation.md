# Plan d'implémentation : couche mémoire bio-inspirée pour RAG

> Document compagnon : `01-neurosciences-memoire.md` (le « pourquoi » biologique de chaque
> composant). Ce document-ci est le « comment » : architecture, modèles de données,
> algorithmes, découpage en stages, critères de succès, tests.
>
> Public : agent de code. Le plan est volontairement explicite et séquentiel. Chaque stage
> est un jalon livrable et testable. On ne passe au stage suivant que si le critère de
> succès du stage courant est atteint.

---

## 1. Principes directeurs

1. **Itérer vite d'abord, optimiser ensuite.** Stages 0 à 2 en Python (vitesse
   d'expérimentation). Réécriture du cœur chaud en Rust seulement quand le design est figé
   (voir section Stack).
2. **Le goulot est le LLM, pas notre calcul.** On n'optimise pas notre code tant que les
   appels LLM (abstraction, extraction, scoring) dominent la latence.
3. **Tout est mesurable.** Chaque dynamique ajoutée doit améliorer une métrique sans en
   régresser une autre. Sinon on la retire.
4. **Le critère de succès global** : le système doit *s'améliorer avec l'usage*. Un RAG
   classique se dégrade quand le corpus grossit ; le nôtre doit voir sa précision monter et
   son coût par requête baisser à mesure qu'il consolide.
5. **Réversibilité.** Aucune opération destructive non réversible (l'oubli compresse ou
   archive, il ne supprime pas dur ; la reconsolidation versionne avant d'éditer).

---

## 2. Stack technique

### Phase recherche (Stages 0 à 2) : Python
- **Langage** : Python 3.11+.
- **Embeddings** : `sentence-transformers` (modèle local, ex. `bge-m3` ou `nv-embed` selon
  ressources) ou API. Tourner en local sur le M5 via MPS/MLX quand possible.
- **Recherche vectorielle** : FAISS (CPU pour le POC) ou Qdrant en local.
- **Graphe** : `networkx` (PPR intégré via `pagerank`), suffisant pour le POC. Migration
  possible vers Neo4j/Memgraph si le volume l'exige.
- **LLM** : SDK Anthropic (abstraction, extraction de triplets, scoring de surprise,
  reconsolidation). Possibilité de router les tâches simples vers un modèle local (Ollama)
  pour le coût.
- **Persistance** : SQLite au départ (épisodes, métadonnées, versions), simple et local-first.
- **Orchestration du worker** : un simple scheduler (APScheduler) ou un script cron + lock.
- **Tests** : `pytest`. **Évaluation** : scripts dédiés (voir section Évaluation).

### Phase moteur (Stage 3+) : Rust
- Déclenchée seulement quand l'architecture est stable et qu'on veut un daemon durable
  (consolidation continue, concurrence worker offline / récupération online, local-first).
- Réécriture du **cœur chaud uniquement** : store, couche de récupération, ordonnanceur de
  consolidation. L'orchestration LLM reste mince.
- Écosystème : Qdrant (Rust natif) pour le vectoriel, `petgraph` pour le graphe, `candle`
  ou bindings MLX pour l'inférence locale, intégration possible comme composant Tauri.
- **C++ seulement** sur besoin spécifique avéré (intégration profonde FAISS, SIMD manuel
  pour une couche Hopfield/VSA à grande échelle). Pas nécessaire pour le POC.

---

## 3. Architecture cible

```
                    ┌─────────────────────────────────────────┐
                    │                ORCHESTRATEUR              │
                    │  (reçoit requêtes, appelle LLM, expose API)│
                    └───────────────┬─────────────┬─────────────┘
                                    │             │
                       écriture     │             │   lecture
                                    ▼             ▼
        ┌───────────────────────────────┐   ┌──────────────────────────────┐
        │   STORE RAPIDE (épisodique)    │   │   COUCHE DE RÉCUPÉRATION       │
        │   = hippocampe                 │   │   - similarité vectorielle     │
        │   - log append-only            │   │   - complétion (Hopfield/VSA)  │
        │   - clé éparse séparée         │   │   - PPR sur le graphe          │
        │   - force, accès, timestamp    │   │   - fusion des scores          │
        └───────────────┬───────────────┘   └──────────────┬───────────────┘
                        │                                   │
                        │     ┌─────────────────────────────┘
                        ▼     ▼
        ┌───────────────────────────────────────────────────┐
        │   STORE LENT (sémantique) = néocortex              │
        │   - graphe de connaissances (entités, claims)      │
        │   - résumés sémantiques abstraits                  │
        │   - arêtes pondérées (renforcement hebbien)        │
        └───────────────────────┬───────────────────────────┘
                                ▲
                                │  réorganise, abstrait, oublie
                    ┌───────────┴────────────────┐
                    │   WORKER DE CONSOLIDATION   │
                    │   « sommeil » (offline)     │
                    │   - priorise                │
                    │   - abstrait épisode→sémant.│
                    │   - renforce / élague       │
                    │   - rafraîchit              │
                    └─────────────────────────────┘
```

Flux d'écriture : item entrant → calcul du score de surprise (gating) → si retenu, écriture
dans le store rapide avec clé éparse + force initiale.

Flux de lecture : requête → récupération multi-source (vecteur + complétion + PPR) → fusion
→ renforcement hebbien des traces et arêtes touchées → si contradiction détectée,
déclenchement de la reconsolidation.

Flux offline : le worker tourne à intervalle régulier ou à l'inactivité, priorise, abstrait,
réorganise, oublie, rafraîchit.

---

## 4. Modèle de données

### Épisode (store rapide)
```
Episode {
  id: UUID
  content: str                # texte brut de l'interaction / du chunk
  embedding: vec[float]       # dense
  sparse_key: vec             # clé éparse pour séparation de motif (HDC ou sparsifiée)
  strength: float             # force mutable, décroît dans le temps, monte au rappel
  salience: float             # score de surprise/nouveauté à l'encodage (fixe)
  access_count: int           # nb de récupérations
  last_access: timestamp
  created_at: timestamp
  consolidated: bool          # déjà abstrait par le worker ?
  source_refs: list[UUID]     # provenance
}
```

### Noeud sémantique (store lent)
```
SemanticNode {
  id: UUID
  type: enum {entity, claim, summary}
  content: str                # fait/préférence/résumé décontextualisé
  embedding: vec[float]
  strength: float
  confidence: float           # 0..1, utilisé pour gating de reconsolidation
  derived_from: list[UUID]    # épisodes sources (garde le lien épisodique)
  version: int
  created_at, updated_at: timestamp
}
```

### Arête (graphe sémantique)
```
Edge {
  src: UUID
  dst: UUID
  weight: float               # renforcé par co-récupération (hebbien), décroît sinon
  type: enum {relation, context, co_retrieval, synonym}
  last_reinforced: timestamp
}
```

### Version (audit de reconsolidation)
```
MemoryVersion {
  node_id: UUID
  version: int
  content_before: str
  content_after: str
  reason: str                 # quelle requête/contexte a déclenché l'édition
  confidence_at_edit: float
  timestamp: timestamp
}
```

---

## 5. Découpage du dépôt

```
brain-memory/
├── README.md
├── docs/
│   ├── 01-neurosciences-memoire.md
│   └── 02-plan-implementation.md
├── pyproject.toml
├── src/brainmem/
│   ├── stores/
│   │   ├── episodic.py        # store rapide
│   │   ├── semantic.py        # store lent (graphe + résumés)
│   │   └── versions.py        # audit reconsolidation
│   ├── encoding/
│   │   ├── embeddings.py
│   │   ├── sparse_key.py      # séparation de motif (HDC)
│   │   └── surprise.py        # score de nouveauté/saillance (gating)
│   ├── retrieval/
│   │   ├── vector.py
│   │   ├── completion.py      # Hopfield moderne / nettoyage VSA
│   │   ├── ppr.py             # PageRank personnalisé sur le graphe
│   │   ├── fuse.py            # fusion des scores multi-source
│   │   └── loop.py            # récupération itérative multi-saut, Stage 4
│   ├── plasticity/
│   │   ├── hebbian.py         # renforcement co-récupération
│   │   └── decay.py           # décroissance des forces
│   ├── reconsolidation/
│   │   └── edit.py            # détection contradiction + édition en place
│   ├── consolidation/
│   │   ├── worker.py          # boucle offline « sommeil »
│   │   ├── prioritize.py      # saillance × utilité × fréquence
│   │   ├── abstract.py        # épisode → sémantique (LLM)
│   │   └── forget.py          # compression/élagage adaptatif
│   ├── context/               # Stage 4 : contexte comme mémoire de travail
│   │   ├── budget.py          # budget de tokens borné, reconstruit par tour
│   │   ├── working_set.py     # working set épinglé + éviction vers l'épisodique
│   │   └── assemble.py        # reconstruction du contexte minimal à chaque tour
│   ├── orchestrator.py        # API write/read, glue LLM
│   └── config.py
├── eval/
│   ├── datasets/              # MuSiQue, 2Wiki, HotpotQA, + longitudinal maison
│   ├── benchmark_qa.py
│   └── benchmark_longitudinal.py
└── tests/
```

---

## 6. Stage 0 — Baseline (semaine 1-2)

**Objectif** : reproduire un RAG associatif de l'état de l'art comme témoin, et poser le
substrat de récupération validé.

### Tâches
1. Pipeline RAG vectoriel standard : chunk → embed → index FAISS → top-k cosinus.
2. Couche graphe + PPR à la HippoRAG 2 :
   - extraction de triplets (entités/relations) par le LLM (OpenIE) sur chaque passage.
   - construction d'un graphe : noeuds = phrases/entités, + **noeuds passages** reliés par
     des arêtes « contains » (codage dense en plus du codage épars des phrases).
   - récupération : **query-to-triple** (matcher la requête entière aux triplets par
     embedding, pas du NER-vers-noeud), puis PPR avec ces triplets comme graines.
   - **recognition memory** : filtrer par LLM les triplets top-5 avant de les utiliser
     comme graines PPR.
3. Orchestrateur minimal exposant `write(item)` et `read(query) -> passages`.

### Livrable
Deux systèmes interrogeables : RAG vectoriel pur (témoin) et RAG-graphe-PPR (substrat).

### Critère de succès
Reproduire l'ordre de grandeur HippoRAG 2 sur un sous-ensemble de MuSiQue / 2Wiki :
Recall@5 et F1 du système graphe ≥ témoin vectoriel sur les questions multi-saut.

### Tests
- Unitaires : extraction de triplets, construction du graphe, PPR converge.
- Intégration : `write` puis `read` retourne des passages pertinents sur un mini-corpus.

---

## 7. Stage 1 — Dynamiques à fort ROI (semaine 3-6)

**Objectif** : ajouter les briques bio-inspirées simples et à forte valeur. Aucune ne coûte
cher, toutes apportent vite.

### 7.1 Renforcement hebbien (`plasticity/hebbian.py`)
À chaque récupération :
- incrémenter `strength` et `access_count` des traces retournées, mettre à jour `last_access`.
- pour chaque paire de mémoires co-récupérées, renforcer l'arête `co_retrieval` (créer si
  absente) : `weight += learning_rate * (1 - weight)` (saturation douce).

```
def on_retrieval(retrieved: list[Memory]):
    for m in retrieved:
        m.strength = min(1.0, m.strength + ALPHA)
        m.access_count += 1
        m.last_access = now()
    for a, b in combinations(retrieved, 2):
        e = graph.get_or_create_edge(a.id, b.id, type="co_retrieval")
        e.weight = e.weight + LR * (1 - e.weight)
        e.last_reinforced = now()
```

### 7.2 Décroissance des forces (`plasticity/decay.py`)
Décroissance temporelle douce, appliquée par le worker ou à la lecture (lazy) :
`strength *= exp(-LAMBDA * dt)`. Les arêtes non renforcées décroissent aussi. Ce qui sert
reste fort, ce qui ne sert pas s'efface lentement.

### 7.3 Gating par la surprise (`encoding/surprise.py`)
À l'écriture, calculer un score de nouveauté/saillance :
- v1 simple : `surprise = 1 - max_cosine_similarity(item, mémoire_existante)`.
- v2 : combiner avec un score d'importance fourni par le LLM (« cette info est-elle nouvelle
  / importante ? »).
- décision : si `surprise < seuil`, ne pas écrire (ou fusionner avec la mémoire proche). La
  force initiale de la mémoire écrite est proportionnelle à `surprise`.

### 7.4 Reconsolidation (`reconsolidation/edit.py`)
À la récupération, si le contexte courant **contredit ou étend** une mémoire retrouvée :
- ouvrir une « fenêtre labile » : récupérer la mémoire candidate.
- détecter contradiction/extension via le LLM (compare contenu stocké vs contexte).
- si `confidence_du_nouveau > seuil` : **versionner** (écrire un `MemoryVersion`) puis
  éditer en place (fusion/correction/mise à jour de `confidence`). Sinon, ne rien toucher.
- garde-fous : provenance conservée, version incrémentée, jamais d'édition sous le seuil.

```
def maybe_reconsolidate(retrieved, context):
    for m in retrieved:
        verdict = llm_compare(m.content, context)   # {consistent, contradicts, extends}
        if verdict != "consistent" and verdict.confidence > TAU:
            versions.save(m, reason=context.query, conf=verdict.confidence)
            m.content = llm_merge(m.content, context, verdict)
            m.version += 1
            m.updated_at = now()
```

### Livrable
Le système témoin du Stage 0 augmenté de : renforcement hebbien, décroissance, gating par
surprise, reconsolidation.

### Critère de succès (seuil pour passer au Stage 2)
- Gain mesurable de précision de récupération vs Stage 0.
- Baisse mesurable du nombre de faits dupliqués/contradictoires stockés.
- Aucune régression sur les benchmarks QA du Stage 0.

### Tests
- Hebbien : après N co-récupérations, l'arête est plus forte et remonte au classement.
- Surprise : un doublon quasi-identique est rejeté ; une info nouvelle passe.
- Reconsolidation : une contradiction à haute confiance édite et versionne ; à basse
  confiance, ne touche rien. Vérifier que la version précédente est récupérable.

### Repli si échec
Si le hebbien ou la reconsolidation dégrade le QA (sur-fusion, dérive) : passer en
dual-store avec épisodes en lecture seule, et reconsolidation qui n'**ajoute** que des
noeuds sémantiques sans jamais éditer/supprimer.

---

## 8. Stage 2 — Worker de consolidation (semaine 6-12)

**Objectif** : la pièce maîtresse. Le batch offline qui réorganise la mémoire et la fait
s'améliorer avec l'usage. C'est ici qu'est l'innovation centrale.

### 8.1 Priorisation (`consolidation/prioritize.py`)
Sélectionner les épisodes à re-traiter en priorité :
`priority = w1 * salience + w2 * utility + w3 * frequency + w4 * surprise_recente`
où `utility` peut approximer la fréquence × récence d'accès. On ne re-traite pas tout, on
priorise comme le rejeu hippocampique priorise les expériences saillantes.

### 8.2 Abstraction épisode → sémantique (`consolidation/abstract.py`)
- regrouper les épisodes liés (clustering par embedding + arêtes du graphe).
- pour chaque grappe, demander au LLM un **résumé sémantique décontextualisé** (le gist) :
  faits, préférences, régularités. Écrire un `SemanticNode type=summary` avec `derived_from`
  pointant vers les épisodes sources.
- **garder les deux niveaux** : on n'efface pas les épisodes bruts, on ajoute la couche gist.
  La récupération choisira selon la requête (détail épisodique vs résumé sémantique).
- réorganiser le graphe : fusionner les noeuds synonymes, ajouter les arêtes inférées,
  construire des résumés hiérarchiques (communautés) si le volume le justifie.

### 8.3 Oubli adaptatif (`consolidation/forget.py`)
- identifier les traces à faible `strength`, redondantes, jamais récupérées.
- **compresser vers le gist** (remplacer N épisodes redondants par leur résumé) ou
  **archiver en cold tier**, plutôt que supprimer dur.
- l'oubli est donc de la compression réversible, modulée par la valeur.

### 8.4 Rafraîchissement (boucle de persistance)
- re-renforcer périodiquement les mémoires à forte valeur (analogue à l'auto-entretien
  CaMKII/PKMζ) pour qu'elles ne décroissent pas sous le seuil d'oubli.

### 8.5 Ordonnancement (`consolidation/worker.py`)
- déclenchement : cron régulier, ou détection d'inactivité, ou seuil de volume d'épisodes
  non consolidés atteint.
- concurrence : le worker écrit dans le store lent pendant que la récupération online lit.
  Gérer les verrous (en Python, sérialiser ; en Rust plus tard, vrai accès concurrent).

### Livrable
Système complet à deux stores avec consolidation offline opérationnelle.

### Critère de succès (le critère central du projet)
Sur l'évaluation longitudinale (corpus qui grossit dans le temps) : la précision **monte**
et le coût par requête **baisse** à mesure que le système consolide, là où le RAG témoin se
dégrade. C'est la démonstration de l'innovation. Si ce critère est atteint, le POC est un
succès.

### Tests
- Abstraction : une grappe d'épisodes produit un résumé sémantique correct et lié aux sources.
- Oubli : une trace faible et redondante est compressée, pas perdue (récupérable via le gist
  ou le cold tier).
- Longitudinal : voir section Évaluation.

---

## 9. Stage 3 — Frontière (mois 3+)

**Objectif** : explorer les directions à plus haut risque, seulement si elles battent le
Stage 2 sur l'évaluation longitudinale. Sinon, on s'arrête au Stage 2.

- **Couche de complétion adressable par contenu** (`retrieval/completion.py`) : Hopfield
  moderne (récupération en un pas, équivalente à l'attention transformer, corrige le bruit)
  comme couche de récupération robuste sur cue partiel.
- **Store associatif VSA/HDC** : représentation symbolique compositionnelle (binding,
  bundling, permutation) en haute dimension, comme store secondaire pour le rappel
  structuré. Risques : capacité de la mémoire de nettoyage, accumulation de bruit de
  binding, mapping des embeddings LLM vers des codes HD propres. Prototyper en secondaire.
- **Signal de surprise par predictive coding / énergie libre** : remplacer le proxy de
  similarité par une vraie mesure d'erreur de prédiction. Principiel mais délicat.
- **Réécriture du cœur en Rust** : quand le design est figé, porter store + récupération +
  ordonnanceur. Garder l'orchestration LLM mince.

### Règle de décision
Garder ce qui bat le Stage 2 sur le benchmark longitudinal, jeter le reste.

---

## 10. Stage 4 — Contexte comme mémoire de travail (après Stage 2)

**Objectif** : rendre le contexte du LLM minimal et reconstruit à chaque tour depuis le
brain, au lieu de le laisser s'accumuler. But concret : tenir sur de très longues
conversations (centaines de tours) sans exploser la fenêtre, et borner le coût en tokens par
tour. Le contexte cesse d'être un journal qui gonfle, il devient une mémoire de travail
petite et active.

**Lien neuroscience (important pour ne pas se tromper de cible).** Voir docs/01 section 3
(CLS). Le contexte du LLM est l'analogue de la mémoire de travail (préfrontal), le brain est
l'analogue de la mémoire à long terme. On ne « remplace » pas le contexte par le brain : ce
serait remplacer la mémoire de travail par la mémoire à long terme, ce que le cerveau ne
fait jamais. On rétrograde le contexte au rôle de mémoire de travail (minimal, actif) et on
fait du brain l'unique état persistant. Le contexte ne peut pas être supprimé (le LLM est
une fonction du contexte vers le token suivant), il est réduit à son rôle légitime.

### Budget de tokens (`context/budget.py`)
Allocation fixe et bornée, reconstruite à chaque tour, sans accumulation :
`contexte = système + working_set (cap) + mémoires_récupérées (cap) + requête`. Le coût par
tour devient constant au lieu de croître linéairement avec la longueur de la conversation.
C'est le gain principal recherché.

### Working set épinglé (`context/working_set.py`)
Petit ensemble épinglé qui maintient la continuité de la tâche en cours : état de tâche,
objectifs actifs, quelques tours récents saillants. Analogue de la mémoire de travail
préfrontale. Politique d'éviction : quand le working set dépasse son cap, résumer-et-évincer
vers le store épisodique (micro-événement de consolidation). Rien n'est perdu, c'est écrit
dans le brain avant d'être retiré du contexte.

### Reconstruction du contexte à chaque tour (`context/assemble.py`)
À chaque tour : requête → le brain récupère les mémoires pertinentes → on assemble un
contexte minimal (système + working set + mémoires récupérées + requête) → le LLM répond →
on réécrit dans le brain. Le contexte est un cache transitoire, le brain est la vérité.

### Récupération itérative (`retrieval/loop.py`)
Une récupération en un coup par tour ne co-surface pas forcément les faits interdépendants
nécessaires au raisonnement multi-saut. Boucle agentique : récupère → raisonne → récupère
encore, avec critère d'arrêt (budget atteint, confiance suffisante, plus de gain marginal,
ou plafond d'itérations). Nécessaire pour le multi-saut, au prix de latence.

### Le rappel comme métrique bloquante
Changement de mode d'échec à surveiller. Avec un contexte plein, tout est présent et l'échec
est « plus de place » (visible). Avec un contexte minimal reconstruit, si le brain rate une
mémoire pertinente elle est simplement absente ce tour-là : l'échec devient « a oublié
silencieusement la bonne chose » (invisible, donc plus dangereux). Le rappel est la métrique
numéro un de ce stage, traitée comme bloquante.

### Livrable
Orchestrateur qui reconstruit un contexte minimal borné à chaque tour, working set géré avec
éviction vers l'épisodique, boucle de récupération itérative pour le multi-saut.

### Critère de succès
Sur conversations très longues (centaines de tours) : à qualité de réponse égale ou
meilleure que le mode contexte-accumulé, le coût en tokens par tour est borné (ne croît pas
avec la longueur de la conversation) et le rappel reste au-dessus d'un seuil fixé. Point clé:
coût par tour constant au lieu de linéaire, sans chute de rappel.

### Tests
- Budget : le contexte ne dépasse jamais le budget, quelle que soit la longueur.
- Working set : l'éviction résume et écrit dans l'épisodique avant retrait ; rien n'est perdu.
- Rappel : sur un jeu de faits injectés tôt et requis tard, mesurer le taux de surface
  (métrique bloquante).
- Itératif : une question multi-saut surface bien les faits interdépendants ensemble.

### Repli si échec
Si le rappel chute sous le seuil : élargir le working set épinglé, augmenter le cap des
mémoires récupérées, ou renforcer la boucle itérative. En dernier recours, mode hybride :
contexte minimal + fenêtre glissante des N derniers tours bruts.

---

## 11. Stratégie d'évaluation

### Benchmarks de récupération/QA (Stages 0-1)
MuSiQue et 2Wiki (multi-saut), HotpotQA, NarrativeQA (sense-making). Métriques : Recall@5,
F1. Servent de garde contre les régressions.

### Benchmark longitudinal (le vrai test, Stage 2)
Aucun benchmark existant ne mesure si une mémoire « s'améliore avec l'usage ». Il faut le
construire :
- simuler un flux d'interactions dans le temps (corpus croissant, requêtes répétées,
  informations qui évoluent et se contredisent).
- mesurer, à intervalles : précision de récupération, coût par requête (tokens/latence),
  taille du store, taux de doublons/contradictions.
- comparer la **trajectoire** du système bio-inspiré vs RAG témoin. Le système doit voir sa
  courbe de précision monter et son coût baisser ; le témoin se dégrade.
- s'inspirer de LoCoMo (conversations longues) pour le design des scénarios.

### Évaluation du contexte minimal (Stage 4)
- **coût en tokens par tour en fonction du numéro de tour** : doit rester borné (plat) en
  mode contexte minimal, vs croissance linéaire en mode contexte accumulé.
- **rappel par tour** : taux de faits pertinents surfacés quand requis. Métrique bloquante.
- **protocole « inject-early, query-late »** : injecter des faits tôt, les requérir des
  centaines de tours plus tard, mesurer s'ils sont retrouvés.

---

## 12. Risques et mitigations (récapitulatif)

| Risque | Mitigation |
|---|---|
| Reconsolidation propage des erreurs (faux souvenirs) | Versioning, provenance, seuil de confiance, repli en mode ajout-seul |
| Oubli perd un souvenir rare mais critique | Oubli réversible : compresser/archiver, jamais supprimer dur |
| Sur-abstraction : perte du détail épisodique | Garder les deux niveaux (épisodes + gist), la récupération choisit |
| Mauvais calibrage de la surprise (flood ou perte) | Multi-signaux (nouveauté + pertinence + importance LLM), tuning |
| Hebbien crée de la dérive / sur-fusion | Saturation douce, décroissance, repli lecture seule |
| Optimisation prématurée en Rust | Rester en Python jusqu'au gel du design |
| Pas de métrique pour « s'améliore avec l'usage » | Construire le benchmark longitudinal dès le Stage 2 |
| Échec de rappel silencieux (Stage 4, pire que la limite visible) | Rappel = métrique bloquante, récupération itérative, working set épinglé |
| Latence accrue par tour (récupération + boucles, Stage 4) | Critère d'arrêt, plafond d'itérations, cache du working set |
| Perte de continuité de tâche en contexte minimal | Working set épinglé + éviction par résumé vers l'épisodique |

---

## 13. Ordre d'exécution résumé pour l'agent

1. Lire `01-neurosciences-memoire.md` pour le contexte conceptuel.
2. Monter le squelette du dépôt (section 5).
3. Stage 0 : RAG vectoriel témoin + graphe/PPR. Valider le critère.
4. Stage 1 : hebbien, décroissance, surprise, reconsolidation. Valider le critère et les
   garde-fous. Si régression, appliquer le repli.
5. Stage 2 : worker de consolidation (priorisation, abstraction, oubli, rafraîchissement).
   Construire le benchmark longitudinal. Valider le critère central.
6. Stage 3 : seulement si le Stage 2 tient, explorer Hopfield/VSA/predictive coding, puis
   réécrire le cœur en Rust.
7. Stage 4 : contexte comme mémoire de travail minimale (budget de tokens, working set
   épinglé, reconstruction par tour, récupération itérative). Valider coût borné + rappel.

À chaque stage : ne pas avancer tant que le critère de succès n'est pas atteint et que les
tests passent.