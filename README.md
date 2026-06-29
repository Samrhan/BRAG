# brain-memory (`brainmem`)

Couche mémoire **bio-inspirée** pour un système de type RAG. L'innovation n'est pas
dans la récupération mais dans les **dynamiques temporelles** : la mémoire
consolide, abstrait, renforce ce qui sert, réécrit au rappel (reconsolidation) et
oublie activement — pour **s'améliorer avec l'usage** là où un RAG figé se dégrade
quand le corpus grossit.

- Le « pourquoi » biologique : [`docs/01-neurosciences-memoire.md`](docs/01-neurosciences-memoire.md)
- Le « comment » (architecture, stages, critères) : [`docs/02-plan-implementation.md`](docs/02-plan-implementation.md)
- Le manuel agent : [`CLAUDE.md`](CLAUDE.md)

## État

Stages 0, 1 et 2 **implémentés et testés** (hors-ligne, déterministe). Validation
empirique des critères de succès sur vrais embeddings/datasets : à venir.
Voir l'« État d'avancement » dans `CLAUDE.md`.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'                 # cœur + pytest/sklearn
# extras optionnels (vrais fournisseurs) :
#   pip install -e '.[embeddings]'      # sentence-transformers
#   pip install -e '.[anthropic]'       # SDK Anthropic
```

Par défaut, tout tourne **sans réseau ni modèle** grâce aux fournisseurs
déterministes (`HashingEmbedder`, `HeuristicLLM`). On bascule vers les vrais
fournisseurs via la `Config`.

## Démarrage rapide

```python
from brainmem import Orchestrator, Config

mem = Orchestrator(Config())                      # hors-ligne par défaut
mem.write("Marie Curie discovered radium.")       # gating surprise -> trace épisodique
mem.write("Paris is the capital of France.")
mem.write("Lyon is the capital of France.")       # contradiction -> reconsolidation (versionnée)

res = mem.read("Who discovered radium?")          # vecteur + PPR + fusion, + hebbien
for item in res.items:
    print(item.kind, round(item.score, 3), item.content)

mem.consolidate()                                  # passe « sommeil » : abstraction, oubli, refresh
```

Vrais fournisseurs :

```python
Config(embedder="sentence-transformers", embedding_model="BAAI/bge-m3",
       llm="anthropic", anthropic_model="claude-haiku-4-5-20251001")
```

### Stack 100% locale (Apple Silicon, M5/24 Go) via Ollama

Aucune dépendance Python (le client utilise `urllib`), aucun appel distant, gratuit.

```bash
# 1. installer Ollama : https://ollama.com  (ou `brew install ollama`)
ollama serve &                      # démarre le serveur local (port 11434)
# 2. tirer les modèles (un ~7B tient confortablement en 24 Go)
ollama pull qwen2.5:7b             # LLM (extraction, comparaison, résumé, fusion)
ollama pull nomic-embed-text        # embeddings locaux
```

`qwen2.5:7b` est le défaut mesuré (cf. `eval/diagnose_local_llm.py`) : meilleure
extraction que `llama3.1:8b` à vitesse égale (résout le locuteur en sujet plutôt
que des pronoms qui fragmentent le graphe), 0 % de triplets malformés.

```python
from brainmem import Orchestrator, Config

# tout en local. Par défaut, recognize/compare/score_importance sont routés vers
# l'HEURISTIQUE (simples + très fréquents) -> run LoCoMo 3× plus rapide ET meilleur
# recall ; extract/summarize/merge restent sur qwen (qualité). Voir route_to_heuristic.
mem = Orchestrator(Config(embedder="ollama", llm="ollama"))

# hybride (doc 02 §2) : tâches simples/fréquentes en LOCAL, génératif en DISTANT
mem = Orchestrator(Config(llm="routed",          # extraction/recognition/scoring/compare -> Ollama
                          ollama_model="qwen2.5:7b",   # résumé/fusion -> Anthropic
                          anthropic_model="claude-haiku-4-5-20251001"))
```

Robustesse : si le serveur Ollama est injoignable, chaque appel **LLM** retombe
automatiquement sur l'heuristique déterministe — le système ne casse jamais.
L'**embedder** local, lui, échoue avec un message clair (démarrer Ollama) plutôt
que de basculer silencieusement : changer d'espace vectoriel en cours de route
corromprait l'index.
Autres modèles adaptés au M5 : `llama3.1:8b`, `mistral:7b`, `gemma2:9b` ;
embeddings : `nomic-embed-text`, `bge-m3`. MLX (`mlx-lm`) est une alternative au
LLM local si vous préférez l'inférence Apple native.

**Vitesse — pré-chauffe parallèle de l'extraction.** L'extraction de triplets est
le coût LLM dominant et c'est une fonction PURE du texte. `warm_extract_workers>1`
(ou `BRAINMEM_WARM_WORKERS`) extrait tous les tours d'avance, en parallèle, pour
remplir le cache ; l'ingestion ordre-dépendante reste séquentielle et **inchangée
bit à bit**. Mesuré : **1,92× plus rapide** (LoCoMo 6 sessions, 282 s → 147 s),
recall identique. Le gain exige un serveur Ollama concurrent — démarrer le service
avec `OLLAMA_NUM_PARALLEL>=workers` (par défaut `-np 1`, donc les requêtes se
sérialisent) :

```bash
launchctl setenv OLLAMA_NUM_PARALLEL 4 && brew services restart ollama   # macOS/brew
# puis : BRAINMEM_WARM_WORKERS=4 BRAINMEM_LLM=ollama … python eval/benchmark_locomo.py
```

## Tests & évaluation

```bash
pytest                                  # suite unitaire + intégration
python eval/benchmark_qa.py             # garde anti-régression (Stages 0-1)
python eval/benchmark_longitudinal.py   # critère central (Stage 2)

# avec de vrais fournisseurs locaux (Ollama) — variables d'environnement :
BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama python eval/benchmark_qa.py
BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama python eval/benchmark_longitudinal.py
```

Mesures avec embeddings/LLM locaux réels, éval reproductible (cache LLM ; cf. note
de validation dans `CLAUDE.md`) :
- **Stage 0 (récupération)** : le graphe est une augmentation LÉGÈRE du vecteur.
  HotpotQA bridge (dense fort, 0.95) : graphe = vecteur. MuSiQue (dur, vecteur 0.60) :
  `ppr 0.25` → **0.65 > vecteur** ; mais l'équipoids `ppr 1.0` → 0.45 (le PPR bruité
  noie le dense). Défaut : `ppr 0.25` (≥ vecteur partout). Caveat : N=10.
- **Stage 2 (longitudinal)** : direction tenue — le témoin se dégrade (doublons
  0→55 %), le bio contient (store 3→7, précision tenue).

### Vrais datasets multi-saut : HotpotQA & MuSiQue

Le benchmark QA charge HotpotQA ou MuSiQue à la volée via l'API « dataset viewer »
de HF (HTTP, aucune dépendance), en cache sous `eval/datasets/.cache/`. MuSiQue est
plus dur (20 paragraphes/question, 2-4 sauts) — plus de marge pour le graphe.

```bash
# HotpotQA, questions « bridge » (vrai multi-saut)
BRAINMEM_QA_DATASET=hotpot BRAINMEM_QA_SAMPLE=20 \
BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama \
BRAINMEM_LLM_CACHE=eval/datasets/.cache/hotpot_llm.jsonl \
python eval/benchmark_qa.py

# MuSiQue (plus dur) ; min_hops filtre les questions les plus profondes
BRAINMEM_QA_DATASET=musique BRAINMEM_QA_SAMPLE=20 BRAINMEM_QA_MIN_HOPS=3 \
BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama \
BRAINMEM_LLM_CACHE=eval/datasets/.cache/musique_llm.jsonl \
python eval/benchmark_qa.py
```

**Reproductibilité — `BRAINMEM_LLM_CACHE`.** L'extraction LLM de triplets varie
d'un run à l'autre (non-déterminisme GPU), ce qui bruite la mesure graphe-vs-vecteur.
Pointer un fichier `.jsonl` mémoïse chaque appel LLM : le graphe extrait devient
DÉTERMINISTE et les re-runs sont quasi instantanés. **Toujours l'activer pour
comparer.** Le premier passage est coûteux (une extraction LLM par passage —
commencez à `BRAINMEM_QA_SAMPLE=10`), les suivants lisent le cache.

**Diagnostic de fusion.** `python eval/diagnose_fusion.py` (mêmes variables d'env)
indexe UNE fois puis balaie les poids de fusion (vecteur seul / PPR seul / mélanges)
pour isoler la contribution de chaque source. Indispensable pour ne pas conclure
sur du bruit (cf. la note de validation `CLAUDE.md` : à poids égal, un PPR bruité
peut faire passer le système sous le vecteur pur).

> L'apport du graphe dépend de la QUALITÉ de l'extraction : avec `HeuristicLLM` sur
> de la prose Wikipedia, le graphe est creux et passe sous le vecteur ; il faut un
> vrai LLM. Et même là, sur petits échantillons, l'apport reste à variance élevée.

### Vrai benchmark longitudinal : LoCoMo (Stage 2)

LoCoMo = 10 conversations très longues multi-sessions DATÉES, avec des QA dont
l'« evidence » pointe les tours-réponse. On rejoue une conversation dans l'ordre
chronologique (1 tour = 1 écriture épisodique, l'écart inter-session réel pilote
l'horloge), on consolide après chaque session (le « sommeil »), et à chaque
session-jalon on mesure l'**evidence-recall@k** (bio vs témoin VectorRAG), la
taille du store (coût) et le taux de doublons — c'est le critère central Stage 2
(« s'améliore/tient avec l'usage pendant que le témoin se dégrade »).

```bash
# 1 conversation, 19 sessions, trajectoire complète ; cache LLM indispensable
BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama \
BRAINMEM_LLM_CACHE=eval/datasets/.cache/locomo_llm.jsonl \
BRAINMEM_LOCOMO_N=1 python eval/benchmark_locomo.py
```

Mesure NON INVASIVE (`read(mutate=False)`) : les requêtes d'évaluation ne
perturbent pas le système évalué. Équité stricte (même flux, même embedder, même
k, même scoreur, même cache). cat-5 (adversarial) exclue de l'entête. Unité de
réplication = la conversation (n≤10 → IC large, direction seulement). Premier run
≈ 1 h (remplit le cache) ; re-runs déterministes et rapides. Variables :
`BRAINMEM_LOCOMO_N`, `_CONV_IDS`, `_SESSIONS` (tronque les sessions tardives),
`_TOPK`, `_ABLATE_CONSOLIDATE` (colonne consolidation OFF).

## Architecture (carte du code)

```
src/brainmem/
├── models.py            # Episode, SemanticNode, Edge, MemoryVersion, Verdict
├── config.py            # seuils/poids/fournisseurs (tout est mesurable)
├── clock.py             # horloge injectable (dynamique temporelle testable)
├── encoding/
│   ├── embeddings.py    # HashingEmbedder (défaut) | SentenceTransformerEmbedder
│   ├── sparse_key.py    # séparation de motif (clé éparse)
│   └── surprise.py      # gating par la nouveauté (Stage 1)
├── llm.py               # HeuristicLLM (défaut) | AnthropicLLM
├── stores/
│   ├── episodic.py      # hippocampe : log append-only, archive réversible
│   ├── semantic.py      # néocortex : graphe (phrases/passages) + claims/gist
│   └── versions.py      # audit de reconsolidation (réversibilité)
├── retrieval/
│   ├── vector.py        # cosinus brute-force (FAISS/Qdrant branchables)
│   ├── ppr.py           # query-to-triple -> PPR (multi-saut, façon HippoRAG)
│   └── fuse.py          # fusion des scores multi-source
├── plasticity/
│   ├── hebbian.py       # renforcement co-récupération (Stage 1)
│   └── decay.py         # décroissance des forces (Stage 1)
├── reconsolidation/
│   └── edit.py          # fenêtre labile : éditer en place + versionner (Stage 1)
├── consolidation/
│   ├── prioritize.py    # rejeu priorisé (Stage 2)
│   ├── abstract.py      # épisode -> gist sémantique (Stage 2)
│   ├── forget.py        # oubli adaptatif réversible (Stage 2)
│   └── worker.py        # boucle « sommeil » offline (Stage 2)
├── baseline.py          # VectorRAG : le témoin
└── orchestrator.py      # API write/read + glue LLM
```

## Garanties non négociables (cf. `CLAUDE.md`)

- **Réversibilité** : l'oubli archive/compresse, ne supprime jamais dur ; la
  reconsolidation versionne avant d'éditer (état d'avant récupérable).
- **Deux niveaux conservés** : épisodes bruts ET gist — on n'écrase jamais le détail.
- **Garde-fous de reconsolidation toujours présents** : provenance, version
  incrémentée, seuil de confiance, mode repli `add_only`.
