# Neurosciences de la mémoire : contexte conceptuel du projet

> But de ce document : donner à l'agent de code le modèle mental du système biologique
> qu'on imite, pour qu'il comprenne *pourquoi* chaque composant existe et ne le traite
> pas comme une fonctionnalité arbitraire. Chaque section décrit un mécanisme du cerveau,
> puis sa traduction en primitive logicielle dans notre système.
>
> Règle de lecture : le cerveau est une source d'inspiration, pas un cahier des charges.
> On copie le *principe*, jamais la biochimie. Quand un mécanisme biologique n'a pas
> d'équivalent logiciel utile, on l'ignore.

---

## 0. Le problème qu'on résout

Un RAG classique est un index figé : on découpe des documents, on les vectorise, on
récupère les k plus proches par similarité cosinus. Trois limites structurelles :

1. Aucune structure relationnelle (juste de la similarité de surface).
2. Aucune dynamique temporelle : la base ne se réorganise pas, ne s'améliore pas avec
   l'usage, et se dégrade quand le corpus grossit (plus de bruit, plus de collisions).
3. Aucune gestion de la contradiction : deux faits opposés coexistent, on empile les
   doublons.

Le cerveau ne fonctionne pas comme un index figé. C'est un système à deux vitesses qui
consolide, abstrait, renforce, réécrit et oublie en continu. Notre projet importe ces
dynamiques temporelles dans une couche mémoire de type RAG. C'est là qu'est l'innovation :
pas dans la récupération, mais dans la réorganisation active de la mémoire dans le temps.

---

## 1. L'engramme : comment un souvenir est physiquement stocké

### Biologie
Un souvenir n'est pas stocké dans un neurone ni dans une synapse isolée. Il est porté par
un motif d'activité réparti sur une population *éparse* de neurones (l'engramme). Les
travaux de Tonegawa (Liu et al., Nature 2012) l'ont prouvé : en réactivant
artificiellement la petite population de neurones active pendant l'apprentissage, on
déclenche le rappel du souvenir. Point crucial démontré ensuite : l'*index* (quels
neurones forment l'ensemble) est dissociable du *contenu/poids* (la force des synapses).
On peut avoir un engramme « silencieux » : l'ensemble de cellules existe mais les poids
synaptiques ne sont pas potentialisés.

### Traduction logicielle
- On sépare l'**index** (quelle mémoire, son identifiant, sa clé de récupération) de son
  **contenu et sa force** (un scalaire mutable, des liens vers d'autres mémoires).
- L'encodage est **épars et distribué** : une mémoire est une clé en haute dimension, pas
  une ligne dans une table relationnelle classique. L'éparsité donne une grande capacité
  et limite les interférences entre souvenirs proches.

---

## 2. Plasticité synaptique : la force d'un souvenir est mutable

### Biologie
Les synapses se renforcent (LTP, potentialisation) ou s'affaiblissent (LTD, dépression)
selon l'activité. Règle de Hebb : « des neurones qui s'activent ensemble se câblent
ensemble ». Forme temporelle précise : STDP (spike-timing-dependent plasticity), une
fenêtre de l'ordre de 10 à 20 ms détermine si le lien se renforce ou s'affaiblit selon
l'ordre des décharges. Hypothèse du *synaptic tagging and capture* : un événement faible
pose un « tag » temporaire, et un événement saillant proche dans le temps peut
rétroactivement consolider ce souvenir faible en partageant des protéines de plasticité.

### Traduction logicielle
- Chaque mémoire porte une **force** : un scalaire continu, qui décroît lentement avec le
  temps et se renforce à chaque récupération.
- **Renforcement hebbien** : quand deux mémoires sont récupérées ensemble, l'arête qui les
  relie se renforce. Le graphe s'auto-organise autour de ce qui est réellement utilisé.
- **Tagging** (optionnel, avancé) : un événement à forte saillance peut booster les
  mémoires co-encodées dans une fenêtre temporelle récente.

---

## 3. Deux systèmes complémentaires : rapide et lent (théorie CLS)

### Biologie
C'est la théorie la plus importante pour nous (McClelland, McNaughton & O'Reilly, 1995).
Le cerveau a besoin de deux systèmes parce qu'apprendre vite et apprendre en généralisant
sont contradictoires :
- **Hippocampe** (système rapide) : encode des épisodes spécifiques en un coup, codage
  épars, séparation des motifs, faibles interférences. C'est la mémoire d'aujourd'hui.
- **Néocortex** (système lent) : apprend lentement en entrelaçant beaucoup d'expériences,
  extrait la structure statistique et le savoir sémantique général.
- L'hippocampe sert d'**index rapide** et de **professeur** : il rejoue ses souvenirs vers
  le cortex, qui apprend lentement de ces rejeux.

Apprendre vite et séquentiellement dans un seul système provoque l'**interférence
catastrophique** (le nouveau écrase l'ancien). Les deux systèmes résolvent ça.

### Traduction logicielle
C'est l'ossature de notre architecture :
- **Store épisodique rapide** = hippocampe : journal append-only des interactions brutes,
  écriture immédiate, clé séparée par motif.
- **Store sémantique lent** = néocortex : graphe de connaissances + résumés sémantiques
  abstraits, construit lentement par le worker de consolidation.

---

## 4. Consolidation : déplacer ET transformer, pas copier

### Biologie
Les souvenirs migrent de l'hippocampe vers le cortex et, ce faisant, se *transforment*.
Ils deviennent plus génériques, schématiques, « gist » (l'essentiel sans le détail
contextuel). Débat scientifique (Standard Model vs Multiple Trace Theory vs Trace
Transformation Theory) mais consensus moderne : la consolidation est une **transformation
vers le schéma/sémantique**, pas une copie fidèle. Un épisode vécu mille fois devient un
savoir sémantique décontextualisé.

### Traduction logicielle
- Le worker de consolidation ne fait pas que recopier : il **abstrait** des grappes
  d'épisodes liés en résumés sémantiques durables (via le LLM).
- On garde **les deux niveaux** : épisodes bruts ET gist. Certaines requêtes ont besoin du
  détail épisodique, d'autres du résumé. La récupération choisit (conforme à la Trace
  Transformation Theory).

---

## 5. Sommeil, rejeu et priorisation

### Biologie
Pendant le repos et le sommeil lent, l'hippocampe émet des *sharp-wave ripples* et
**rejoue** des séquences d'activité de l'éveil, en version compressée et accélérée. Ce
rejeu stabilise les souvenirs et les transfère vers le cortex. Point clé : le rejeu est
**priorisé**, les expériences saillantes ou liées à une récompense sont rejouées en
priorité. C'est exactement ce qui a inspiré le *prioritized experience replay* en RL profond.

### Traduction logicielle
- Le **worker de consolidation « sommeil »** est un batch offline (cron, ou déclenché à
  l'inactivité) qui re-traite la mémoire.
- Il **priorise** : il ne re-traite pas tout uniformément, il sélectionne les épisodes à
  forte saillance, forte utilité, forte fréquence d'accès, ou forte surprise.

---

## 6. Récupération : séparation, complétion, et caractère reconstructif

### Biologie
- **Séparation des motifs** (gyrus denté) : à l'écriture, on orthogonalise les entrées
  similaires en codes distincts pour éviter qu'elles se confondent.
- **Complétion de motif** (CA3, réseau attracteur récurrent) : à la lecture, un indice
  partiel reconstruit le souvenir complet. C'est une mémoire adressable par le contenu.
- La récupération est **reconstructive et lossy** : le cerveau recompose, il ne lit pas un
  fichier. D'où les faux souvenirs.

### Traduction logicielle
- **Séparation à l'écriture** : pousser les nouvelles clés à l'écart des quasi-doublons
  existants pour limiter les interférences.
- **Complétion à la lecture** : récupération par similarité vectorielle + complétion
  adressable par contenu (couche Hopfield moderne ou nettoyage VSA, récupération en un pas
  qui corrige le bruit) + traversée de graphe / PageRank personnalisé pour l'associatif
  multi-saut (mécanisme validé par HippoRAG).

---

## 7. Reconsolidation : le rappel rend le souvenir modifiable

### Biologie
Mécanisme central et presque absent des systèmes IA actuels (Nader et al., 2000). Quand on
réactive un souvenir consolidé, il redevient temporairement **labile** (instable) et doit
être re-stocké. Pendant cette fenêtre, il peut être affaibli, renforcé, ou **mis à jour**
avec de nouvelles informations. C'est le mécanisme natif du cerveau pour *éditer* un
souvenir existant au lieu d'en créer un nouveau.

### Traduction logicielle
- Quand une mémoire est récupérée ET que le contexte courant la contredit ou l'étend, on
  ouvre une brève « fenêtre labile » et on **édite la mémoire en place** (fusion,
  correction, mise à jour de la confiance) au lieu d'empiler un doublon.
- Risque réel : propager des erreurs (faux souvenirs, comme le cerveau). Garde-fous
  obligatoires : provenance, versioning, seuil de confiance avant édition.

---

## 8. Oubli : un processus actif et adaptatif

### Biologie
L'oubli n'est pas une simple décroissance passive. C'est un processus **actif** (voie
Rac1/cofilin, modulée par la dopamine) qui remodèle les épines dendritiques. Fonction
computationnelle : réduire les interférences, éviter la surcharge, favoriser la
généralisation, jeter ce qui n'est plus utile. L'oubli est une fonctionnalité, pas un bug.

### Traduction logicielle
- L'oubli = **compression adaptative**. On décroît la force, on élague, on compresse vers
  le gist les épisodes à faible force, redondants, jamais récupérés.
- Modulé par la valeur/l'usage : ce qui sert reste, ce qui ne sert pas est compressé.
- **Réversible de préférence** : compresser vers un résumé ou archiver en cold tier plutôt
  que supprimer dur, pour ne pas perdre le souvenir rare mais critique.

---

## 9. Neuromodulation : qu'est-ce qui mérite d'être stocké

### Biologie
Boucle hippocampe-VTA (Lisman-Grace, 2005) : l'hippocampe détecte la **nouveauté**, signale
la VTA, qui libère de la **dopamine** dans l'hippocampe, ce qui renforce la plasticité pour
les informations nouvelles ou saillantes. L'acétylcholine bascule entre encodage et
récupération. L'amygdale tague les événements émotionnellement chargés pour une
consolidation plus forte. Bref : la nouveauté et la saillance **filtrent** ce qui entre en
mémoire à long terme.

### Traduction logicielle
- Un **signal de surprise/nouveauté/saillance** calculé à l'encodage **filtre l'écriture**
  et fixe la force initiale de la mémoire.
- Calcul simple pour démarrer : surprise = 1 − (similarité max à la mémoire existante), ou
  score d'importance fourni par le LLM, ou plus tard une mesure de type erreur de prédiction.

---

## 10. Taxonomie des mémoires (utile pour penser les niveaux)

- **Épisodique** : événements situés (« telle interaction, tel jour »). Notre store rapide.
- **Sémantique** : faits décontextualisés (« l'utilisateur préfère X »). Notre store lent.
- **Procédurale** : savoir-faire implicite. Hors scope du POC.
- **Mémoire de travail** : maintien actif court terme. C'est le contexte du LLM, géré hors
  de notre couche mémoire.

Point clé : les souvenirs épisodiques se **sémanticisent** avec le temps (un épisode répété
perd son contexte et devient un fait général). C'est exactement ce que le worker de
consolidation doit reproduire : transformer beaucoup d'interactions loggées en faits et
préférences durables.

---

## 11. Tableau de correspondance biologie → logiciel (référence rapide)

| Mécanisme biologique | Primitive logicielle | Stage |
|---|---|---|
| Engramme épars / index dissociable du contenu | Clé éparse + force mutable séparée | 1 |
| LTP/LTD, plasticité hebbienne | Force décroissante, renforcée à la récupération | 1 |
| Renforcement co-actif (fire together, wire together) | Renforcement des arêtes co-récupérées | 1 |
| Boucle hippocampe-VTA (nouveauté/dopamine) | Filtrage d'écriture par score de surprise | 1 |
| Reconsolidation | Édition en place au rappel + versioning | 1 |
| Systèmes complémentaires (CLS) | Store rapide épisodique + store lent sémantique | 0-2 |
| Séparation des motifs (gyrus denté) | Déduplication/orthogonalisation à l'écriture | 2 |
| Complétion de motif (CA3 attracteur) | Couche Hopfield moderne / nettoyage VSA / PPR | 0,3 |
| Consolidation systémique (transformation) | Worker offline d'abstraction épisode → sémantique | 2 |
| Rejeu priorisé (sharp-wave ripples) | Priorisation du worker (saillance × utilité × fréquence) | 2 |
| Oubli actif (Rac1, adaptatif) | Compression/élagage des traces faibles, réversible | 2 |
| Persistance auto-entretenue (CaMKII/PKMζ) | Boucle de rafraîchissement des mémoires à forte valeur | 2 |

---

## 12. Ce qu'on NE fait PAS (pièges à éviter)

- Pas de simulation moléculaire (CaMKII, PKMζ, biochimie). On prend le principe (rafraîchir
  les mémoires durables), pas la chimie.
- Pas de réseau spiking / neuromorphique pour le POC (outillage immature).
- Pas de Neural Turing Machine / DNC comme store (difficile à entraîner, passe mal à
  l'échelle, aucun historique en production).
- Pas de prétention à l'équivalence mécaniste. Les correspondances
  (LLM = néocortex, graphe + PPR = hippocampe) sont des métaphores de conception, pas des
  affirmations scientifiques.

---

## 13. Distinction du niveau de certitude (pour calibrer la confiance)

- **Établi scientifiquement** : codage épars de l'engramme, LTP/LTD/STDP, théorie CLS,
  rejeu et sharp-wave ripples, séparation/complétion de motif, reconsolidation, boucle de
  nouveauté hippocampe-VTA. On peut s'appuyer dessus sans réserve conceptuelle.
- **Hypothèses actives / débattues** : base moléculaire exacte de la persistance, quel
  modèle de consolidation systémique est correct, rôle computationnel précis du rejeu.
- **Spéculatif** : stockage structurel par les réseaux périneuronaux, toute correspondance
  un-pour-un entre une molécule et une primitive d'ingénierie.

La traduction neurosciences → IA est elle-même non prouvée à l'échelle pour la plupart de
nos briques dynamiques. Le renforcement hebbien, le rejeu priorisé et la consolidation ont
un historique en ML. La reconsolidation-édition, la consolidation filtrée par la surprise
et la mémoire à base de VSA sont largement non testées à l'échelle. C'est à la fois le
risque et l'opportunité du projet.