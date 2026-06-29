# Datasets d'évaluation

Les vrais benchmarks (MuSiQue, 2Wiki, HotpotQA, NarrativeQA, LoCoMo) se branchent
ici. Tant qu'ils ne sont pas téléchargés, `toy.py` fournit des stand-ins jouets,
déterministes et hors-ligne, pour faire tourner les harnais d'évaluation et les
tests de bout en bout.

- `toy.py` — petit corpus multi-saut + questions, et un générateur de scénario
  longitudinal (corpus croissant, doublons, faits qui évoluent/se contredisent).

> Les chiffres produits avec `toy.py` + `HashingEmbedder` sont ILLUSTRATIFS. La
> validation réelle des critères de succès passe par les vrais datasets et de
> vrais embeddings (`config.embedder="sentence-transformers"`).
