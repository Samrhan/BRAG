"""Données jouets, déterministes et hors-ligne, pour les harnais d'évaluation.

À remplacer par MuSiQue / 2Wiki / LoCoMo quand ils sont disponibles. Voir
``README.md`` de ce dossier.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# --- Corpus multi-saut + QA (garde anti-régression, Stages 0-1) --------------
CORPUS: list[str] = [
    "Marie Curie was born in Warsaw.",
    "Warsaw is the capital of Poland.",
    "Poland is located in Europe.",
    "Marie Curie discovered radium.",
    "Radium is a radioactive element.",
    "Pierre Curie was the husband of Marie Curie.",
    "The Eiffel Tower is located in Paris.",
    "Paris is the capital of France.",
    "France is located in Europe.",
    "Ada Lovelace wrote the first algorithm.",
    "Ada Lovelace was the daughter of Lord Byron.",
    "Lord Byron was a poet.",
]

# (question, liste de passages-or attendus dans le top-k)
QA: list[tuple[str, list[str]]] = [
    ("In which country was Marie Curie born?",
     ["Marie Curie was born in Warsaw.", "Warsaw is the capital of Poland."]),
    ("On which continent is the city where Marie Curie was born?",
     ["Warsaw is the capital of Poland.", "Poland is located in Europe."]),
    ("Who was the father of the writer of the first algorithm?",
     ["Ada Lovelace wrote the first algorithm.",
      "Ada Lovelace was the daughter of Lord Byron."]),
    ("In which country is the Eiffel Tower?",
     ["The Eiffel Tower is located in Paris.", "Paris is the capital of France."]),
]


# --- Scénario longitudinal (le vrai test, Stage 2) ---------------------------
@dataclass
class Round:
    label: str
    adds: list[str] = field(default_factory=list)
    queries: list[tuple[str, str]] = field(default_factory=list)  # (question, gold substring)


def longitudinal_scenario() -> list[Round]:
    """Flux temporel : le corpus grossit, avec des doublons (bruit) et un fait
    qui ÉVOLUE (contradiction). Un RAG figé empile tout et se dégrade ; le système
    bio-inspiré filtre, met à jour, consolide.

    Le gold de la question « lead » est DISCRIMINANT : ``alice`` avant le
    basculement (t0/t1), ``bob`` après (t2/t3). Ainsi la métrique récompense un
    système qui a reconsolidé le fait vers sa valeur courante et pénalise celui
    qui reste sur la valeur périmée.
    """
    q_curie = ("Where was Marie Curie born?", "warsaw")
    q_lead = "Who is the lead of the Apollo project?"
    return [
        Round(
            "t0 base",
            adds=[
                "Marie Curie was born in Warsaw.",
                "Alice is the lead of the Apollo project.",
                "The Apollo project builds rockets.",
            ],
            queries=[q_curie, (q_lead, "alice")],
        ),
        Round(
            "t1 noise (near-duplicates)",
            adds=[
                "Marie Curie was born in Warsaw, Poland.",   # quasi-doublon
                "Marie Curie, the scientist, was born in Warsaw.",  # quasi-doublon
                "The Apollo project is about rockets.",       # quasi-doublon
            ],
            queries=[q_curie, (q_lead, "alice")],
        ),
        Round(
            "t2 evolving fact (contradiction)",
            adds=[
                "Bob is the lead of the Apollo project.",     # remplace Alice
                "Rockets use a lot of fuel.",
            ],
            queries=[q_curie, (q_lead, "bob")],              # la vérité courante = Bob
        ),
        Round(
            "t3 more noise",
            adds=[
                "Marie Curie was born in the city of Warsaw.",  # quasi-doublon
                "Bob now leads the Apollo project.",             # renforce Bob
                "Fuel is expensive.",
            ],
            queries=[q_curie, (q_lead, "bob")],
        ),
    ]
