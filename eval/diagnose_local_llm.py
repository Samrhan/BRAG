"""Diagnostic — choix du modèle LLM local pour l'extraction (doc 02 §2, §10).

Compare plusieurs modèles Ollama sur `extract_triples` (la tâche dominante et la
plus sensible à la qualité du graphe) : vitesse/appel, densité de triplets, taux
de malformés, et un échantillon qualitatif. Le warm-up (chargement VRAM) est hors
chrono. Sert à justifier le défaut `Config.ollama_model`.

    python eval/diagnose_local_llm.py
    BRAINMEM_DIAG_MODELS="qwen2.5:7b,llama3.1:8b" BRAINMEM_DIAG_N=30 python eval/diagnose_local_llm.py

Résultat mesuré (conv-0, 24 tours) ayant fixé le défaut sur `qwen2.5:7b` :
    llama3.1:8b   2.41 s/appel  3.58 trip/tour  1.1% malformés
    qwen2.5:7b    2.11 s/appel  2.96 trip/tour  0.0% malformés  <- défaut
    qwen2.5:3b    0.33 s/appel  0.92 trip/tour 15.4% malformés
qwen résout le LOCUTEUR en sujet — (Caroline, went to, …) — là où llama colle des
pronoms — (I, went to, …) — qui fragmentent le graphe. Le 3b est trop faible pour
l'extraction (mais OK pour les tâches routées vers l'heuristique).
"""

from __future__ import annotations

import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from brainmem.llm import OllamaLLM        # noqa: E402
from datasets import locomo              # noqa: E402

MODELS = os.environ.get("BRAINMEM_DIAG_MODELS", "llama3.1:8b,qwen2.5:7b,qwen2.5:3b").split(",")
N = int(os.environ.get("BRAINMEM_DIAG_N", "24"))


def _wellformed(trs):
    return [t for t in trs if isinstance(t, (list, tuple)) and len(t) == 3
            and all(isinstance(x, str) and x.strip() for x in t)]


def _lines(n: int) -> list[str]:
    c = locomo.load_conversations(conv_ids=[0], max_sessions=4)[0]
    out = []
    for s in c["sessions"]:
        for t in s["turns"]:
            out.append(f"{t['speaker']}: {t['text']}")
    return out[:n]


def main() -> None:
    lines = _lines(N)
    print(f"Diagnostic LLM local — extract_triples sur {len(lines)} tours LoCoMo conv-0\n")
    print(f"{'modèle':16} {'s/appel':>8} {'trip/tour':>10} {'malformés':>10}")
    live = {}
    for m in MODELS:
        llm = OllamaLLM(model=m, timeout=120)
        try:
            llm.extract_triples(lines[0])           # warm-up hors chrono
        except Exception as e:
            print(f"{m:16} indisponible ({e})"); continue
        live[m] = llm
        t0 = time.perf_counter()
        n_raw = n_ok = 0
        for ln in lines:
            try:
                trs = llm.extract_triples(ln)
            except Exception:
                trs = []
            n_raw += len(trs); n_ok += len(_wellformed(trs))
        dt = time.perf_counter() - t0
        print(f"{m:16} {dt/len(lines):8.2f} {n_ok/len(lines):10.2f} "
              f"{100*(1-n_ok/max(n_raw,1)):9.1f}%")

    print("\n--- Échantillon qualitatif ---")
    idx = sorted({min(i, len(lines) - 1) for i in (2, 7, 13)})
    for ln in (lines[i] for i in idx):
        print(f"\nTOUR: {ln[:90]}")
        for m, llm in live.items():
            try:
                trs = _wellformed(llm.extract_triples(ln))
            except Exception:
                trs = []
            show = "; ".join("(" + ", ".join(t) + ")" for t in trs[:4]) or "—"
            print(f"  {m:14} {show[:120]}")


if __name__ == "__main__":
    main()
