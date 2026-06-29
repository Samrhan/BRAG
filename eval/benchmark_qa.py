"""Benchmark QA — garde anti-régression (doc 02 §10, Stages 0-1).

Compare le TÉMOIN (RAG vectoriel pur) au substrat graphe/PPR (l'Orchestrateur)
sur un corpus multi-saut. Métriques : Recall@k et F1.

Données jouets + HashingEmbedder => chiffres ILLUSTRATIFS. Brancher de vrais
datasets/embeddings pour la validation réelle du critère de succès.

    python eval/benchmark_qa.py
"""

from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from brainmem import Config, Orchestrator           # noqa: E402
from brainmem.baseline import VectorRAG             # noqa: E402
from brainmem.encoding.embeddings import get_embedder  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from datasets import toy                            # noqa: E402


def config_from_env() -> Config:
    """Permet de choisir les fournisseurs à l'exécution, p.ex. en local :
    ``BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama python eval/benchmark_qa.py``."""
    cfg = Config()
    cfg.embedder = os.environ.get("BRAINMEM_EMBEDDER", cfg.embedder)
    cfg.llm = os.environ.get("BRAINMEM_LLM", cfg.llm)
    cfg.ollama_model = os.environ.get("BRAINMEM_OLLAMA_MODEL", cfg.ollama_model)
    cfg.ollama_embed_model = os.environ.get("BRAINMEM_OLLAMA_EMBED", cfg.ollama_embed_model)
    cfg.ollama_host = os.environ.get("BRAINMEM_OLLAMA_HOST", cfg.ollama_host)
    cfg.llm_cache = os.environ.get("BRAINMEM_LLM_CACHE", cfg.llm_cache)
    cfg.warm_extract_workers = int(os.environ.get("BRAINMEM_WARM_WORKERS",
                                                  cfg.warm_extract_workers))
    _gate = os.environ.get("BRAINMEM_PPR_COGATE")        # surcharge SEULEMENT si présent
    if _gate is not None:                                # (sinon le défaut config tient)
        cfg.ppr_coretrieval_gate = _gate == "1"
    _ds = os.environ.get("BRAINMEM_DROP_STRENGTH")
    if _ds is not None:
        cfg.drop_strength_source = _ds == "1"
    route = os.environ.get("BRAINMEM_ROUTE_HEURISTIC")
    if route is not None:
        cfg.route_to_heuristic = tuple(t for t in route.split(",") if t)
    return cfg


def load_dataset() -> tuple[str, list[str], list[tuple[str, list[str]]]]:
    """Sélection du jeu via ``BRAINMEM_QA_DATASET`` (``toy`` | ``hotpot``).
    Pour HotpotQA : ``BRAINMEM_QA_SAMPLE=N`` questions (défaut 20)."""
    name = os.environ.get("BRAINMEM_QA_DATASET", "toy")
    if name == "toy":
        return "toy", list(toy.CORPUS), list(toy.QA)
    if name == "hotpot":
        n = int(os.environ.get("BRAINMEM_QA_SAMPLE", "20"))
        qtype = os.environ.get("BRAINMEM_QA_HOTPOT_TYPE", "bridge") or None
        from datasets import hotpot
        corpus, qa = hotpot.load(n_questions=n, qtype=qtype)
        return f"hotpot[{qtype or 'all'}, {len(qa)}q, {len(corpus)} passages]", corpus, qa
    if name == "musique":
        n = int(os.environ.get("BRAINMEM_QA_SAMPLE", "20"))
        hops = os.environ.get("BRAINMEM_QA_MIN_HOPS")
        from datasets import musique
        corpus, qa = musique.load(n_questions=n, min_hops=int(hops) if hops else None)
        return f"musique[{len(qa)}q, {len(corpus)} passages]", corpus, qa
    raise ValueError(f"BRAINMEM_QA_DATASET inconnu : {name!r} (toy|hotpot|musique)")


def _recall_f1(retrieved: list[str], gold: list[str]) -> tuple[float, float]:
    r = set(retrieved)
    g = set(gold)
    if not g:
        return 0.0, 0.0
    hit = len(r & g)
    recall = hit / len(g)
    precision = hit / len(r) if r else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return recall, f1


def evaluate(top_k: int = 5) -> dict:
    config = config_from_env()
    embedder = get_embedder(config)
    name, corpus, qa = load_dataset()

    baseline = VectorRAG(embedder)
    # gating désactivé pour le benchmark QA : on indexe le corpus tel quel des deux côtés
    orc = Orchestrator(config, embedder=embedder)
    for i, passage in enumerate(corpus):
        baseline.write(passage)
        # corpus statique : on saute la reconsolidation (1 compare LLM/triplet)
        orc.write(passage, use_gating=False, reconsolidate=False)
        if name != "toy" and (i + 1) % 25 == 0:
            print(f"  ...indexé {i + 1}/{len(corpus)} passages", flush=True)

    rows = []
    agg = {"baseline": [0.0, 0.0], "graph": [0.0, 0.0]}
    for question, gold in qa:
        b = baseline.read(question, top_k)
        g = [it.content for it in orc.read(question, top_k).items]
        br, bf = _recall_f1(b, gold)
        gr, gf = _recall_f1(g, gold)
        agg["baseline"][0] += br; agg["baseline"][1] += bf
        agg["graph"][0] += gr; agg["graph"][1] += gf
        rows.append((question, br, bf, gr, gf))

    n = len(qa)
    summary = {
        "baseline": {"recall@k": agg["baseline"][0] / n, "f1": agg["baseline"][1] / n},
        "graph": {"recall@k": agg["graph"][0] / n, "f1": agg["graph"][1] / n},
    }
    return {"rows": rows, "summary": summary, "top_k": top_k,
            "dataset": name, "n_questions": n}


def main() -> None:
    out = evaluate()
    print(f"\nBenchmark QA — {out['dataset']} — {out['n_questions']} questions "
          f"(top_k={out['top_k']}) — TÉMOIN vectoriel vs graphe/PPR\n")
    print(f"{'question':52} {'vec R':>6} {'vec F1':>7} {'gr R':>6} {'gr F1':>7}")
    for q, br, bf, gr, gf in out["rows"]:
        print(f"{q[:52]:52} {br:6.2f} {bf:7.2f} {gr:6.2f} {gf:7.2f}")
    s = out["summary"]
    print("\nMoyennes :")
    print(f"  témoin vectoriel : Recall@k={s['baseline']['recall@k']:.3f}  F1={s['baseline']['f1']:.3f}")
    print(f"  graphe/PPR       : Recall@k={s['graph']['recall@k']:.3f}  F1={s['graph']['f1']:.3f}")
    verdict = "OK" if s["graph"]["recall@k"] >= s["baseline"]["recall@k"] else "à creuser"
    print(f"\nCritère Stage 0 (graphe >= témoin sur multi-saut) : {verdict}")


if __name__ == "__main__":
    main()
