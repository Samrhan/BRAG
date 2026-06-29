"""Diagnostic LoCoMo : d'où vient (ou pas) la recall de `bio` ?

On ingère UNE conversation (avec consolidation), puis on évalue l'evidence-recall@5
à l'ÉTAT FINAL sous différentes sources de récupération (épisodes seuls / + gist /
+ PPR / défaut). But : comprendre pourquoi la consolidation n'aide pas — les
résumés aident-ils, sont-ils neutres, ou DÉPLACENT-ils l'evidence du top-5 ?

    BRAINMEM_EMBEDDER=ollama BRAINMEM_LLM=ollama \
    BRAINMEM_LLM_CACHE=eval/datasets/.cache/locomo_llm.jsonl \
    python eval/diagnose_locomo.py
"""

from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from brainmem import Orchestrator                  # noqa: E402
from brainmem.baseline import VectorRAG            # noqa: E402
from brainmem.clock import FakeClock               # noqa: E402
from brainmem.encoding.embeddings import get_embedder  # noqa: E402
from brainmem.models import NodeType               # noqa: E402
from benchmark_locomo import _mean, _score_bio, _score_tem, config_from_env  # noqa: E402
from datasets import locomo                        # noqa: E402

K = 5


def ingest(conv, config, embedder):
    sessions = conv["sessions"]
    clock = FakeClock(sessions[0]["epoch"])
    bio = Orchestrator(config, embedder=embedder, clock=clock)
    tem = VectorRAG(embedder)
    ep2dia, id2dia = {}, {}
    prev = sessions[0]["epoch"]
    for si, s in enumerate(sessions):
        clock.advance(max(0.0, s["epoch"] - prev)); prev = s["epoch"]
        for t in s["turns"]:
            raw = t["text"]
            content = f"[{s['date_time']}] {t['speaker']}: {raw}"
            cid = tem.write(raw); id2dia.setdefault(cid, set()).add(t["dia_id"])
            wr = bio.write(content, source_refs=[t["dia_id"]],
                           use_gating=True, reconsolidate=True, embed_text=raw)
            tgt = wr.episode_id if wr.written else wr.merged_into
            if tgt:
                ep2dia.setdefault(tgt, set()).add(t["dia_id"])
            clock.advance(5)
        bio.consolidate()
        print(f"  ..ingest session {s['session']}/{len(sessions)}", flush=True)
    return bio, tem, ep2dia, id2dia


def _fmt_cat(cat: dict) -> str:
    return " ".join(f"c{k}:{_mean(v):.2f}" for k, v in sorted(cat.items()))


def main() -> None:
    # RE-TUNE des poids de fusion sous le barème HONNÊTE (best). Question : une config
    # honnête rend-elle `bio` compétitif avec le témoin vectoriel nu ? Ingestion UNE
    # fois ; on balaie les poids au READ (le graphe ne change pas). Forcer le barème
    # symétrique quel que soit l'env.
    os.environ["BRAINMEM_LOCOMO_GIST_CREDIT"] = "best"
    import benchmark_locomo as B
    B._GIST_CREDIT = "best"

    cfg = config_from_env()
    emb = get_embedder(cfg)
    conv = locomo.load_conversations(n=1)[0]
    bio, tem, ep2dia, id2dia = ingest(conv, cfg, emb)
    qa = conv["qa"]
    qcache: dict = {}
    nsum = len(bio.semantic.semantic_nodes(NodeType.SUMMARY))
    print(f"\nconv {conv['id']} | {len(qa)} questions | barème=best | "
          f"bio.active={len(bio.episodic.active())} | résumés={nsum}")

    # --- témoin (référence) : recall + par catégorie ---
    tcat: dict = {}
    trec = []
    for q in qa:
        r = _score_tem(tem, q, K, id2dia)[0]
        trec.append(r); tcat.setdefault(q["cat"], []).append(r)
    print(f"\nTÉMOIN (RAG vectoriel nu)  recall@5 = {_mean(trec):.3f}   [{_fmt_cat(tcat)}]")
    print("[cat 1=multihop 2=temporel 3=opendom 4=single]\n")

    # --- balayage honnête des sources de fusion du bio ---
    bio.config.retrieve_summaries = True
    CONFIGS = [
        ("épisodes seuls (v1)",            {"vector": 1.0, "summary": 0.0, "ppr": 0.0,  "strength": 0.0}),
        ("épisodes + strength",            {"vector": 1.0, "summary": 0.0, "ppr": 0.0,  "strength": 0.2}),
        ("épisodes + ppr .25",             {"vector": 1.0, "summary": 0.0, "ppr": 0.25, "strength": 0.0}),
        ("épisodes + ppr .5",              {"vector": 1.0, "summary": 0.0, "ppr": 0.5,  "strength": 0.0}),
        ("épisodes + ppr + strength",      {"vector": 1.0, "summary": 0.0, "ppr": 0.25, "strength": 0.2}),
        ("+ gist w=1",                     {"vector": 1.0, "summary": 1.0, "ppr": 0.25, "strength": 0.2}),
        ("+ gist w=2 (ancien défaut)",     {"vector": 1.0, "summary": 2.0, "ppr": 0.25, "strength": 0.2}),
        ("+ gist w=0.5",                   {"vector": 1.0, "summary": 0.5, "ppr": 0.25, "strength": 0.2}),
        ("gist seul",                      {"vector": 0.0, "summary": 1.0, "ppr": 0.0,  "strength": 0.0}),
    ]
    print(f"{'bio — fusion':30} {'recall':>6} {'prec':>6}   par catégorie")
    best = (None, -1.0)
    for name, w in CONFIGS:
        bio.config.fuse_weights = w
        recs, precs, cat = [], [], {}
        for q in qa:
            rb, _hb, pb = _score_bio(bio, q, K, ep2dia, qcache)
            recs.append(rb); precs.append(pb); cat.setdefault(q["cat"], []).append(rb)
        r = _mean(recs)
        flag = "  <- TÉMOIN" if abs(r - _mean(trec)) < 1e-9 else ""
        print(f"{name:30} {r:6.3f} {_mean(precs):6.3f}   {_fmt_cat(cat)}{flag}")
        if r > best[1]:
            best = (name, r)
    delta = best[1] - _mean(trec)
    print(f"\nMEILLEURE config bio honnête : {best[0]} -> {best[1]:.3f}  "
          f"(témoin {_mean(trec):.3f} ; écart {delta:+.3f})")
    print("VERDICT :", "bio >= témoin -> récup récupérable" if delta >= -1e-9
          else "bio < témoin sous TOUTE config -> le retrieval bio ne bat pas le RAG nu")


if __name__ == "__main__":
    main()
