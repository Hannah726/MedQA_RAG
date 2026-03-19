"""Evaluate retrieval quality for hybrid retriever."""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config
from scripts.data_utils import load_raw_split
from scripts.retriever import HybridRetriever


def _char_jaccard(a: str, b: str) -> float:
    sa, sb = set(a), set(b)
    if not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def evaluate(num_samples: int = 500, top_k: int = 5) -> Dict:
    retriever = HybridRetriever()
    retriever.load()

    ds = load_raw_split("val")
    if len(ds) > num_samples:
        idx = np.random.choice(len(ds), num_samples, replace=False)
        data = [ds[int(i)] for i in idx]
    else:
        data = list(ds)

    rel_scores, recall, mrr = [], [], []
    for ex in data:
        q = ex.get("question", ex.get("instruction", ""))
        ref = ex.get("answer", ex.get("output", ""))
        if not q or not ref:
            continue
        docs = retriever.retrieve(q, top_k=top_k)
        if not docs:
            rel_scores.append(0.0)
            recall.append(0.0)
            mrr.append(0.0)
            continue

        rels = [_char_jaccard(d["text"], ref) for d in docs]
        rel_scores.append(max(rels))
        relevant = [i for i, r in enumerate(rels, 1) if r > 0.1]
        recall.append(1.0 if relevant else 0.0)
        mrr.append(1.0 / relevant[0] if relevant else 0.0)

    return {
        "num_samples": len(rel_scores),
        "top_k": top_k,
        "avg_relevance": float(np.mean(rel_scores)) if rel_scores else 0.0,
        "recall_at_k": float(np.mean(recall)) if recall else 0.0,
        "mrr": float(np.mean(mrr)) if mrr else 0.0,
    }


def main():
    metrics = evaluate(num_samples=config.num_eval_samples, top_k=config.top_k)
    out = os.path.join(config.eval_dir, "retrieval_quality.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved retrieval report to {out}")


if __name__ == "__main__":
    main()
