"""Run quick RAG ablation experiments on a fixed validation subset."""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config
from scripts.data_utils import load_raw_split
from scripts.evaluate import Evaluator


ABLATION_SETTINGS = [
    {"name": "strict_k1_rerank", "top_k": 1, "rag_prompt_mode": "strict", "use_reranker": True},
    {"name": "strict_k3_rerank", "top_k": 3, "rag_prompt_mode": "strict", "use_reranker": True},
    {"name": "strict_k5_rerank", "top_k": 5, "rag_prompt_mode": "strict", "use_reranker": True},
    {"name": "strict_k10_rerank", "top_k": 10, "rag_prompt_mode": "strict", "use_reranker": True},
    {"name": "evidence_k5_rerank", "top_k": 5, "rag_prompt_mode": "evidence_first", "use_reranker": True},
    {"name": "strict_k5_norerank", "top_k": 5, "rag_prompt_mode": "strict", "use_reranker": False},
]


def main(num_samples: int = 200, seed: int = 42):
    ds = load_raw_split("val")
    n = min(num_samples, len(ds))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), n, replace=False)
    samples = [ds[int(i)] for i in idx]

    evaluator = Evaluator()

    sft = evaluator.evaluate_mode("sft", samples)
    results: Dict[str, Dict] = {"sft": sft["metrics"]}
    sample_rows: List[Dict] = []

    rag_predictions: Dict[str, List[str]] = {}
    for setting in ABLATION_SETTINGS:
        config.top_k = setting["top_k"]
        config.rag_prompt_mode = setting["rag_prompt_mode"]
        config.use_reranker = setting["use_reranker"]
        evaluator.retriever = None
        run = evaluator.evaluate_mode("sft+rag", samples)
        results[setting["name"]] = run["metrics"]
        rag_predictions[setting["name"]] = run["predictions"]

    for row_id, sample in enumerate(samples):
        row = {
            "id": row_id,
            "question": sample.get("question", sample.get("instruction", "")),
            "reference": sample.get("answer", sample.get("output", "")),
            "sft_pred": sft["predictions"][row_id],
        }
        for setting in ABLATION_SETTINGS:
            row[setting["name"]] = rag_predictions[setting["name"]][row_id]
        sample_rows.append(row)

    summary_out = os.path.join(config.eval_dir, "rag_ablation_200.json")
    sample_out = os.path.join(config.eval_dir, "rag_ablation_200_samples.json")
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open(sample_out, "w", encoding="utf-8") as f:
        json.dump(sample_rows, f, ensure_ascii=False, indent=2)

    print(f"Saved RAG ablation summary to {summary_out}")
    print(f"Saved RAG ablation samples to {sample_out}")


if __name__ == "__main__":
    main()
