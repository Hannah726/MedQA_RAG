"""Build retrieval and reranker training pairs from formatted QA data."""

from __future__ import annotations

import os
import random
import sys
from typing import Dict, List, Tuple

import jieba
from datasets import Dataset, load_from_disk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config


def _tokenize(text: str) -> List[str]:
    return list(jieba.cut(text))


def _load_samples() -> List[Dict[str, str]]:
    ds = load_from_disk(config.formatted_train_dir)
    samples: List[Dict[str, str]] = []
    for ex in ds:
        question = str(ex.get("question", "")).strip()
        answer = str(ex.get("answer", "")).strip()
        if question and answer:
            samples.append({"question": question, "answer": answer})
    return samples


def _build_hard_negatives(samples: List[Dict[str, str]]) -> List[Tuple[int, List[int]]]:
    tokenized_answers = [_tokenize(sample["answer"]) for sample in samples]
    sample_count = len(samples)

    neighbors: List[Tuple[int, List[int]]] = []
    for idx in range(sample_count):
        candidate_pool_size = min(config.retrieval_negative_pool_size, sample_count - 1)
        candidate_ids = random.sample([i for i in range(sample_count) if i != idx], k=candidate_pool_size)
        anchor_tokens = tokenized_answers[idx]

        scored = []
        for cand_id in candidate_ids:
            cand_tokens = tokenized_answers[cand_id]
            overlap = len(set(anchor_tokens) & set(cand_tokens))
            union = len(set(anchor_tokens) | set(cand_tokens))
            score = overlap / union if union else 0.0
            scored.append((score, cand_id))

        scored.sort(key=lambda x: x[0], reverse=True)
        negatives = [cand_id for _, cand_id in scored[: config.retrieval_negatives]]
        neighbors.append((idx, negatives))

        if (idx + 1) % 5000 == 0:
            print(f"mined hard negatives for {idx + 1}/{sample_count} samples")
    return neighbors


def build():
    samples = _load_samples()
    if not samples:
        raise RuntimeError("No formatted training samples found. Run prepare stage first.")

    random.seed(42)
    random.shuffle(samples)
    if len(samples) > config.retrieval_max_pairs:
        samples = samples[: config.retrieval_max_pairs]

    neighbors = _build_hard_negatives(samples)

    pair_rows = []
    reranker_rows = []
    for idx, negative_ids in neighbors:
        sample = samples[idx]
        pair_rows.append(
            {
                "query": sample["question"],
                "positive": sample["answer"],
            }
        )
        reranker_rows.append(
            {
                "query": sample["question"],
                "document": sample["answer"],
                "label": 1.0,
            }
        )
        for neg_id in negative_ids:
            reranker_rows.append(
                {
                    "query": sample["question"],
                    "document": samples[neg_id]["answer"],
                    "label": 0.0,
                }
            )

    Dataset.from_list(pair_rows).save_to_disk(os.path.join(config.retrieval_train_dir, "dual_tower"))
    Dataset.from_list(reranker_rows).save_to_disk(os.path.join(config.retrieval_train_dir, "reranker"))
    print(
        "Saved retrieval training data to "
        f"{config.retrieval_train_dir} "
        f"(dual_tower={len(pair_rows)}, reranker={len(reranker_rows)})"
    )


if __name__ == "__main__":
    build()
