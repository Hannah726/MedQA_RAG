"""Prepare a smaller high-quality subset for SFT."""

from __future__ import annotations

import os
import sys

from datasets import load_from_disk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config


def _score(example) -> float:
    question = str(example.get("question", "")).strip()
    answer = str(example.get("answer", "")).strip()
    q_len = len(question)
    a_len = len(answer)
    score = 0.0
    score += min(q_len, 160) * 0.2
    score += min(a_len, 600) * 1.0
    if "。" in answer:
        score += 20
    if "\n" in answer:
        score += 10
    return score


def _build_subset(src_dir: str, dst_dir: str, limit: int) -> int:
    ds = load_from_disk(src_dir)
    ds = ds.filter(lambda x: len(str(x.get("answer", "")).strip()) >= config.sft_min_answer_length)
    scored = ds.map(lambda x: {"quality_score": _score(x)}, desc=f"score {src_dir}")
    scored = scored.sort("quality_score", reverse=True)
    keep_n = min(limit, len(scored))
    subset = scored.select(range(keep_n)).remove_columns(["quality_score"])
    if os.path.exists(dst_dir):
        import shutil
        shutil.rmtree(dst_dir)
    subset.save_to_disk(dst_dir)
    return len(subset)


def main():
    if not os.path.exists(config.formatted_train_dir):
        raise FileNotFoundError(f"Formatted train dataset not found: {config.formatted_train_dir}")

    train_n = _build_subset(config.formatted_train_dir, config.sft_train_dir, config.sft_max_train_samples)
    val_n = _build_subset(config.formatted_val_dir, config.sft_val_dir, config.sft_max_val_samples)
    print(f"Prepared SFT subset train={train_n}, val={val_n}")
    print(f"Saved train subset to {config.sft_train_dir}")
    print(f"Saved val subset to {config.sft_val_dir}")


if __name__ == "__main__":
    main()
