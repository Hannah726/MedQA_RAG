"""Prepare unified train/validation datasets for training and retrieval."""

from __future__ import annotations

import re
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config, SYSTEM_PROMPT
from scripts.data_utils import ensure_raw_split, load_raw_split


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = re.sub(r"<[^>]+>", "", text)
    return text


def _is_valid(question: str, answer: str) -> bool:
    qlen, alen = len(question), len(answer)
    if qlen < config.min_question_length or qlen > config.max_question_length:
        return False
    if alen < config.min_answer_length or alen > config.max_answer_length:
        return False
    return True


def _format_record(example):
    question = _clean(example.get("question", example.get("instruction", "")))
    answer = _clean(example.get("answer", example.get("output", "")))

    if not _is_valid(question, answer):
        return {
            "question": question,
            "answer": answer,
            "messages": [],
            "text": "",
            "drop": True,
        }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n{answer}<|im_end|>"
    )
    return {
        "question": question,
        "answer": answer,
        "messages": messages,
        "text": text,
        "drop": False,
    }


def _process_split(src_dir: str, dst_dir: str) -> int:
    dataset = load_raw_split("train" if src_dir == config.raw_train_dir else "val")
    dataset = dataset.map(_format_record, desc=f"format {src_dir}")
    dataset = dataset.filter(lambda x: not x["drop"], desc=f"filter {src_dir}")
    dataset = dataset.remove_columns([c for c in dataset.column_names if c == "drop"])
    dataset.save_to_disk(dst_dir)
    return len(dataset)


def main():
    ensure_raw_split("train")
    ensure_raw_split("val")
    train_size = _process_split(config.raw_train_dir, config.formatted_train_dir)
    val_size = _process_split(config.raw_val_dir, config.formatted_val_dir)
    print(f"Prepared train={train_size}, val={val_size}")
    print(f"Saved train to {config.formatted_train_dir}")
    print(f"Saved val to {config.formatted_val_dir}")


if __name__ == "__main__":
    main()
