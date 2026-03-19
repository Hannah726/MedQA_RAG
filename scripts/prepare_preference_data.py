"""Prepare prompt/chosen/rejected preference data for DPO."""

from __future__ import annotations

import os
import sys
from typing import Dict, List

from datasets import Dataset, load_from_disk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import SYSTEM_PROMPT, config


def _build_prompt(question: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def build():
    ds = load_from_disk(config.formatted_train_dir)
    rows: List[Dict[str, str]] = []
    for ex in ds:
        question = str(ex.get("question", "")).strip()
        chosen = str(ex.get("chosen", ex.get("answer", ""))).strip()
        rejected = str(ex.get("rejected", "")).strip()
        if not question or not chosen:
            continue
        if not rejected:
            continue
        rows.append(
            {
                "prompt": _build_prompt(question),
                "chosen": chosen,
                "rejected": rejected,
            }
        )

    if not rows:
        raise RuntimeError(
            "No preference examples found. Add `chosen`/`rejected` fields to the formatted train split "
            "or prepare a dedicated preference dataset."
        )

    out_dir = os.path.join(config.preference_train_dir, "dpo")
    Dataset.from_list(rows).save_to_disk(out_dir)
    print(f"Saved preference training data to {out_dir}, rows={len(rows)}")


if __name__ == "__main__":
    build()
