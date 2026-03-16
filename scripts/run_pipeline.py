"""Unified end-to-end pipeline runner."""

from __future__ import annotations

import argparse
import subprocess
import sys


STAGE_TO_SCRIPT = {
    "prepare": "scripts/prepare_dataset.py",
    "build_rag": "scripts/build_rag.py",
    "train": "scripts/train_sft.py",
    "eval": "scripts/evaluate.py",
    "eval_retrieval": "scripts/evaluate_retrieval.py",
}


def run(script_path: str):
    cmd = [sys.executable, script_path]
    print(f"\n[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Medical QA pipeline")
    parser.add_argument(
        "--stage",
        choices=["prepare", "build_rag", "train", "eval", "eval_retrieval", "all"],
        required=True,
    )
    args = parser.parse_args()

    if args.stage == "all":
        ordered = ["prepare", "build_rag", "train", "eval", "eval_retrieval"]
        for stage in ordered:
            run(STAGE_TO_SCRIPT[stage])
    else:
        run(STAGE_TO_SCRIPT[args.stage])


if __name__ == "__main__":
    main()
