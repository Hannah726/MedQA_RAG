"""Dataset loading helpers for local disk and Hugging Face Hub."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset, load_dataset, load_from_disk

from scripts.config import config


def _raw_split_dir(split: str) -> str:
    if split == "train":
        return config.raw_train_dir
    if split == "val":
        return config.raw_val_dir
    raise ValueError(f"Unsupported split: {split}")


def _hf_split_name(split: str) -> str:
    if split == "train":
        return config.hf_train_split
    if split == "val":
        return config.hf_val_split
    raise ValueError(f"Unsupported split: {split}")


def ensure_raw_split(split: str) -> str:
    local_dir = _raw_split_dir(split)
    if os.path.exists(local_dir):
        return local_dir

    if not config.hf_dataset_id:
        raise FileNotFoundError(
            f"Dataset split not found at {local_dir}. "
            "Either place a datasets.load_from_disk split locally or set MEDQA_HF_DATASET."
        )

    remote_split = _hf_split_name(split)
    ds = load_dataset(
        path=config.hf_dataset_id,
        name=config.hf_dataset_config,
        split=remote_split,
        cache_dir=config.hf_datasets_dir,
    )
    os.makedirs(os.path.dirname(local_dir), exist_ok=True)
    ds.save_to_disk(local_dir)
    return local_dir


def load_raw_split(split: str) -> Dataset:
    return load_from_disk(ensure_raw_split(split))
