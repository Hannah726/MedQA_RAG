"""Helpers for checking whether optional training artifacts actually exist."""

from __future__ import annotations

import os


def has_sentence_transformer(path: str) -> bool:
    return os.path.exists(os.path.join(path, "modules.json"))


def has_cross_encoder(path: str) -> bool:
    return os.path.exists(os.path.join(path, "config.json")) and (
        os.path.exists(os.path.join(path, "model.safetensors"))
        or os.path.exists(os.path.join(path, "pytorch_model.bin"))
    )


def has_adapter(path: str) -> bool:
    return os.path.exists(os.path.join(path, "adapter_config.json"))
