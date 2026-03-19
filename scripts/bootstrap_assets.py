"""Download recommended datasets and models for fast medical QA bootstrapping."""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk
from huggingface_hub import snapshot_download

from scripts.config import config


@dataclass(frozen=True)
class DatasetSpec:
    repo_id: str
    split: str = "train"
    subset: Optional[str] = None
    question_field: str = "question"
    answer_field: str = "answer"
    local_name: Optional[str] = None
    task: str = "sft"


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    local_dir: str


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "huatuo_sft": DatasetSpec(
        repo_id="FreedomIntelligence/HuatuoGPT-sft-data-v1",
        split="train",
        question_field="Question",
        answer_field="Complex_CoT",
        local_name="huatuo_sft",
        task="sft",
    ),
    "cmedqa2": DatasetSpec(
        repo_id="fzkuji/cMedQA2",
        split="train",
        subset="deduplicate_neg",
        question_field="question",
        answer_field="answer",
        local_name="cmedqa2",
        task="sft",
    ),
    "cmedqa_retrieval": DatasetSpec(
        repo_id="mteb/CmedqaRetrieval",
        split="corpus",
        question_field="text",
        answer_field="text",
        local_name="cmedqa_retrieval",
        task="retrieval",
    ),
    "ultra_medical_pref": DatasetSpec(
        repo_id="TsinghuaC3I/UltraMedical-Preference",
        split="train",
        question_field="prompt",
        answer_field="chosen",
        local_name="ultra_medical_pref",
        task="preference",
    ),
}


PROFILE_DATASETS: Dict[str, List[str]] = {
    "fast-medical": ["huatuo_sft", "cmedqa2"],
    "retrieval": ["cmedqa2", "cmedqa_retrieval"],
    "preference": ["ultra_medical_pref"],
    "full-medical": ["huatuo_sft", "cmedqa2", "cmedqa_retrieval", "ultra_medical_pref"],
}


MODEL_SPECS: Dict[str, ModelSpec] = {
    "generator": ModelSpec("Qwen/Qwen2.5-7B-Instruct", os.path.join(config.cache_dir, "models", "generator")),
    "embedding": ModelSpec("BAAI/bge-m3", os.path.join(config.cache_dir, "models", "embedding")),
    "reranker": ModelSpec("BAAI/bge-reranker-v2-m3", os.path.join(config.cache_dir, "models", "reranker")),
}


PROFILE_MODELS: Dict[str, List[str]] = {
    "fast-medical": ["generator", "embedding", "reranker"],
    "retrieval": ["embedding", "reranker"],
    "generation": ["generator"],
    "full-medical": ["generator", "embedding", "reranker"],
}


def _normalize_sft(ds: Dataset, spec: DatasetSpec) -> Dataset:
    def _map(example):
        if spec.repo_id == "FreedomIntelligence/HuatuoGPT-sft-data-v1":
            raw = example.get("data")
            if isinstance(raw, str):
                try:
                    raw = ast.literal_eval(raw)
                except Exception:
                    raw = [raw]
            if isinstance(raw, list) and len(raw) >= 2:
                question = str(raw[0]).replace("问：", "").strip()
                answer = str(raw[1]).replace("答：", "").strip()
            else:
                question, answer = "", ""
            return {
                "question": question,
                "answer": answer,
            }
        return {
            "question": str(example.get(spec.question_field, "")).strip(),
            "answer": str(example.get(spec.answer_field, "")).strip(),
        }

    mapped = ds.map(_map, remove_columns=ds.column_names)
    return mapped.filter(lambda x: bool(x["question"]) and bool(x["answer"]))


def _normalize_preference(ds: Dataset) -> Dataset:
    def _map(example):
        return {
            "question": str(example.get("prompt", example.get("question", ""))).strip(),
            "chosen": str(example.get("chosen", "")).strip(),
            "rejected": str(example.get("rejected", "")).strip(),
        }

    mapped = ds.map(_map, remove_columns=ds.column_names)
    return mapped.filter(lambda x: bool(x["question"]) and bool(x["chosen"]) and bool(x["rejected"]))


def _load_hf_dataset(spec: DatasetSpec) -> Dataset:
    return load_dataset(
        path=spec.repo_id,
        name=spec.subset,
        split=spec.split,
        cache_dir=config.hf_datasets_dir,
    )


def _save_dataset(ds: Dataset, path: str, overwrite: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        should_replace = overwrite
        if not should_replace:
            try:
                existing = load_from_disk(path)
                should_replace = len(existing) == 0 and len(ds) > 0
            except Exception:
                should_replace = True
        if not should_replace:
            return
        shutil.rmtree(path)
    ds.save_to_disk(path)


def _download_model(spec: ModelSpec) -> None:
    os.makedirs(spec.local_dir, exist_ok=True)
    snapshot_download(
        repo_id=spec.repo_id,
        local_dir=spec.local_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )


def _merge_sft_datasets(keys: Iterable[str], overwrite: bool) -> Dict[str, int]:
    parts: List[Dataset] = []
    counts: Dict[str, int] = {}
    for key in keys:
        spec = DATASET_SPECS[key]
        ds = _normalize_sft(_load_hf_dataset(spec), spec)
        counts[key] = len(ds)
        parts.append(ds)
        local_name = spec.local_name or key
        _save_dataset(ds, os.path.join(config.data_dir, "external", local_name), overwrite=overwrite)

    merged = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    merged = merged.shuffle(seed=42)
    split_idx = max(1, int(len(merged) * 0.98))
    train_ds = merged.select(range(split_idx))
    val_ds = merged.select(range(split_idx, len(merged))) if split_idx < len(merged) else merged.select(range(min(100, len(merged))))
    _save_dataset(train_ds, config.raw_train_dir, overwrite=overwrite)
    _save_dataset(val_ds, config.raw_val_dir, overwrite=overwrite)
    counts["merged_train"] = len(train_ds)
    counts["merged_val"] = len(val_ds)
    return counts


def _save_auxiliary_datasets(keys: Iterable[str], overwrite: bool) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for key in keys:
        spec = DATASET_SPECS[key]
        ds = _load_hf_dataset(spec)
        if spec.task == "preference":
            ds = _normalize_preference(ds)
            target = os.path.join(config.preference_train_dir, "dpo")
        else:
            target = os.path.join(config.data_dir, "external", spec.local_name or key)
        counts[key] = len(ds)
        _save_dataset(ds, target, overwrite=overwrite)
    return counts


def bootstrap(profile: str, include_models: bool, include_datasets: bool, overwrite: bool) -> Dict[str, object]:
    summary: Dict[str, object] = {"profile": profile, "datasets": {}, "models": []}

    if include_datasets:
        dataset_keys = PROFILE_DATASETS[profile]
        sft_keys = [k for k in dataset_keys if DATASET_SPECS[k].task == "sft"]
        aux_keys = [k for k in dataset_keys if DATASET_SPECS[k].task != "sft"]
        if sft_keys:
            summary["datasets"].update(_merge_sft_datasets(sft_keys, overwrite=overwrite))
        if aux_keys:
            summary["datasets"].update(_save_auxiliary_datasets(aux_keys, overwrite=overwrite))

    if include_models:
        for model_key in PROFILE_MODELS[profile]:
            spec = MODEL_SPECS[model_key]
            _download_model(spec)
            summary["models"].append({"name": model_key, "repo_id": spec.repo_id, "path": spec.local_dir})

    manifest_path = os.path.join(config.outputs_dir, "bootstrap_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Download recommended medical QA assets.")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_DATASETS.keys()),
        default="fast-medical",
        help="Asset profile to download.",
    )
    parser.add_argument("--skip-models", action="store_true", help="Only download datasets.")
    parser.add_argument("--skip-datasets", action="store_true", help="Only download models.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing local datasets generated by this script.",
    )
    args = parser.parse_args()

    summary = bootstrap(
        profile=args.profile,
        include_models=not args.skip_models,
        include_datasets=not args.skip_datasets,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
