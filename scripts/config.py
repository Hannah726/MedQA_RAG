"""Unified configuration for Chinese Medical QA pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


def _detect_base_dir() -> str:
    env_base = os.environ.get("MEDQA_BASE_DIR")
    if env_base:
        return env_base
    return os.getcwd()


BASE_DIR = _detect_base_dir()

SYSTEM_PROMPT = (
    "你是专业医疗助手。请基于给定证据，用3-5条要点简洁作答，并给出明确医学实体与阈值。"
    "若证据不足，回复：未检索到相关依据。"
)


@dataclass
class Config:
    base_dir: str = BASE_DIR

    # paths
    data_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data"))
    raw_train_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "train"))
    raw_val_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "val"))
    formatted_train_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "train_formatted"))
    formatted_val_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "val_formatted"))

    outputs_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "outputs"))
    models_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "outputs", "models"))
    eval_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "outputs", "evaluations"))
    vis_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "outputs", "visualizations"))
    log_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "logs"))
    cache_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "cache"))
    rag_index_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "rag_index"))

    run_name: Optional[str] = None

    # dataset quality
    min_question_length: int = 5
    max_question_length: int = 500
    min_answer_length: int = 10
    max_answer_length: int = 2000

    # model configs (modern defaults)
    model_configs: Dict[str, Dict] = field(default_factory=lambda: {
        "qwen2.5-7b-instruct": {
            "name": "Qwen/Qwen2.5-7B-Instruct",
            "batch_size": 1,
            "gradient_accumulation_steps": 16,
            "learning_rate": 1e-4,
            "max_seq_length": 2048,
        },
        "qwen3-8b": {
            "name": "Qwen/Qwen3-8B",
            "batch_size": 1,
            "gradient_accumulation_steps": 16,
            "learning_rate": 8e-5,
            "max_seq_length": 2048,
        },
    })
    active_model: str = "qwen2.5-7b-instruct"

    use_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    )

    num_epochs: int = 3
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    fp16: bool = True
    gradient_checkpointing: bool = True
    optim: str = "adamw_torch_fused"
    lr_scheduler_type: str = "cosine"

    eval_batch_size: int = 8
    eval_strategy: str = "steps"
    eval_steps: int = 1000
    save_steps: int = 1000
    save_total_limit: int = 2
    logging_steps: int = 20

    generation_max_new_tokens: int = 220
    generation_temperature: float = 0.2
    generation_top_p: float = 0.85
    generation_repetition_penalty: float = 1.05

    # retrieval
    embedding_model: str = "BAAI/bge-m3"
    top_k: int = 5
    chunk_size: int = 350
    chunk_overlap: int = 80
    preselect_bm25_topn: int = 100

    # evaluation
    num_eval_samples: int = 500

    run_dir: str = field(init=False)
    lora_output_dir: str = field(init=False)
    gen_defaults_path: str = field(init=False)

    def __post_init__(self):
        if not self.run_name:
            self.run_name = f"{self.active_model}_sft"
        self.run_dir = os.path.join(self.models_dir, self.run_name)
        self.lora_output_dir = os.path.join(self.run_dir, "lora")
        self.gen_defaults_path = os.path.join(self.run_dir, "gen_defaults.json")

        for path in [
            self.data_dir,
            self.outputs_dir,
            self.models_dir,
            self.eval_dir,
            self.vis_dir,
            self.log_dir,
            self.cache_dir,
            self.rag_index_dir,
            self.run_dir,
            self.lora_output_dir,
        ]:
            os.makedirs(path, exist_ok=True)

    @property
    def base_model(self) -> str:
        return self.model_configs[self.active_model]["name"]

    @property
    def batch_size(self) -> int:
        return self.model_configs[self.active_model]["batch_size"]

    @property
    def gradient_accumulation_steps(self) -> int:
        return self.model_configs[self.active_model]["gradient_accumulation_steps"]

    @property
    def learning_rate(self) -> float:
        return self.model_configs[self.active_model]["learning_rate"]

    @property
    def max_seq_length(self) -> int:
        return self.model_configs[self.active_model]["max_seq_length"]


config = Config()
