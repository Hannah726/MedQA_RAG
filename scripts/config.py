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
    sft_train_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "train_sft"))
    sft_val_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "val_sft"))

    outputs_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "outputs"))
    models_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "outputs", "models"))
    eval_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "outputs", "evaluations"))
    vis_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "outputs", "visualizations"))
    log_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "logs"))
    cache_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "cache"))
    rag_index_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "rag_index"))
    retrieval_train_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "retrieval_train"))
    preference_train_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "data", "preference_train"))
    hf_datasets_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "cache", "hf_datasets"))
    generator_model_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "cache", "models", "generator"))
    embedding_model_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "cache", "models", "embedding"))
    reranker_model_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "cache", "models", "reranker"))

    run_name: Optional[str] = None

    # remote dataset bootstrap
    hf_dataset_id: Optional[str] = field(default_factory=lambda: os.environ.get("MEDQA_HF_DATASET"))
    hf_dataset_config: Optional[str] = field(default_factory=lambda: os.environ.get("MEDQA_HF_DATASET_CONFIG"))
    hf_train_split: str = field(default_factory=lambda: os.environ.get("MEDQA_HF_TRAIN_SPLIT", "train"))
    hf_val_split: str = field(default_factory=lambda: os.environ.get("MEDQA_HF_VAL_SPLIT", "validation"))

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
            "max_seq_length": 1024,
        },
        "qwen3-8b": {
            "name": "Qwen/Qwen3-8B",
            "batch_size": 1,
            "gradient_accumulation_steps": 16,
            "learning_rate": 8e-5,
            "max_seq_length": 1024,
        },
    })
    active_model: str = "qwen2.5-7b-instruct"

    use_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj"
    )

    num_epochs: int = 1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    fp16: bool = True
    gradient_checkpointing: bool = True
    optim: str = "adamw_torch_fused"
    lr_scheduler_type: str = "cosine"
    sft_max_train_samples: int = 50000
    sft_max_val_samples: int = 2000
    sft_min_answer_length: int = 120

    eval_batch_size: int = 4
    eval_strategy: str = "no"
    eval_steps: int = 10000
    save_steps: int = 5000
    save_total_limit: int = 2
    logging_steps: int = 20

    generation_max_new_tokens: int = 220
    generation_temperature: float = 0.2
    generation_top_p: float = 0.85
    generation_repetition_penalty: float = 1.05

    # retrieval
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    top_k: int = 5
    rag_prompt_mode: str = "strict"
    use_reranker: bool = True
    eval_tag: str = "default"
    chunk_size: int = 350
    chunk_overlap: int = 80
    preselect_bm25_topn: int = 100
    retrieval_negatives: int = 4
    retrieval_max_pairs: int = 60000
    retrieval_negative_pool_size: int = 256
    retrieval_batch_size: int = 16
    retrieval_max_length: int = 512
    retrieval_epochs: int = 1
    retrieval_learning_rate: float = 2e-5
    reranker_batch_size: int = 8
    reranker_epochs: int = 1
    reranker_max_length: int = 512
    reranker_learning_rate: float = 2e-5
    reranker_top_k: int = 20
    reranker_max_train_rows: int = 100000

    # preference optimization
    dpo_beta: float = 0.1
    dpo_num_epochs: int = 1
    dpo_learning_rate: float = 5e-6
    dpo_batch_size: int = 1
    dpo_gradient_accumulation_steps: int = 16
    dpo_max_prompt_length: int = 1024
    dpo_max_length: int = 1536

    # evaluation
    num_eval_samples: int = 1200

    run_dir: str = field(init=False)
    lora_output_dir: str = field(init=False)
    gen_defaults_path: str = field(init=False)
    retriever_output_dir: str = field(init=False)
    reranker_output_dir: str = field(init=False)
    dpo_output_dir: str = field(init=False)

    def __post_init__(self):
        if not self.run_name:
            self.run_name = f"{self.active_model}_sft"
        self.run_dir = os.path.join(self.models_dir, self.run_name)
        self.lora_output_dir = os.path.join(self.run_dir, "lora")
        self.gen_defaults_path = os.path.join(self.run_dir, "gen_defaults.json")
        self.retriever_output_dir = os.path.join(self.models_dir, "retriever")
        self.reranker_output_dir = os.path.join(self.models_dir, "reranker")
        self.dpo_output_dir = os.path.join(self.run_dir, "dpo")

        for path in [
            self.data_dir,
            self.outputs_dir,
            self.models_dir,
            self.eval_dir,
            self.vis_dir,
            self.log_dir,
            self.cache_dir,
            self.rag_index_dir,
            self.retrieval_train_dir,
            self.preference_train_dir,
            self.sft_train_dir,
            self.sft_val_dir,
            self.run_dir,
            self.lora_output_dir,
            self.retriever_output_dir,
            self.reranker_output_dir,
            self.dpo_output_dir,
        ]:
            os.makedirs(path, exist_ok=True)

    @property
    def base_model(self) -> str:
        if os.path.exists(os.path.join(self.generator_model_dir, "config.json")):
            return self.generator_model_dir
        return self.model_configs[self.active_model]["name"]

    @property
    def embedding_model_name_or_path(self) -> str:
        if os.path.exists(os.path.join(self.embedding_model_dir, "modules.json")):
            return self.embedding_model_dir
        return self.embedding_model

    @property
    def reranker_model_name_or_path(self) -> str:
        if os.path.exists(os.path.join(self.reranker_model_dir, "config.json")):
            return self.reranker_model_dir
        return self.reranker_model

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
