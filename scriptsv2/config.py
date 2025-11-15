"""
Configuration for Medical Chatbot Training with RAG — V2 (scriptsv2-ready)
- Fix RAG index path to data/rag_index_v2
- Align embedding model with the actually cached text2vec-base-chinese
- Disable merged weights (no LoRA merging)
- Tune generation parameters to reduce hallucinations
"""

import os
from dataclasses import dataclass, field
from typing import Tuple, Dict, Optional

# ---------------- Base path detection ----------------
if os.path.exists('/oceanstor/home/e1582377/4213'):
    BASE_PATH = '/oceanstor/home/e1582377/4213'
elif os.path.exists('/home/svu/e1582377/4213'):
    BASE_PATH = '/home/svu/e1582377/4213'
else:
    BASE_PATH = os.getcwd()

# ---------------- System prompt ----------------
system_prompt: str = (
    "你是专业医疗助手。用3-5条要点简洁作答，给出明确的医学实体与阈值。"
    "若材料不含答案，回复：未检索到相关依据。"
)

@dataclass
class Config:
    # =============== Project & IO directories ===============
    base_dir: str = BASE_PATH
    data_dir: str = field(default_factory=lambda: f"{BASE_PATH}/data")
    # Raw data
    raw_train_dir: str = field(default_factory=lambda: f"{BASE_PATH}/data/train")
    raw_val_dir: str   = field(default_factory=lambda: f"{BASE_PATH}/data/val")
    # Formatted data
    formatted_train_dir: str = field(default_factory=lambda: f"{BASE_PATH}/data/train_formatted_v2")
    formatted_val_dir: str   = field(default_factory=lambda: f"{BASE_PATH}/data/val_formatted_v2")

    outputs_dir: str = field(default_factory=lambda: f"{BASE_PATH}/outputs")
    models_dir: str  = field(default_factory=lambda: f"{BASE_PATH}/outputs/models")
    log_dir: str     = field(default_factory=lambda: f"{BASE_PATH}/logs")
    cache_dir: str   = field(default_factory=lambda: f"{BASE_PATH}/cache")

    kb_dir: str         = field(default_factory=lambda: f"{BASE_PATH}/kb")
    rag_index_dir: str  = field(default_factory=lambda: f"{BASE_PATH}/data/rag_index_v2")

    run_name: Optional[str] = None

    # =============== Data config ===============
    sample_size: int = 50000
    train_split: float = 0.9
    seed: int = 42

    min_question_length: int = 5
    max_question_length: int = 500
    min_answer_length: int = 10
    max_answer_length: int = 2000

    # =============== Model selection ===============
    model_configs: dict = field(default_factory=lambda: {
        "qwen3-1.7b": {
            "name": "Qwen/Qwen3-1.7B",
            "batch_size": 4,
            "gradient_accumulation_steps": 4,
            "learning_rate": 2e-4,
            "max_seq_length": 1024,
        },
        "qwen3-1.8b-instruct": {
            "name": "Qwen/Qwen3-1.8B-Instruct",
            "batch_size": 2,
            "gradient_accumulation_steps": 8,
            "learning_rate": 1e-4,
            "max_seq_length": 2048,
        },
    })

    active_model: str = "qwen3-1.7b"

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

    # =============== LoRA config ===============
    use_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    )

    # =============== Training config ===============
    num_epochs: int = 5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    fp16: bool = True
    gradient_checkpointing: bool = False
    optim: str = "adamw_torch_fused"·
    lr_scheduler_type: str = "cosine"

    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001

    # Eval/Save strategy
    eval_batch_size: int = 8
    eval_strategy: str = "steps"
    eval_steps: int = 2000
    save_strategy: str = "steps"
    save_steps: int = 2000
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    
    # Logging steps (required by train_sft_v2.py)
    logging_steps: int = 20

    # =============== Generation (inference) defaults ===============
    generation_max_new_tokens: int = 200
    generation_temperature: float = 0.15  # Lower to reduce hallucinations
    generation_top_p: float = 0.85        # Higher to increase diversity
    generation_repetition_penalty: float = 1.05  # Lower to avoid over-penalization

    # Aliases
    gen_max_new_tokens: int = field(init=False)
    gen_temperature: float = field(init=False)
    gen_top_p: float = field(init=False)
    gen_repetition_penalty: float = field(init=False)

    # =============== RAG config ===============
    # Align with the actually cached model
    embedding_model: str = "shibing624/text2vec-base-chinese"
    use_reranker: bool = False  # Explicitly disabled
    reranker_model: str = "BAAI/bge-reranker-base"  # Kept but not used

    window_size: int = 1
    dup_sim_threshold: float = 0.95
    embed_batch_size: int = 64

    # Retrieval parameters
    top_k: int = 5
    chunk_size: int = 350
    chunk_overlap: int = 80

    # BM25 + dense hybrid
    preselect_bm25_topn: int = 100
    final_top_k: int = 7
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    dense_weight: float = 0.7
    sparse_weight: float = 0.3

    # =============== Evaluation config ===============
    num_eval_samples: int = 500
    compute_bertscore: bool = True
    compute_rouge: bool = True
    compute_bleu: bool = True
    compute_medical_entity_f1: bool = True
    bertscore_model: str = "bert-base-chinese"

    # =============== Checkpoint directory structure ===============
    run_dir: str = field(init=False)
    lora_output_dir: str = field(init=False)
    merged_output_dir: str = field(init=False)
    gen_defaults_path: str = field(init=False)

    # Disable LoRA merging
    save_merged_weights: bool = False
    merge_dtype: str = "fp16"

    # =============== Initialization ===============
    def __post_init__(self):
        if not self.run_name:
            self.run_name = f"{self.active_model}_sft_v4"

        # Generation parameter aliases
        self.gen_max_new_tokens = self.generation_max_new_tokens
        self.gen_temperature = self.generation_temperature
        self.gen_top_p = self.generation_top_p
        self.gen_repetition_penalty = self.generation_repetition_penalty

        # Path derivations
        self.run_dir = os.path.join(self.models_dir, self.run_name)
        self.lora_output_dir = os.path.join(self.run_dir, "lora")
        self.merged_output_dir = os.path.join(self.run_dir, "merged")
        self.gen_defaults_path = os.path.join(self.run_dir, "gen_defaults.json")

        # Create required directories
        for d in [
            self.data_dir, self.models_dir, self.outputs_dir, self.log_dir, self.cache_dir,
            self.run_dir, self.lora_output_dir, self.merged_output_dir,
            self.kb_dir, self.rag_index_dir
        ]:
            os.makedirs(d, exist_ok=True)

    # =============== Convenience methods ===============
    def get_model_output_path(self, model_name: str = None) -> str:
        if model_name:
            path = os.path.join(self.models_dir, model_name)
            os.makedirs(path, exist_ok=True)
            return path
        return self.lora_output_dir

    def get_eval_output_path(self, eval_name: str) -> str:
        eval_dir = os.path.join(self.outputs_dir, "evaluations")
        os.makedirs(eval_dir, exist_ok=True)
        return os.path.join(eval_dir, eval_name)

    def dataset_paths(self) -> Dict[str, str]:
        return {
            "raw_train": self.raw_train_dir,
            "raw_val": self.raw_val_dir,
            "formatted_train": self.formatted_train_dir,
            "formatted_val": self.formatted_val_dir,
        }

    def sft_output_paths(self) -> Dict[str, str]:
        return {
            "run_dir": self.run_dir,
            "lora_dir": self.lora_output_dir,
            "merged_dir": self.merged_output_dir,
            "gen_defaults": self.gen_defaults_path,
        }

# Global instance
config = Config()

if __name__ == "__main__":
    print("=" * 60)
    print("Medical Chatbot Configuration - V2")
    print("=" * 60)
    print(f"Active Model: {config.active_model}")
    print(f"  - Model: {config.base_model}")
    print(f"  - Batch Size: {config.batch_size}")
    print(f"  - Grad Accum: {config.gradient_accumulation_steps}")
    print(f"  - Effective Batch: {config.batch_size * config.gradient_accumulation_steps}")
    print(f"  - LR: {config.learning_rate}")
    print(f"  - Max Seq: {config.max_seq_length}")
    print()
    print("LoRA:")
    print(f"  - 4bit: {config.use_4bit}")
    print(f"  - r/alpha/dropout: {config.lora_r}/{config.lora_alpha}/{config.lora_dropout}")
    print()
    print("Generation:")
    print(f"  - temp/top_p: {config.gen_temperature}/{config.gen_top_p}")
    print(f"  - max_tokens: {config.gen_max_new_tokens}")
    print(f"  - rep_penalty: {config.gen_repetition_penalty}")
    print()
    print("RAG:")
    print(f"  - Index: {config.rag_index_dir}")
    print(f"  - Embedding: {config.embedding_model}")
    print(f"  - Reranker: {config.use_reranker}")
    print(f"  - chunk/overlap: {config.chunk_size}/{config.chunk_overlap}")
    print(f"  - BM25_preN → Dense_topK: {config.preselect_bm25_topn} → {config.final_top_k}")
    print()
    print("Paths:")
    print(f"  - LoRA: {config.lora_output_dir}")
    print(f"  - Gen cfg: {config.gen_defaults_path}")
    print("=" * 60)
