"""
Configuration for Medical Chatbot Training with RAG
"""
import os
from dataclasses import dataclass, field
from typing import Tuple

# Detect if we're on compute node or login node
if os.path.exists('/oceanstor/home/e1582377'):
    BASE_PATH = '/oceanstor/home/e1582377/4213'
else:
    BASE_PATH = '/home/svu/e1582377/4213'

@dataclass
class Config:
    base_dir: str = BASE_PATH
    data_dir: str = f"{BASE_PATH}/data"
    output_dir: str = f"{BASE_PATH}/outputs"
    log_dir: str = f"{BASE_PATH}/logs"
    cache_dir: str = f"{BASE_PATH}/cache"
    
    # ==================== Data Configuration ====================
    sample_size: int = 50000
    train_split: float = 0.9
    seed: int = 42
    
    # Data quality filters
    min_question_length: int = 5
    max_question_length: int = 500
    min_answer_length: int = 10
    max_answer_length: int = 2000
    
    # ==================== Model Selection ====================
    model_configs: dict = field(default_factory=lambda: {
        "qwen3-1.7b": {
            "name": "Qwen/Qwen3-1.7B",
            "batch_size": 4,
            "gradient_accumulation_steps": 4,
            "learning_rate": 2e-4,
            "max_seq_length": 1024
        }
    })
    
    # Current active model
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
    
    # ==================== LoRA Configuration ====================
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    
    # Target modules - attention + FFN layers
    lora_target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    )
    
    # ==================== Training Configuration ====================
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    # Training features
    fp16: bool = True
    gradient_checkpointing: bool = False
    optim: str = "adamw_torch_fused"
    lr_scheduler_type: str = "cosine"
    
    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001
    
    # Evaluation
    eval_batch_size: int = 8
    eval_strategy: str = "steps"
    eval_steps: int = 1000
    save_strategy: str = "steps"
    save_steps: int = 1000
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    
    # ==================== RAG Configuration ====================
    # Embedding model - compatible with torch 2.5.1
    # Using shibing624 instead of BAAI due to torch version compatibility
    embedding_model: str = "shibing624/text2vec-base-chinese"
    
    # Reranker disabled due to torch version compatibility
    use_reranker: bool = False
    
    # Retrieval parameters
    top_k: int = 5  # Final top-k results
    chunk_size: int = 512
    chunk_overlap: int = 50
    
    # Hybrid search weights (dense + sparse)
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    
    # ==================== Evaluation Configuration ====================
    num_eval_samples: int = 500
    
    # Metrics to compute
    compute_bertscore: bool = True
    compute_rouge: bool = True
    compute_bleu: bool = True
    compute_medical_entity_f1: bool = True
    
    # BERTScore model
    bertscore_model: str = "bert-base-chinese"
    
    # ==================== Inference Configuration ====================
    generation_max_new_tokens: int = 512
    generation_temperature: float = 0.7
    generation_top_p: float = 0.9
    generation_repetition_penalty: float = 1.1
    
    def __post_init__(self):
        """Create necessary directories"""
        for directory in [self.data_dir, self.output_dir, self.log_dir, self.cache_dir]:
            os.makedirs(directory, exist_ok=True)
        
        # Create subdirectories
        os.makedirs(os.path.join(self.output_dir, "models"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "evaluations"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "visualizations"), exist_ok=True)
    
    def get_model_output_path(self, model_name: str = None) -> str:
        """Get output path for specific model"""
        model_name = model_name or f"{self.active_model}_sft"
        return os.path.join(self.output_dir, "models", model_name)
    
    def get_eval_output_path(self, eval_name: str) -> str:
        """Get output path for evaluation results"""
        return os.path.join(self.output_dir, "evaluations", eval_name)

# Create global config instance
config = Config()

# Print config summary
if __name__ == "__main__":
    print("=" * 60)
    print("Medical Chatbot Configuration")
    print("=" * 60)
    print(f"Active Model: {config.active_model}")
    print(f"  - Model Name: {config.base_model}")
    print(f"  - Batch Size: {config.batch_size}")
    print(f"  - Grad Accum: {config.gradient_accumulation_steps}")
    print(f"  - Effective Batch: {config.batch_size * config.gradient_accumulation_steps}")
    print(f"  - Learning Rate: {config.learning_rate}")
    print(f"  - Max Seq Length: {config.max_seq_length}")
    print()
    print("LoRA Configuration:")
    print(f"  - Rank: {config.lora_r}")
    print(f"  - Alpha: {config.lora_alpha}")
    print(f"  - Target Modules: {len(config.lora_target_modules)} layers")
    print()
    print("RAG Configuration:")
    print(f"  - Embedding: {config.embedding_model}")
    print(f"  - Use Reranker: {config.use_reranker}")
    print(f"  - Top-K: {config.top_k}")
    print(f"  - Dense/Sparse Weights: {config.dense_weight}/{config.sparse_weight}")
    print()
    print("Evaluation:")
    print(f"  - Num Samples: {config.num_eval_samples}")
    print(f"  - BERTScore: {config.compute_bertscore}")
    print(f"  - ROUGE: {config.compute_rouge}")
    print(f"  - BLEU: {config.compute_bleu}")
    print(f"  - Medical Entity F1: {config.compute_medical_entity_f1}")
    print("=" * 60)