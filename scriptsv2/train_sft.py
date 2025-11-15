# train_sft_v2.py
"""
SFT training (assistant-only loss masking + Qwen chat template)
- Prefer to re-render chat from the `messages` column (strictly consistent with inference);
- If there is no `messages`, parse the <|im_start|>assistant segment in `text` for masking;
- Only compute loss on the answer span to avoid "copying the question/boilerplate" and improve key-point hit rate.
"""
import os
import json
from typing import Dict, List, Tuple, Optional

import torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    Trainer, TrainingArguments
)
from transformers import DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from config import config

# ---------------- Utils ----------------
def _amp_capabilities():
    has_cuda = torch.cuda.is_available()
    is_ampere_plus = False
    if has_cuda:
        major, _ = torch.cuda.get_device_capability(0)
        is_ampere_plus = major >= 8  # Ampere/ADA/Hopper
    return has_cuda, is_ampere_plus

def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok

def load_model():
    model_kwargs = dict(trust_remote_code=True, torch_dtype=torch.float16 if config.fp16 else "auto")
    if getattr(config, "use_4bit", True):
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
        )
        model_kwargs["quantization_config"] = bnb

    model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)

    if getattr(config, "use_4bit", True):
        model = prepare_model_for_kbit_training(model)

    if getattr(config, "gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        # Disabling KV cache during training is more stable
        if hasattr(model, "config"):
            model.config.use_cache = False

    lora = LoraConfig(
        r=getattr(config, "lora_r", 16),
        lora_alpha=getattr(config, "lora_alpha", 32),
        lora_dropout=getattr(config, "lora_dropout", 0.05),
        target_modules=list(getattr(config, "lora_target_modules", ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"))),
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model

def _render_text_from_messages(tokenizer, messages: List[Dict[str,str]], add_generation_prompt: bool=False) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    # fallback
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)

def _answer_start_char_from_messages(tokenizer, messages: List[Dict[str,str]]) -> Tuple[str, int]:
    # render with assistant content present
    text = _render_text_from_messages(tokenizer, messages, add_generation_prompt=False)
    # find the last assistant block and compute start of its content
    marker = "<|im_start|>assistant"
    pos = text.rfind(marker)
    if pos < 0:
        # fallback: assume last message is assistant
        content = messages[-1]["content"]
        pos = text.rfind(content)
        return text, (pos if pos >= 0 else max(0, len(text) - len(content)))
    # start of answer = newline right after the marker
    nl = text.find("\n", pos)
    ans_start = (nl + 1) if nl != -1 else pos
    return text, ans_start

def _answer_start_char_from_text(text: str) -> int:
    marker = "<|im_start|>assistant"
    pos = text.rfind(marker)
    if pos < 0:
        # fallback: assume everything is answer (safety net, not recommended to rely on long term)
        return 0
    nl = text.find("\n", pos)
    return (nl + 1) if nl != -1 else pos

def _tokenize_with_labels(tokenizer, text: str, answer_start_char: int, max_len: int):
    enc = tokenizer(text, max_length=max_len, truncation=True, padding=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    labels = input_ids.copy()
    # mask all tokens before the assistant span
    for i, (s, e) in enumerate(offsets):
        if e <= answer_start_char:
            labels[i] = -100
        else:
            break
    enc.pop("offset_mapping", None)
    enc["labels"] = labels
    return enc

def make_dataset(tokenizer, split_dir: str):
    ds = load_from_disk(split_dir)
    cols = ["input_ids", "attention_mask", "labels"]
    def _proc(ex):
        if "messages" in ex and isinstance(ex["messages"], list):
            text, ans_start = _answer_start_char_from_messages(tokenizer, ex["messages"])
        else:
            text = ex["text"]
            ans_start = _answer_start_char_from_text(text)
        return _tokenize_with_labels(tokenizer, text, ans_start, getattr(config, "max_seq_length", 2048))
    ds2 = ds.map(_proc, remove_columns=[c for c in ds.column_names if c not in cols], desc=f"Tokenizing {split_dir}", batched=False)
    return ds2

def train(dataset_root: Optional[str]=None, output_dir: Optional[str]=None):
    # More stable TF32 settings (recommended by NVIDIA)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    print("\n" + "="*70)
    print("SFT Training V2 - Assistant-Only Loss Masking")
    print("="*70)
    
    print(f"\nLoading model: {config.base_model}")
    tokenizer = load_tokenizer()
    model = load_model()

    data_root = dataset_root or config.data_dir
    train_dir = getattr(config, "formatted_train_dir", os.path.join(data_root, "train_formatted_v2"))
    val_dir = getattr(config, "formatted_val_dir",   os.path.join(data_root, "val_formatted_v2"))

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Formatted data not found: {train_dir}")

    print(f"\nLoading and tokenizing datasets...")
    print(f"  Train data: {train_dir}")
    print(f"  Val data:   {val_dir}")
    
    train_ds = make_dataset(tokenizer, train_dir)
    val_ds = make_dataset(tokenizer, val_dir) if os.path.exists(val_dir) else None

    print(f"\nDataset loaded:")
    print(f"  Train samples: {len(train_ds)}")
    print(f"  Val samples:   {len(val_ds) if val_ds else 0}")

    # Always take output dir from config (makes later inference/RAG integration easier)
    out_dir = output_dir or config.lora_output_dir
    os.makedirs(out_dir, exist_ok=True)

    has_cuda, is_ampere_plus = _amp_capabilities()
    use_bf16 = has_cuda and is_ampere_plus
    use_fp16 = has_cuda and (not is_ampere_plus) and bool(getattr(config, "fp16", True))

    print(f"\nTraining configuration:")
    print(f"  Output dir: {out_dir}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"  Effective batch: {config.batch_size * config.gradient_accumulation_steps}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  FP16: {use_fp16}, BF16: {use_bf16}")

    # More stable when using multiple GPUs
    ddp_kwargs = {}
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            ddp_kwargs["ddp_find_unused_parameters"] = False
    except Exception:
        pass

    args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=getattr(config, "batch_size", 2),
        gradient_accumulation_steps=getattr(config, "gradient_accumulation_steps", 8),
        learning_rate=getattr(config, "learning_rate", 1e-4),
        weight_decay=getattr(config, "weight_decay", 0.1),
        num_train_epochs=getattr(config, "num_epochs", 2),
        lr_scheduler_type=getattr(config, "lr_scheduler_type", "cosine"),
        warmup_ratio=getattr(config, "warmup_ratio", 0.03),
        logging_steps=getattr(config, "logging_steps", 20),
        save_steps=getattr(config, "save_steps", 2000),
        save_total_limit=getattr(config, "save_total_limit", 2),
        eval_strategy=getattr(config, "eval_strategy", "steps"),
        eval_steps=getattr(config, "eval_steps", 2000),
        per_device_eval_batch_size=getattr(config, "eval_batch_size", 8),
        load_best_model_at_end=getattr(config, "load_best_model_at_end", False),
        metric_for_best_model=getattr(config, "metric_for_best_model", "eval_loss"),
        fp16=use_fp16,
        bf16=use_bf16,
        remove_unused_columns=False,
        report_to=[],  # disable WandB etc.
        optim=getattr(config, "optim", "adamw_torch_fused"),
        **ddp_kwargs,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer,
            pad_to_multiple_of=8,
            padding=True,
            label_pad_token_id=-100
        )
    )

    print("\n" + "="*70)
    print("Starting training...")
    print("="*70 + "\n")
    
    train_result = trainer.train()
    
    print("\n" + "="*70)
    print("Saving model...")
    print("="*70)
    
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    
    # Save and log train metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    
    # Final evaluation
    if val_ds is not None:
        print("\nFinal evaluation...")
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)
        
        print("\nFinal metrics:")
        for key, value in eval_metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

    # Generate default generation config for inference to read
    gen_cfg = {
        "temperature": getattr(config, "gen_temperature", 0.2),
        "top_p": getattr(config, "gen_top_p", 0.7),
        "max_new_tokens": getattr(config, "gen_max_new_tokens", 200),
        "repetition_penalty": getattr(config, "gen_repetition_penalty", 1.05),
        "system_prompt": getattr(
            config,
            "system_prompt",
            "Answer in 3–5 bullet points; if nothing relevant is found, say that no supporting evidence was retrieved."
        ),
    }
    with open(config.gen_defaults_path, "w", encoding="utf-8") as f:
        json.dump(gen_cfg, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] LoRA saved to: {out_dir}")
    print(f"[OK] Gen defaults  : {config.gen_defaults_path}")
    print("\n" + "="*70)
    print("Training complete!")
    print("="*70 + "\n")
    
    return out_dir

if __name__ == "__main__":
    train()
