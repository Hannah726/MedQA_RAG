"""SFT training with assistant-only loss masking."""

from __future__ import annotations

import json
import importlib.metadata
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import SYSTEM_PROMPT, config


def _amp_capabilities() -> Tuple[bool, bool]:
    has_cuda = torch.cuda.is_available()
    is_ampere_plus = False
    if has_cuda:
        major, _ = torch.cuda.get_device_capability(0)
        is_ampere_plus = major >= 8
    return has_cuda, is_ampere_plus


def load_tokenizer():
    print(f"Loading tokenizer from: {config.base_model}")
    tok = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_model():
    print(f"Loading base model from: {config.base_model}")
    model_kwargs = {"trust_remote_code": True, "torch_dtype": torch.float16 if config.fp16 else "auto"}
    use_4bit = config.use_4bit
    if use_4bit:
        try:
            importlib.metadata.version("bitsandbytes")
        except importlib.metadata.PackageNotFoundError:
            print("bitsandbytes not found; falling back to standard LoRA without 4-bit quantization.")
            use_4bit = False

    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )

    model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.lora_target_modules),
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


def _render_text_from_messages(tokenizer, messages: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
    return "\n".join(parts)


def _answer_start_char(text: str) -> int:
    marker = "<|im_start|>assistant"
    pos = text.rfind(marker)
    if pos < 0:
        return 0
    nl = text.find("\n", pos)
    return nl + 1 if nl != -1 else pos


def _tokenize_with_labels(tokenizer, text: str, answer_start_char: int):
    enc = tokenizer(text, max_length=config.max_seq_length, truncation=True, padding=False, return_offsets_mapping=True)
    labels = enc["input_ids"].copy()
    for i, (_, e) in enumerate(enc["offset_mapping"]):
        if e <= answer_start_char:
            labels[i] = -100
        else:
            break
    enc.pop("offset_mapping", None)
    enc["labels"] = labels
    return enc


def make_dataset(tokenizer, split_dir: str):
    ds = load_from_disk(split_dir)

    def _proc(ex):
        if "messages" in ex and isinstance(ex["messages"], list):
            text = _render_text_from_messages(tokenizer, ex["messages"])
        else:
            text = ex["text"]
        return _tokenize_with_labels(tokenizer, text, _answer_start_char(text))

    keep = ["input_ids", "attention_mask", "labels"]
    return ds.map(_proc, remove_columns=[c for c in ds.column_names if c not in keep], desc=f"tokenize {split_dir}")


def train(dataset_root: Optional[str] = None, output_dir: Optional[str] = None):
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    tokenizer = load_tokenizer()
    model = load_model()

    data_root = dataset_root or config.data_dir
    if dataset_root is None:
        train_dir = config.sft_train_dir if os.path.exists(config.sft_train_dir) and os.path.exists(os.path.join(config.sft_train_dir, "dataset_info.json")) else config.formatted_train_dir
        val_dir = config.sft_val_dir if os.path.exists(config.sft_val_dir) and os.path.exists(os.path.join(config.sft_val_dir, "dataset_info.json")) else config.formatted_val_dir
    else:
        train_dir = os.path.join(data_root, "train_formatted")
        val_dir = os.path.join(data_root, "val_formatted")
    print(f"Using SFT train dataset: {train_dir}")
    print(f"Using SFT val dataset: {val_dir}")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Formatted train dataset not found: {train_dir}")

    train_ds = make_dataset(tokenizer, train_dir)
    val_ds = make_dataset(tokenizer, val_dir) if os.path.exists(val_dir) else None

    out_dir = output_dir or config.lora_output_dir
    os.makedirs(out_dir, exist_ok=True)

    has_cuda, is_ampere_plus = _amp_capabilities()
    use_bf16 = has_cuda and is_ampere_plus
    use_fp16 = has_cuda and (not is_ampere_plus) and config.fp16

    args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        num_train_epochs=config.num_epochs,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        eval_strategy=config.eval_strategy,
        eval_steps=config.eval_steps,
        per_device_eval_batch_size=config.eval_batch_size,
        fp16=use_fp16,
        bf16=use_bf16,
        remove_unused_columns=False,
        report_to=[],
        optim=config.optim,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, padding=True, label_pad_token_id=-100),
    )

    result = trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()

    if val_ds is not None:
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    with open(config.gen_defaults_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "temperature": config.generation_temperature,
                "top_p": config.generation_top_p,
                "max_new_tokens": config.generation_max_new_tokens,
                "repetition_penalty": config.generation_repetition_penalty,
                "system_prompt": SYSTEM_PROMPT,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"SFT training complete. LoRA saved to {out_dir}")


if __name__ == "__main__":
    train()
