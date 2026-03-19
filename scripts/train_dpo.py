"""Run DPO on top of the SFT adapter."""

from __future__ import annotations

import os
import sys

from datasets import load_from_disk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config
from scripts.model_utils import has_adapter


def train():
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise ImportError("train_dpo.py requires `trl`, `transformers`, and `peft`.") from exc

    ds_path = os.path.join(config.preference_train_dir, "dpo")
    if not os.path.exists(ds_path):
        raise FileNotFoundError(f"Preference dataset not found: {ds_path}. Run prepare_preference stage first.")
    if not has_adapter(config.lora_output_dir):
        raise FileNotFoundError(f"SFT LoRA not found: {config.lora_output_dir}. Run train stage first.")

    train_ds = load_from_disk(ds_path)
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        trust_remote_code=True,
        torch_dtype="auto",
    )
    model = PeftModel.from_pretrained(base_model, config.lora_output_dir, is_trainable=True)
    ref_model = PeftModel.from_pretrained(base_model, config.lora_output_dir, is_trainable=False)

    args = DPOConfig(
        output_dir=config.dpo_output_dir,
        beta=config.dpo_beta,
        learning_rate=config.dpo_learning_rate,
        per_device_train_batch_size=config.dpo_batch_size,
        gradient_accumulation_steps=config.dpo_gradient_accumulation_steps,
        num_train_epochs=config.dpo_num_epochs,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        max_prompt_length=config.dpo_max_prompt_length,
        max_length=config.dpo_max_length,
        bf16=False,
        fp16=config.fp16,
        report_to=[],
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(config.dpo_output_dir)
    tokenizer.save_pretrained(config.dpo_output_dir)
    print(f"DPO model saved to {config.dpo_output_dir}")


if __name__ == "__main__":
    train()
