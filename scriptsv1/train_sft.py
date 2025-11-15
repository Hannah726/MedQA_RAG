"""
Enhanced Supervised Fine-Tuning with LoRA
"""
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

project_root = '/oceanstor/home/e1582377/4213'
if os.path.exists(project_root):
    os.chdir(project_root)
else:
    os.chdir('/home/svu/e1582377/4213')

print(f"Working directory: {os.getcwd()}")

import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType

try:
    from scripts.config import config
    print("Using config")
except ImportError:
    from config import config


def load_model_and_tokenizer():
    """Load base model and tokenizer"""
    print(f"\nLoading Model: {config.base_model}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model,
        cache_dir=config.cache_dir,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        cache_dir=config.cache_dir,
        trust_remote_code=True,
        dtype=torch.float16 if config.fp16 else torch.float32,
        device_map="auto"
    )
    
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {total_params/1e6:.2f}M parameters")
    
    return model, tokenizer


def setup_lora(model):
    """Setup LoRA for parameter-efficient fine-tuning"""
    print("\nSetting up LoRA...")
    
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=list(config.lora_target_modules),
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"LoRA config: r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}")
    print(f"Target modules: {config.lora_target_modules}")
    print(f"Trainable: {trainable_params/1e6:.2f}M ({100*trainable_params/total_params:.2f}%)")
    
    return model


def preprocess_function(examples, tokenizer):
    """Preprocess and tokenize examples"""
    texts = examples["text"]

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=config.max_seq_length,
        padding=False,
        return_tensors=None
    )
    # tokenized["labels"] = tokenized["input_ids"] 
    # Warning, do not set the labels here, let the data collator handle it
    # Comment out line 189
    return tokenized


def save_training_curves(trainer, output_path):
    """Save training curves as PNG"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    print("\nSaving training curves...")
    
    log_history = trainer.state.log_history
    
    train_losses = []
    train_steps = []
    eval_losses = []
    eval_steps = []
    learning_rates = []
    
    for entry in log_history:
        if 'loss' in entry:
            train_steps.append(entry['step'])
            train_losses.append(entry['loss'])
            if 'learning_rate' in entry:
                learning_rates.append(entry['learning_rate'])
        if 'eval_loss' in entry:
            eval_steps.append(entry['step'])
            eval_losses.append(entry['eval_loss'])
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves
    axes[0].plot(train_steps, train_losses, label='Train Loss', linewidth=2)
    if eval_losses:
        axes[0].plot(eval_steps, eval_losses, label='Eval Loss', 
                     marker='o', linewidth=2, markersize=4)
    axes[0].set_xlabel('Steps', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training Loss', fontsize=13)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Learning rate
    if learning_rates:
        axes[1].plot(train_steps[:len(learning_rates)], learning_rates, 
                     color='orange', linewidth=2)
        axes[1].set_xlabel('Steps', fontsize=12)
        axes[1].set_ylabel('Learning Rate', fontsize=12)
        axes[1].set_title('Learning Rate Schedule', fontsize=13)
        axes[1].grid(True, alpha=0.3)
        axes[1].ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    
    plt.tight_layout()
    
    # Generate filename: epochs_rank_lr.png
    filename = f"{config.num_epochs}_{config.lora_r}_{config.learning_rate}.png"
    curve_path = os.path.join(config.output_dir, 'visualizations', filename)
    
    plt.savefig(curve_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved: {curve_path}")


def train():
    """Main training function"""
    print("Starting training")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    model, tokenizer = load_model_and_tokenizer()
    model = setup_lora(model)
    
    print("\nLoading datasets...")
    train_dataset = load_from_disk(os.path.join(config.data_dir, "train"))
    val_dataset = load_from_disk(os.path.join(config.data_dir, "val"))
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    print("Tokenizing datasets...")
    # keep_cols = ["input_ids", "attention_mask", "labels"]

    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing train"
    )
    val_dataset = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names,
        desc="Tokenizing val"
    )
    
    output_path = config.get_model_output_path(f"{config.active_model}_sft")
    
    total_steps = (len(train_dataset) // (config.batch_size * config.gradient_accumulation_steps)) * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    
    print(f"\nTraining config:")
    print(f"Epochs: {config.num_epochs}, Batch: {config.batch_size}, Grad accum: {config.gradient_accumulation_steps}")
    print(f"Effective batch: {config.batch_size * config.gradient_accumulation_steps}")
    print(f"Learning rate: {config.learning_rate}, Scheduler: {config.lr_scheduler_type}")
    print(f"Total steps: {total_steps}, Warmup: {warmup_steps}")
    print(f"Output: {output_path}")
    
    training_args = TrainingArguments(
        output_dir=output_path,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_steps=warmup_steps,
        
        optim=config.optim,
        fp16=config.fp16,
        gradient_checkpointing=config.gradient_checkpointing,
        
        eval_strategy=config.eval_strategy,
        eval_steps=config.eval_steps,
        
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        
        logging_dir=config.log_dir,
        logging_steps=100,
        logging_first_step=True,
        report_to="none", # Anyone can set to "tensorboard" if needed, but I have already draw pics in this script
        
        remove_unused_columns=True,
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8
    )
    
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=config.early_stopping_patience,
        early_stopping_threshold=config.early_stopping_threshold
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[early_stopping]
    )
    
    print("\nStarting training...\n")
    train_result = trainer.train()
    
    print("\nSaving model...")
    trainer.save_model(output_path)
    tokenizer.save_pretrained(output_path)
    
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    
    print("Final evaluation...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)
    
    print("\nFinal metrics:")
    for key, value in eval_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Save training curves
    save_training_curves(trainer, output_path)
    
    print("\nTraining complete")
    print(f"Model saved: {output_path}")
    
    return output_path


if __name__ == "__main__":
    try:
        model_path = train()
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)