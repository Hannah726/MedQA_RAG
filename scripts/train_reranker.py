"""Train a cross-encoder reranker for medical retrieval."""

from __future__ import annotations

import os
import sys

from datasets import load_from_disk
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config


def train():
    ds_path = os.path.join(config.retrieval_train_dir, "reranker")
    if not os.path.exists(ds_path):
        raise FileNotFoundError(f"Reranker data not found: {ds_path}. Run prepare_retrieval stage first.")

    ds = load_from_disk(ds_path)
    if len(ds) > config.reranker_max_train_rows:
        ds = ds.shuffle(seed=42).select(range(config.reranker_max_train_rows))
        print(f"Subsampled reranker train set to {len(ds)} rows")

    train_examples = [InputExample(texts=[row["query"], row["document"]], label=float(row["label"])) for row in ds]

    print(f"Loading reranker model from: {config.reranker_model_name_or_path}")
    model = CrossEncoder(
        config.reranker_model_name_or_path,
        num_labels=1,
        max_length=config.reranker_max_length,
    )
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=config.reranker_batch_size)
    warmup_steps = max(1, len(train_loader) // 10)

    model.fit(
        train_dataloader=train_loader,
        epochs=config.reranker_epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": config.reranker_learning_rate},
        output_path=config.reranker_output_dir,
        show_progress_bar=True,
        use_amp=True,
    )
    print(f"Reranker saved to {config.reranker_output_dir}")


if __name__ == "__main__":
    train()
