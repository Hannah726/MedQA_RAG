"""Train a dual-encoder retriever from mined QA pairs."""

from __future__ import annotations

import os
import sys

from datasets import load_from_disk
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config


def train():
    ds_path = os.path.join(config.retrieval_train_dir, "dual_tower")
    if not os.path.exists(ds_path):
        raise FileNotFoundError(f"Retrieval pairs not found: {ds_path}. Run prepare_retrieval stage first.")

    ds = load_from_disk(ds_path)
    train_examples = [InputExample(texts=[row["query"], row["positive"]]) for row in ds]

    print(f"Loading retriever model from: {config.embedding_model_name_or_path}")
    model = SentenceTransformer(config.embedding_model_name_or_path, cache_folder=config.cache_dir)
    model.max_seq_length = config.retrieval_max_length
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=config.retrieval_batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    warmup_steps = max(1, len(train_loader) // 10)

    model.fit(
        train_objectives=[(train_loader, loss)],
        epochs=config.retrieval_epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": config.retrieval_learning_rate},
        output_path=config.retriever_output_dir,
        show_progress_bar=True,
        use_amp=True,
    )
    print(f"Retriever saved to {config.retriever_output_dir}")


if __name__ == "__main__":
    train()
