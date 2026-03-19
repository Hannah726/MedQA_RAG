"""Build hybrid RAG index from formatted training answers."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from typing import List

import jieba
import numpy as np
from datasets import load_from_disk
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config
from scripts.model_utils import has_cross_encoder, has_sentence_transformer


class RAGIndexBuilder:
    def __init__(self):
        self.texts: List[str] = []
        self.embeddings = None
        self.bm25 = None

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def _chunk(self, text: str) -> List[str]:
        text = text.strip()
        if len(text) <= config.chunk_size:
            return [text]
        chunks = []
        i = 0
        while i < len(text):
            end = min(i + config.chunk_size, len(text))
            c = text[i:end].strip()
            if len(c) > 20:
                chunks.append(c)
            if end >= len(text):
                break
            i = end - config.chunk_overlap
        return chunks

    def _semantic_dedup(self, texts: List[str], threshold: float = 0.90, window: int = 200) -> List[str]:
        if len(texts) < 2:
            return texts
        vectorizer = TfidfVectorizer(max_features=300, min_df=2, max_df=0.95)
        try:
            matrix = vectorizer.fit_transform(texts)
        except Exception:
            return texts
        keep = np.ones(len(texts), dtype=bool)
        for i in range(len(texts)):
            if not keep[i]:
                continue
            start, end = i + 1, min(i + 1 + window, len(texts))
            if start >= len(texts):
                break
            sims = cosine_similarity(matrix[i:i+1], matrix[start:end])[0]
            dup = np.where(sims > threshold)[0] + start
            for j in dup:
                if keep[j]:
                    if len(texts[i]) >= len(texts[j]):
                        keep[j] = False
                    else:
                        keep[i] = False
                        break
        return [texts[i] for i in range(len(texts)) if keep[i]]

    def build(self, dataset_dir: str | None = None, max_docs: int = 50000):
        dataset_dir = dataset_dir or config.formatted_train_dir
        ds = load_from_disk(dataset_dir)

        unique = []
        seen = set()
        for ex in ds:
            answer = ex.get("answer", ex.get("output", "")).strip()
            if len(answer) < config.min_answer_length:
                continue
            h = self._hash_text(answer)
            if h in seen:
                continue
            seen.add(h)
            unique.extend(self._chunk(answer))

        if len(unique) > max_docs:
            unique = unique[:max_docs]

        self.texts = self._semantic_dedup(unique)

        tokenized = [list(jieba.cut(t)) for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)

        encoder_name = config.retriever_output_dir if has_sentence_transformer(config.retriever_output_dir) else config.embedding_model_name_or_path
        encoder = SentenceTransformer(encoder_name, cache_folder=config.cache_dir)
        self.embeddings = encoder.encode(
            self.texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        self._save()

    def _save(self):
        os.makedirs(config.rag_index_dir, exist_ok=True)
        with open(os.path.join(config.rag_index_dir, "texts.pkl"), "wb") as f:
            pickle.dump(self.texts, f)
        np.save(os.path.join(config.rag_index_dir, "embeddings.npy"), self.embeddings)
        with open(os.path.join(config.rag_index_dir, "bm25.pkl"), "wb") as f:
            pickle.dump({"bm25": self.bm25}, f)
        with open(os.path.join(config.rag_index_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "num_docs": len(self.texts),
                    "embedding_model": config.retriever_output_dir if has_sentence_transformer(config.retriever_output_dir) else config.embedding_model_name_or_path,
                    "reranker_model": config.reranker_output_dir if has_cross_encoder(config.reranker_output_dir) else config.reranker_model_name_or_path,
                    "embedding_dim": int(self.embeddings.shape[1]),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Saved RAG index to {config.rag_index_dir}, docs={len(self.texts)}")


def main():
    builder = RAGIndexBuilder()
    builder.build()


if __name__ == "__main__":
    main()
