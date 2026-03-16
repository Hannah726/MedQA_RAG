"""Hybrid BM25 + dense retriever for medical QA."""

from __future__ import annotations

import json
import os
import pickle
from typing import Dict, List

import jieba
import numpy as np
from sentence_transformers import SentenceTransformer

from scripts.config import config


class HybridRetriever:
    def __init__(self):
        self.texts = []
        self.embeddings = None
        self.bm25 = None
        self.encoder = None

    def load(self):
        with open(os.path.join(config.rag_index_dir, "texts.pkl"), "rb") as f:
            self.texts = pickle.load(f)
        self.embeddings = np.load(os.path.join(config.rag_index_dir, "embeddings.npy"))
        with open(os.path.join(config.rag_index_dir, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)["bm25"]
        with open(os.path.join(config.rag_index_dir, "metadata.json"), "r", encoding="utf-8") as f:
            model_name = json.load(f)["embedding_model"]
        self.encoder = SentenceTransformer(model_name, cache_folder=config.cache_dir)

    def retrieve(self, query: str, top_k: int | None = None) -> List[Dict]:
        top_k = top_k or config.top_k
        q_tokens = list(jieba.cut(query))
        bm25_scores = self.bm25.get_scores(q_tokens)
        pre_idx = np.argsort(bm25_scores)[::-1][:config.preselect_bm25_topn]

        q_emb = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        cand_emb = self.embeddings[pre_idx]
        dense_scores = cand_emb @ q_emb

        order = np.argsort(dense_scores)[::-1][:top_k]
        final_idx = pre_idx[order]
        final_scores = dense_scores[order]
        return [{"text": self.texts[i], "score": float(s)} for i, s in zip(final_idx, final_scores)]

    def build_prompt(self, query: str, top_k: int | None = None) -> str:
        docs = self.retrieve(query, top_k=top_k)
        if not docs:
            return f"问题：{query}\n回答："
        refs = "\n".join([f"[{i+1}] {d['text'][:260]}" for i, d in enumerate(docs)])
        return (
            "请严格基于以下参考资料回答。如果资料不足，请回答：未检索到相关依据。\n\n"
            f"参考资料:\n{refs}\n\n问题：{query}\n回答："
        )
