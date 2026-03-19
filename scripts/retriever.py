"""Hybrid BM25 + dense retriever for medical QA."""

from __future__ import annotations

import json
import os
import pickle
import sys
from typing import Dict, List

import jieba
import numpy as np
from sentence_transformers import CrossEncoder
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import config
from scripts.model_utils import has_cross_encoder


class HybridRetriever:
    def __init__(self):
        self.texts = []
        self.embeddings = None
        self.bm25 = None
        self.encoder = None
        self.reranker = None

    def load(self):
        with open(os.path.join(config.rag_index_dir, "texts.pkl"), "rb") as f:
            self.texts = pickle.load(f)
        self.embeddings = np.load(os.path.join(config.rag_index_dir, "embeddings.npy"))
        with open(os.path.join(config.rag_index_dir, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)["bm25"]
        with open(os.path.join(config.rag_index_dir, "metadata.json"), "r", encoding="utf-8") as f:
            metadata = json.load(f)
            model_name = metadata["embedding_model"]
            reranker_name = metadata.get("reranker_model", config.reranker_model_name_or_path)
        self.encoder = SentenceTransformer(model_name, cache_folder=config.cache_dir)
        if reranker_name and config.use_reranker:
            try:
                if reranker_name == config.reranker_output_dir and not has_cross_encoder(reranker_name):
                    reranker_name = config.reranker_model_name_or_path
                self.reranker = CrossEncoder(
                    reranker_name,
                    max_length=config.reranker_max_length,
                )
            except Exception as exc:
                print(f"Warning: failed to load reranker {reranker_name}: {exc}")
                self.reranker = None

    def retrieve(self, query: str, top_k: int | None = None) -> List[Dict]:
        top_k = top_k or config.top_k
        q_tokens = list(jieba.cut(query))
        bm25_scores = self.bm25.get_scores(q_tokens)
        pre_idx = np.argsort(bm25_scores)[::-1][:config.preselect_bm25_topn]

        q_emb = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        cand_emb = self.embeddings[pre_idx]
        dense_scores = cand_emb @ q_emb

        order = np.argsort(dense_scores)[::-1][: max(top_k, config.reranker_top_k)]
        final_idx = pre_idx[order]
        final_scores = dense_scores[order]

        if self.reranker is not None and len(final_idx) > 1:
            pairs = [[query, self.texts[i]] for i in final_idx]
            rerank_scores = self.reranker.predict(pairs)
            rerank_order = np.argsort(rerank_scores)[::-1][:top_k]
            final_idx = final_idx[rerank_order]
            final_scores = np.asarray(rerank_scores)[rerank_order]
        else:
            final_idx = final_idx[:top_k]
            final_scores = final_scores[:top_k]

        return [{"text": self.texts[i], "score": float(s)} for i, s in zip(final_idx, final_scores)]

    def build_prompt(self, query: str, top_k: int | None = None) -> str:
        docs = self.retrieve(query, top_k=top_k)
        if not docs:
            return f"问题：{query}\n回答："
        refs = "\n".join([f"[{i+1}] {d['text'][:260]}" for i, d in enumerate(docs)])
        if config.rag_prompt_mode == "evidence_first":
            return (
                "你必须只根据参考资料回答。先用1-2条简短要点总结关键证据，再给出结论。"
                "如果资料不足或无法支持结论，请回答：未检索到相关依据。\n\n"
                f"参考资料:\n{refs}\n\n问题：{query}\n回答："
            )
        return (
            "请严格基于以下参考资料回答。如果资料不足，请回答：未检索到相关依据。\n\n"
            f"参考资料:\n{refs}\n\n问题：{query}\n回答："
        )
