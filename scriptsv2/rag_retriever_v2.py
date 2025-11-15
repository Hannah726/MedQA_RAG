"""
Clean RAG Retriever V2 - English only
"""
import os
import sys
import pickle
import numpy as np
import jieba
from typing import List, Dict
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

BASE_DIR = '/oceanstor/home/e1582377/4213'
sys.path.insert(0, BASE_DIR)
from scriptsv2.config import config


class RAGRetriever:
    """Simple hybrid retriever without reranker"""
    
    def __init__(self):
        self.index_dir = os.path.join(config.cache_dir, "rag_index_v2")
        self.texts = []
        self.embeddings = None
        self.bm25 = None
        self.embedding_model = None
        
        # Retrieval settings from config
        self.bm25_topn = config.preselect_bm25_topn  # 50
        self.final_topk = config.final_top_k  # 5
        
    def load(self):
        """Load prebuilt indices"""
        print(f"Loading RAG index from: {self.index_dir}")
        
        # Load texts
        with open(os.path.join(self.index_dir, 'texts.pkl'), 'rb') as f:
            self.texts = pickle.load(f)
        
        # Load embeddings
        self.embeddings = np.load(os.path.join(self.index_dir, 'embeddings.npy'))
        
        # Load BM25
        with open(os.path.join(self.index_dir, 'bm25.pkl'), 'rb') as f:
            data = pickle.load(f)
            self.bm25 = data['bm25']
        
        # Load embedding model
        with open(os.path.join(self.index_dir, 'metadata.json'), 'r') as f:
            import json
            metadata = json.load(f)
            embedding_model_name = metadata['embedding_model']
        
        self.embedding_model = SentenceTransformer(
            embedding_model_name,
            cache_folder=config.cache_dir
        )
        
        print(f"Loaded {len(self.texts)} documents")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        """
        Hybrid retrieval: BM25 preselection + dense reranking
        """
        if top_k is None:
            top_k = self.final_topk
        
        # Stage 1: BM25 preselection
        query_tokens = list(jieba.cut(query))
        bm25_scores = self.bm25.get_scores(query_tokens)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:self.bm25_topn]
        
        # Stage 2: Dense reranking on preselected candidates
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]
        
        candidate_embeddings = self.embeddings[bm25_top_indices]
        dense_scores = candidate_embeddings @ query_embedding
        
        # Get top-k from reranked candidates
        reranked_indices = np.argsort(dense_scores)[::-1][:top_k]
        final_indices = bm25_top_indices[reranked_indices]
        final_scores = dense_scores[reranked_indices]
        
        # Format results
        results = []
        for idx, score in zip(final_indices, final_scores):
            results.append({
                'text': self.texts[idx],
                'score': float(score)
            })
        
        return results
    
    def build_prompt(self, query: str, top_k: int = None) -> str:
        """Build augmented prompt with retrieved context"""
        docs = self.retrieve(query, top_k)
        
        if not docs:
            return f"Question: {query}\nAnswer:"
        
        # Simple format
        context_parts = []
        for i, doc in enumerate(docs, 1):
            text = doc['text'][:200]  # Limit length
            context_parts.append(f"[{i}] {text}")
        
        context = "\n".join(context_parts)
        
        prompt = f"""Answer based on the following references. If not found, respond: "未检索到相关依据"

References:
{context}

Question: {query}
Answer:"""
        
        return prompt


def test_retriever():
    """Test the retriever"""
    rag = RAGRetriever()
    rag.load()
    
    queries = ["糖尿病症状", "高血压治疗方法"]
    
    for q in queries:
        print(f"\nQuery: {q}")
        print("-" * 60)
        results = rag.retrieve(q, top_k=3)
        for i, r in enumerate(results, 1):
            print(f"[{i}] {r['score']:.4f}: {r['text'][:80]}...")


if __name__ == "__main__":
    test_retriever()