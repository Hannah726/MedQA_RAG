"""
Enhanced RAG System with Hybrid Search (BAAI dependencies removed)
"""
import os
os.environ['TRANSFORMERS_USE_SAFETENSORS'] = '1'
import pickle
import warnings
from typing import List, Dict
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
import jieba

# Import config from current directory
from config import config

warnings.filterwarnings('ignore')


class MedicalRAG:
    """
    Enhanced RAG system with:
    1. Dense retrieval using embedding model
    2. Sparse retrieval using BM25
    3. Hybrid search with RRF
    
    Note: Reranker removed due to torch version compatibility
    """
    
    def __init__(self):
        self.embedding_model = None
        self.dense_index = None
        self.bm25_index = None
        self.texts = []
        self.tokenized_corpus = []
        
        self.index_path = os.path.join(config.cache_dir, "rag_index", "faiss_index.pkl")
        self.bm25_path = os.path.join(config.cache_dir, "rag_index", "bm25_index.pkl")
        
    def load_embedding_model(self):
        """Load embedding model"""
        import torch
        print(f"Loading embedding model: {config.embedding_model}")
        self.embedding_model = SentenceTransformer(
            config.embedding_model,
            cache_folder=config.cache_dir,
            device='cuda' if faiss.get_num_gpus() > 0 else 'cpu'
        )
        print(f"Embedding model loaded: {config.embedding_model}")
    
    def build_index(self, dataset_path: str = None):
        """Build both dense (FAISS) and sparse (BM25) indices"""
        print("=" * 60)
        print("Building RAG Index")
        print("=" * 60)
        
        # Load embedding model
        self.load_embedding_model()
        
        # Load dataset
        if dataset_path is None:
            dataset_path = os.path.join(config.data_dir, "train")
        
        print(f"\nLoading dataset from {dataset_path}")
        dataset = load_from_disk(dataset_path)
        
        # Extract texts
        print(f"\nProcessing {len(dataset)} documents...")
        self.texts = []
        for ex in dataset:
            # Combine question and answer
            full_text = f"问题: {ex['instruction']}\n答案: {ex['output']}"
            self.texts.append(full_text)
        
        # Build dense index (FAISS)
        print(f"\nBuilding dense index (FAISS)...")
        embeddings = self.embedding_model.encode(
            self.texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True
        )
        
        dimension = embeddings.shape[1]
        self.dense_index = faiss.IndexFlatIP(dimension)
        self.dense_index.add(embeddings.astype('float32'))
        print(f"Dense index built with {self.dense_index.ntotal} vectors")
        
        # Build sparse index (BM25)
        print(f"\nBuilding sparse index (BM25)...")
        self.tokenized_corpus = [list(jieba.cut(text)) for text in self.texts]
        self.bm25_index = BM25Okapi(self.tokenized_corpus)
        print(f"BM25 index built with {len(self.tokenized_corpus)} documents")
        
        # Save indices
        self.save_index()
        
        print("\n" + "=" * 60)
        print("RAG Index Built Successfully")
        print("=" * 60)
    
    def save_index(self):
        """Save all indices to disk"""
        print(f"\nSaving indices...")
        
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Save dense index
        with open(self.index_path, 'wb') as f:
            pickle.dump({
                'dense_index': faiss.serialize_index(self.dense_index),
                'texts': self.texts
            }, f)
        print(f"Dense index saved to {self.index_path}")
        
        # Save sparse index
        with open(self.bm25_path, 'wb') as f:
            pickle.dump({
                'bm25_index': self.bm25_index,
                'tokenized_corpus': self.tokenized_corpus
            }, f)
        print(f"BM25 index saved to {self.bm25_path}")
    
    def load_index(self):
        """Load all indices from disk"""
        print(f"Loading RAG indices...")
        
        # Load dense index
        with open(self.index_path, 'rb') as f:
            data = pickle.load(f)
            self.dense_index = faiss.deserialize_index(data['dense_index'])
            self.texts = data['texts']
        print(f"Dense index loaded: {self.dense_index.ntotal} vectors")
        
        # Load sparse index
        with open(self.bm25_path, 'rb') as f:
            data = pickle.load(f)
            self.bm25_index = data['bm25_index']
            self.tokenized_corpus = data['tokenized_corpus']
        print(f"BM25 index loaded: {len(self.tokenized_corpus)} documents")
        
        # Load embedding model
        self.load_embedding_model()
    
    def retrieve(self, query: str, k: int = None) -> List[Dict]:
        """
        Retrieve top-k relevant documents with hybrid search
        
        Returns:
            List of dicts with keys: text, score
        """
        if self.dense_index is None or self.embedding_model is None:
            raise ValueError("Index not built or loaded")
        
        k = k or config.top_k
        
        # Hybrid retrieval
        dense_results = self._dense_retrieve(query, k * 2)
        sparse_results = self._sparse_retrieve(query, k * 2)
        
        # Combine with RRF
        combined = self._reciprocal_rank_fusion(dense_results, sparse_results)
        
        return combined[:k]
    
    def _dense_retrieve(self, query: str, k: int) -> List[tuple]:
        """Dense retrieval using embeddings"""
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        )
        
        scores, indices = self.dense_index.search(
            query_embedding.astype('float32'), 
            min(k, self.dense_index.ntotal)
        )
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.texts):
                results.append((self.texts[idx], float(score)))
        
        return results
    
    def _sparse_retrieve(self, query: str, k: int) -> List[tuple]:
        """Sparse retrieval using BM25"""
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25_index.get_scores(tokenized_query)
        
        top_indices = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in top_indices:
            if idx < len(self.texts):
                results.append((self.texts[idx], float(scores[idx])))
        
        return results
    
    def _reciprocal_rank_fusion(self, 
                                  dense_results: List[tuple], 
                                  sparse_results: List[tuple],
                                  k: int = 60) -> List[Dict]:
        """Combine results using Reciprocal Rank Fusion"""
        rrf_scores = {}
        
        # Dense results
        for rank, (text, score) in enumerate(dense_results, 1):
            if text not in rrf_scores:
                rrf_scores[text] = {'rrf_score': 0}
            rrf_scores[text]['rrf_score'] += config.dense_weight / (k + rank)
        
        # Sparse results
        for rank, (text, score) in enumerate(sparse_results, 1):
            if text not in rrf_scores:
                rrf_scores[text] = {'rrf_score': 0}
            rrf_scores[text]['rrf_score'] += config.sparse_weight / (k + rank)
        
        # Sort by RRF score
        sorted_results = sorted(
            rrf_scores.items(), 
            key=lambda x: x[1]['rrf_score'], 
            reverse=True
        )
        
        results = []
        for text, scores in sorted_results:
            results.append({
                'text': text,
                'score': scores['rrf_score']
            })
        
        return results
    
    def augment_prompt(self, question: str) -> str:
        """Augment question with retrieved context"""
        retrieved_docs = self.retrieve(question)
        
        # Format context
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            context_parts.append(f"参考资料 {i}:\n{doc['text']}")
        
        context = "\n\n".join(context_parts)
        
        augmented_prompt = f"""基于以下参考资料回答问题。如果参考资料中没有相关信息，请基于你的知识回答。

{context}

### Question:
{question}

### Answer:
"""
        
        return augmented_prompt


def main():
    """Build RAG index from training data"""
    print("=" * 60)
    print("Building RAG System")
    print("=" * 60)
    
    rag = MedicalRAG()
    
    train_path = os.path.join(config.data_dir, "train")
    
    if not os.path.exists(train_path):
        print(f"Error: Training data not found at {train_path}")
        print("Please run data_preparation.py first")
        return
    
    # Build index
    rag.build_index(train_path)
    
    # Test retrieval
    print("\n" + "=" * 60)
    print("Testing Retrieval")
    print("=" * 60)
    
    test_queries = [
        "什么是高血压？",
        "糖尿病的症状有哪些？"
    ]
    
    for query in test_queries:
        print(f"\n查询: {query}")
        print("-" * 60)
        
        results = rag.retrieve(query)
        
        for i, doc in enumerate(results, 1):
            print(f"\n[Top {i}] Score: {doc['score']:.4f}")
            print(f"内容: {doc['text'][:150]}...")
    
    print("\n" + "=" * 60)
    print("RAG System Ready")
    print("=" * 60)


if __name__ == "__main__":
    main()