"""
Clean RAG System Builder V2 - FAST VERSION
- Answer-only knowledge base (no question leakage)
- Optimized deduplication (O(n) instead of O(n²))
- Simplified prompt format
- English code only
"""
import os
import sys
import hashlib
import pickle
from typing import List, Dict, Set
from collections import defaultdict

import numpy as np
import jieba
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Add project root to path
BASE_DIR = '/oceanstor/home/e1582377/4213'
sys.path.insert(0, BASE_DIR)
from scriptsv2.config import config


class CleanRAGBuilder:
    """
    Build clean medical knowledge base from training data answers only
    """
    
    def __init__(self):
        self.index_dir = os.path.join(config.cache_dir, "rag_index_v2")
        self.embedding_model_name = config.embedding_model
        self.chunk_size = config.chunk_size  # 280
        self.chunk_overlap = config.chunk_overlap  # 60
        
        # Retrieval params
        self.bm25_k1 = config.bm25_k1
        self.bm25_b = config.bm25_b
        
        self.texts = []
        self.embeddings = None
        self.bm25_index = None
        self.embedding_model = None
        
    def _chunk_text(self, text: str) -> List[str]:
        """Split long text into overlapping chunks"""
        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        i = 0
        max_chunks = 5  # Limit chunks per text to avoid explosion
        
        while i < len(text) and len(chunks) < max_chunks:
            end = min(i + self.chunk_size, len(text))
            chunk = text[i:end].strip()
            
            if len(chunk) > 20:  # Min chunk length
                chunks.append(chunk)
            
            # Move to next position with overlap
            if end >= len(text):
                break
            i = end - self.chunk_overlap
        
        return chunks
    
    def _compute_text_hash(self, text: str) -> str:
        """Compute hash for deduplication"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _filter_low_quality(self, text: str) -> bool:
        """Filter out low-quality texts"""
        # Too short
        if len(text) < 20:
            return False
        
        # Too many repeated characters
        if len(set(text)) / len(text) < 0.3:
            return False
        
        # Contains too many numbers (likely formatting artifacts)
        digit_ratio = sum(c.isdigit() for c in text) / len(text)
        if digit_ratio > 0.5:
            return False
        
        return True
    
    def _fast_semantic_dedup(self, texts: List[str], threshold: float = 0.92, window: int = 200) -> List[str]:
        """
        Fast semantic deduplication using sliding window
        Only compare texts within a window instead of all pairs
        """
        print(f"  Fast semantic deduplication (threshold={threshold}, window={window})...")
        
        if len(texts) < 2:
            return texts
        
        # Use TF-IDF for fast similarity computation
        print(f"    Computing TF-IDF vectors...")
        vectorizer = TfidfVectorizer(max_features=300, min_df=2, max_df=0.95)
        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
        except Exception as e:
            print(f"    TF-IDF failed ({e}), keeping all texts")
            return texts
        
        # Fast dedup using sliding window
        print(f"    Finding duplicates with sliding window...")
        keep_mask = np.ones(len(texts), dtype=bool)
        
        for i in range(len(texts)):
            if not keep_mask[i]:
                continue
            
            # Only check within window
            start_j = i + 1
            end_j = min(i + 1 + window, len(texts))
            
            if start_j >= len(texts):
                break
            
            # Batch compute similarities for window
            sims = cosine_similarity(tfidf_matrix[i:i+1], tfidf_matrix[start_j:end_j])[0]
            
            # Find duplicates
            dup_indices = np.where(sims > threshold)[0] + start_j
            
            for j in dup_indices:
                if keep_mask[j]:
                    # Keep longer text
                    if len(texts[i]) >= len(texts[j]):
                        keep_mask[j] = False
                    else:
                        keep_mask[i] = False
                        break
            
            if (i + 1) % 5000 == 0:
                kept = np.sum(keep_mask)
                print(f"      Processed {i+1}/{len(texts)}, keeping {kept} texts")
        
        result = [texts[i] for i in range(len(texts)) if keep_mask[i]]
        print(f"    Kept {len(result)}/{len(texts)} texts after dedup")
        return result
    
    def build_from_dataset(self, dataset_path: str = None, max_docs: int = 30000):
        """Build knowledge base from training dataset answers"""
        print("=" * 70)
        print("Building Clean RAG Index V2 - FAST")
        print("=" * 70)
        
        # Load dataset
        if dataset_path is None:
            dataset_path = config.raw_train_dir
        
        print(f"\n[1/6] Loading dataset from: {dataset_path}")
        dataset = load_from_disk(dataset_path)
        print(f"      Loaded {len(dataset)} examples")
        
        # Extract answer texts only (no questions to avoid leakage)
        print(f"\n[2/6] Extracting and filtering answers...")
        raw_texts = []
        seen_hashes = set()
        
        for idx, ex in enumerate(dataset):
            # Get answer text
            answer = ex.get('answer', ex.get('output', ''))
            if not answer:
                continue
            
            answer = answer.strip()
            
            # Quality filter
            if not self._filter_low_quality(answer):
                continue
            
            # Hash-based dedup
            text_hash = self._compute_text_hash(answer)
            if text_hash in seen_hashes:
                continue
            seen_hashes.add(text_hash)
            
            raw_texts.append(answer)
            
            # Progress
            if (idx + 1) % 10000 == 0:
                print(f"      Processed {idx+1}/{len(dataset)}, extracted {len(raw_texts)} unique")
        
        print(f"      Extracted {len(raw_texts)} unique quality answers")
        
        # Chunk long texts
        print(f"\n[3/6] Chunking texts (size={self.chunk_size}, overlap={self.chunk_overlap})...")
        chunked_texts = []
        for idx, text in enumerate(raw_texts):
            chunks = self._chunk_text(text)
            chunked_texts.extend(chunks)
            
            if (idx + 1) % 10000 == 0:
                print(f"      Chunked {idx+1}/{len(raw_texts)}, total chunks: {len(chunked_texts)}")
        
        print(f"      Generated {len(chunked_texts)} chunks")
        
        # Limit total size
        if len(chunked_texts) > max_docs:
            print(f"      Limiting to {max_docs} documents (was {len(chunked_texts)})")
            chunked_texts = chunked_texts[:max_docs]
        
        # Fast semantic deduplication
        print(f"\n[4/6] Fast semantic deduplication...")
        self.texts = self._fast_semantic_dedup(chunked_texts, threshold=0.90, window=200)
        
        # Build BM25 index
        print(f"\n[5/6] Building BM25 sparse index...")
        print(f"      Tokenizing {len(self.texts)} documents...")
        tokenized = []
        for idx, text in enumerate(self.texts):
            tokens = list(jieba.cut(text))
            tokenized.append(tokens)
            
            if (idx + 1) % 5000 == 0:
                print(f"        Tokenized {idx+1}/{len(self.texts)}")
        
        print(f"      Building BM25 index...")
        self.bm25_index = BM25Okapi(tokenized, k1=self.bm25_k1, b=self.bm25_b)
        print(f"      BM25 index built with {len(self.texts)} documents")
        
        # Build dense index
        print(f"\n[6/6] Building dense embeddings...")
        print(f"      Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(
            self.embedding_model_name,
            cache_folder=config.cache_dir
        )
        
        print(f"      Encoding {len(self.texts)} documents...")
        self.embeddings = self.embedding_model.encode(
            self.texts,
            batch_size=128,  # Larger batch for speed
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        print(f"      Embeddings shape: {self.embeddings.shape}")
        
        # Save indices
        self.save()
        
        print("\n" + "=" * 70)
        print("RAG Index V2 Built Successfully")
        print(f"Total documents: {len(self.texts)}")
        print(f"Index location: {self.index_dir}")
        print("=" * 70)
    
    def save(self):
        """Save all indices to disk"""
        os.makedirs(self.index_dir, exist_ok=True)
        
        print(f"\nSaving indices to: {self.index_dir}")
        
        # Save texts and metadata
        print("  Saving texts...")
        with open(os.path.join(self.index_dir, 'texts.pkl'), 'wb') as f:
            pickle.dump(self.texts, f)
        
        # Save embeddings
        print("  Saving embeddings...")
        np.save(os.path.join(self.index_dir, 'embeddings.npy'), self.embeddings)
        
        # Save BM25 index
        print("  Saving BM25 index...")
        with open(os.path.join(self.index_dir, 'bm25.pkl'), 'wb') as f:
            pickle.dump({
                'bm25': self.bm25_index,
                'k1': self.bm25_k1,
                'b': self.bm25_b
            }, f)
        
        # Save metadata
        print("  Saving metadata...")
        metadata = {
            'num_docs': len(self.texts),
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'embedding_model': self.embedding_model_name,
            'embedding_dim': self.embeddings.shape[1]
        }
        with open(os.path.join(self.index_dir, 'metadata.json'), 'w') as f:
            import json
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"  All indices saved successfully!")


def main():
    """Main build script"""
    print("Clean RAG Index Builder V2 - FAST VERSION\n")
    
    # Clean old index if exists
    old_index_dir = os.path.join(config.cache_dir, "rag_index_v2")
    if os.path.exists(old_index_dir):
        print(f"Removing old index at: {old_index_dir}")
        import shutil
        shutil.rmtree(old_index_dir)
    
    # Build new index with limits
    builder = CleanRAGBuilder()
    builder.build_from_dataset(max_docs=30000)  # Limit to 30k docs for speed
    
    print("\n" + "=" * 70)
    print("BUILD COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()