"""
RAG Retrieval Quality Evaluation
Evaluate how well the RAG system retrieves relevant medical information
"""
import os
import sys
import json
import numpy as np
from typing import List, Dict
from collections import defaultdict

BASE_DIR = '/oceanstor/home/e1582377/4213'
sys.path.insert(0, BASE_DIR)

from datasets import load_from_disk
from scriptsv2.config import config
from scriptsv2.rag_retriever_v2 import RAGRetriever


def compute_relevance_score(retrieved_text: str, reference_answer: str) -> float:
    """
    Simple relevance score based on character overlap
    Better than nothing for quick evaluation
    """
    # Normalize
    retrieved = set(retrieved_text)
    reference = set(reference_answer)
    
    if not reference:
        return 0.0
    
    # Jaccard similarity at character level
    intersection = len(retrieved & reference)
    union = len(retrieved | reference)
    
    if union == 0:
        return 0.0
    
    return intersection / union


def evaluate_retrieval(
    rag: RAGRetriever,
    dataset,
    num_samples: int = 500,
    top_k: int = 5
) -> Dict:
    """
    Evaluate retrieval quality on validation set
    """
    print(f"Evaluating RAG on {num_samples} samples with top_k={top_k}")
    print("=" * 70)
    
    # Sample evaluation data
    if len(dataset) > num_samples:
        indices = np.random.choice(len(dataset), num_samples, replace=False)
        eval_data = [dataset[int(i)] for i in indices]
    else:
        eval_data = list(dataset)
    
    # Metrics
    relevance_scores = []
    recall_at_k = []
    mrr_scores = []
    
    # Some examples to inspect
    examples = []
    
    for idx, example in enumerate(eval_data):
        # Support multiple field name formats
        query = example.get('instruction', example.get('question', example.get('input', '')))
        reference = example.get('output', example.get('answer', ''))
        
        if not query or not reference:
            continue
        
        # Retrieve documents
        results = rag.retrieve(query, top_k=top_k)
        
        if not results:
            relevance_scores.append(0.0)
            recall_at_k.append(0.0)
            mrr_scores.append(0.0)
            continue
        
        # Compute relevance for each retrieved doc
        doc_relevances = []
        for doc in results:
            rel = compute_relevance_score(doc['text'], reference)
            doc_relevances.append(rel)
        
        # Best relevance among retrieved docs
        best_relevance = max(doc_relevances)
        relevance_scores.append(best_relevance)
        
        # Recall@K: did we retrieve at least one relevant doc?
        # Consider relevant if overlap > 0.1
        has_relevant = any(r > 0.1 for r in doc_relevances)
        recall_at_k.append(1.0 if has_relevant else 0.0)
        
        # MRR: reciprocal rank of first relevant doc
        first_relevant_rank = None
        for rank, rel in enumerate(doc_relevances, 1):
            if rel > 0.1:
                first_relevant_rank = rank
                break
        
        if first_relevant_rank:
            mrr_scores.append(1.0 / first_relevant_rank)
        else:
            mrr_scores.append(0.0)
        
        # Collect some examples
        if idx < 10:  # First 10 examples
            examples.append({
                'query': query,
                'reference': reference[:200],
                'retrieved': [
                    {
                        'text': doc['text'][:150],
                        'score': doc['score'],
                        'relevance': rel
                    }
                    for doc, rel in zip(results, doc_relevances)
                ],
                'best_relevance': best_relevance,
                'has_relevant': has_relevant
            })
        
        # Progress
        if (idx + 1) % 100 == 0:
            avg_rel = np.mean(relevance_scores)
            avg_recall = np.mean(recall_at_k)
            print(f"  [{idx+1}/{len(eval_data)}] "
                  f"Avg Relevance: {avg_rel:.4f}, "
                  f"Recall@{top_k}: {avg_recall:.4f}")
    
    # Final metrics
    metrics = {
        'num_samples': len(relevance_scores),
        'top_k': top_k,
        'avg_relevance': float(np.mean(relevance_scores)),
        'median_relevance': float(np.median(relevance_scores)),
        'recall_at_k': float(np.mean(recall_at_k)),
        'mrr': float(np.mean(mrr_scores)),
        'relevance_std': float(np.std(relevance_scores))
    }
    
    return metrics, examples


def print_examples(examples: List[Dict]):
    """Print some retrieval examples for inspection"""
    print("\n" + "=" * 70)
    print("RETRIEVAL EXAMPLES")
    print("=" * 70)
    
    for i, ex in enumerate(examples[:5], 1):  # Show first 5
        print(f"\n[Example {i}]")
        print(f"Query: {ex['query']}")
        print(f"Reference: {ex['reference']}...")
        print(f"Best Relevance: {ex['best_relevance']:.4f}")
        print(f"Has Relevant Doc: {ex['has_relevant']}")
        print("\nRetrieved:")
        for j, doc in enumerate(ex['retrieved'], 1):
            print(f"  [{j}] Score={doc['score']:.4f}, Rel={doc['relevance']:.4f}")
            print(f"      {doc['text']}...")
        print("-" * 70)


def main():
    print("RAG Retrieval Quality Evaluation")
    print("=" * 70)
    
    # Load RAG
    print("\n[1/3] Loading RAG retriever...")
    rag = RAGRetriever()
    rag.load()
    
    # Load validation set
    print("\n[2/3] Loading validation dataset...")
    val_dataset = load_from_disk(config.raw_val_dir)
    print(f"      Loaded {len(val_dataset)} validation examples")
    
    # Evaluate
    print("\n[3/3] Running evaluation...")
    metrics, examples = evaluate_retrieval(
        rag,
        val_dataset,
        num_samples=500,
        top_k=5
    )
    
    # Print results
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print(f"Samples evaluated: {metrics['num_samples']}")
    print(f"Top-K retrieved: {metrics['top_k']}")
    print()
    print(f"Average Relevance: {metrics['avg_relevance']:.4f}")
    print(f"Median Relevance:  {metrics['median_relevance']:.4f}")
    print(f"Relevance StdDev:  {metrics['relevance_std']:.4f}")
    print()
    print(f"Recall@{metrics['top_k']}: {metrics['recall_at_k']:.4f}")
    print(f"MRR (Mean Reciprocal Rank): {metrics['mrr']:.4f}")
    print()
    
    # Interpret
    print("Interpretation:")
    if metrics['recall_at_k'] > 0.7:
        print("  ✓ Good: RAG retrieves relevant docs for most queries")
    elif metrics['recall_at_k'] > 0.5:
        print("  ~ Fair: RAG retrieves relevant docs for many queries")
    else:
        print("  ✗ Poor: RAG often fails to retrieve relevant docs")
    
    if metrics['avg_relevance'] > 0.3:
        print("  ✓ Good: Retrieved docs have good content overlap")
    elif metrics['avg_relevance'] > 0.15:
        print("  ~ Fair: Retrieved docs have moderate overlap")
    else:
        print("  ✗ Poor: Retrieved docs have low overlap with answers")
    
    # Show examples
    print_examples(examples)
    
    # Save detailed results
    output_dir = os.path.join(config.outputs_dir, "evaluations")
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "rag_quality_eval.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': metrics,
            'examples': examples[:20]  # Save first 20 examples
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Detailed results saved to: {output_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()