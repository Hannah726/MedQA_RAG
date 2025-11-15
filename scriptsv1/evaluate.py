"""
Comprehensive Evaluation Script
Supports 3 configurations: baseline, sft, sft+rag
Computes multiple metrics: ROUGE, BERTScore, BLEU, Medical Entity F1
"""

import os
import sys
import json
import torch
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Tuple
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from bert_score import score as bert_score
from rouge_chinese import Rouge
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import jieba
import re
from collections import Counter

# Import from current directory
from config import config
from rag_system import MedicalRAG


class MedicalEntityExtractor:
    """Simple medical entity extractor using pattern matching"""
    
    def __init__(self):
        # Common medical entity patterns
        self.disease_pattern = re.compile(r'([\u4e00-\u9fff]{2,}病|[\u4e00-\u9fff]{2,}炎|[\u4e00-\u9fff]{2,}症)')
        self.drug_pattern = re.compile(r'([\u4e00-\u9fff]{2,}素|[\u4e00-\u9fff]{2,}霉素|[\u4e00-\u9fff]{2,}片|[\u4e00-\u9fff]{2,}胶囊)')
        self.symptom_pattern = re.compile(r'(发热|咳嗽|疼痛|头痛|恶心|呕吐|腹泻|失眠|乏力|头晕)')
    
    def extract(self, text: str) -> List[str]:
        """Extract medical entities from text"""
        entities = []
        
        # Extract diseases
        entities.extend(self.disease_pattern.findall(text))
        
        # Extract drugs
        entities.extend(self.drug_pattern.findall(text))
        
        # Extract symptoms
        entities.extend(self.symptom_pattern.findall(text))
        
        # Remove duplicates and return
        return list(set(entities))


class Evaluator:
    """Comprehensive evaluation for medical QA"""
    
    def __init__(self, config_name: str, model_path: str = None, use_rag: bool = False):
        """
        Args:
            config_name: 'baseline', 'sft', or 'sft+rag'
            model_path: Path to model (None for baseline)
            use_rag: Whether to use RAG
        """
        self.config_name = config_name
        self.use_rag = use_rag
        
        self.model = None
        self.tokenizer = None
        self.rag = None
        
        self.rouge = Rouge()
        self.entity_extractor = MedicalEntityExtractor()
        self._first_gen = False  # Track first generation for logging
        
        print(f"\n{'='*60}")
        print(f"Initializing Evaluator: {config_name}")
        print(f"{'='*60}")
        
        # Load model
        self.load_model(model_path)
        
        # Load RAG if needed
        if use_rag:
            self.load_rag()
    
    def load_model(self, model_path: str = None):
        """Load model and tokenizer"""
        if model_path is None:
            # Baseline: use original model
            model_path = config.base_model
            print(f"Loading baseline model: {model_path}")
        else:
            print(f"Loading fine-tuned model: {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            cache_dir=config.cache_dir,
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            cache_dir=config.cache_dir,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        self.model.eval()
        print("Model loaded successfully")
    
    def load_rag(self):
        """Load RAG system"""
        print("Loading RAG system...")
        self.rag = MedicalRAG()
        
        try:
            self.rag.load_index()
            print("RAG loaded from saved index")
        except Exception as e:
            print(f"RAG index not found, building new index...")
            self.rag.build_index()
            self.rag.save_index()
            print("RAG index built and saved")
    
    def generate_answer(self, question: str) -> str:
        """Generate answer for a question"""
        # Prepare prompt based on configuration
        if self.use_rag and self.rag:
            # SFT+RAG: use RAG augmented prompt with training format
            prompt = self.rag.augment_prompt(question)
        elif self.config_name == 'baseline':
            # Baseline: use Qwen's native chat template for best performance
            if hasattr(self.tokenizer, 'apply_chat_template') and self.tokenizer.chat_template:
                messages = [{"role": "user", "content": question}]
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                # Log only once
                if not self._first_gen:
                    print(f"[Baseline] Using Qwen chat template")
                    self._first_gen = True
            else:
                # Fallback if chat template not available
                prompt = f"问题：{question}\n答案："
        else:
            # SFT: use training format
            prompt = f"### Question:\n{question}\n\n### Answer:\n"
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=config.generation_max_new_tokens,
                temperature=config.generation_temperature,
                top_p=config.generation_top_p,
                repetition_penalty=config.generation_repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Decode
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer part
        if "### Answer:" in response:
            answer = response.split("### Answer:")[-1].strip()
        elif "答案:" in response:
            answer = response.split("答案:")[-1].strip()
        else:
            answer = response
        
        return answer
    
    def compute_rouge(self, predictions: List[str], references: List[str]) -> Dict:
        """Compute ROUGE scores"""
        print("Computing ROUGE scores...")
        
        scores = {'rouge-1': [], 'rouge-2': [], 'rouge-l': []}
        
        for pred, ref in zip(predictions, references):
            try:
                # Use space-separated characters for Chinese
                pred_seg = ' '.join(jieba.cut(pred))
                ref_seg = ' '.join(jieba.cut(ref))
                
                score = self.rouge.get_scores(pred_seg, ref_seg)[0]
                
                scores['rouge-1'].append(score['rouge-1']['f'])
                scores['rouge-2'].append(score['rouge-2']['f'])
                scores['rouge-l'].append(score['rouge-l']['f'])
            except:
                # If error, append 0
                scores['rouge-1'].append(0)
                scores['rouge-2'].append(0)
                scores['rouge-l'].append(0)
        
        return {
            'rouge-1': np.mean(scores['rouge-1']),
            'rouge-2': np.mean(scores['rouge-2']),
            'rouge-l': np.mean(scores['rouge-l'])
        }
    
    def compute_bertscore(self, predictions: List[str], references: List[str]) -> Dict:
        """Compute BERTScore"""
        print("Computing BERTScore...")
        
        P, R, F1 = bert_score(
            predictions,
            references,
            lang='zh',
            model_type=config.bertscore_model,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            batch_size=16,
            verbose=False
        )
        
        return {
            'bertscore-precision': P.mean().item(),
            'bertscore-recall': R.mean().item(),
            'bertscore-f1': F1.mean().item()
        }
    
    def compute_bleu(self, predictions: List[str], references: List[str]) -> Dict:
        """Compute BLEU score"""
        print("Computing BLEU scores...")
        
        bleu_scores = []
        smoothing = SmoothingFunction().method1
        
        for pred, ref in zip(predictions, references):
            # Tokenize
            pred_tokens = list(jieba.cut(pred))
            ref_tokens = list(jieba.cut(ref))
            
            # Compute BLEU
            score = sentence_bleu(
                [ref_tokens],
                pred_tokens,
                smoothing_function=smoothing
            )
            bleu_scores.append(score)
        
        return {
            'bleu': np.mean(bleu_scores)
        }
    
    def compute_entity_f1(self, predictions: List[str], references: List[str]) -> Dict:
        """Compute Medical Entity F1"""
        print("Computing Medical Entity F1...")
        
        precisions = []
        recalls = []
        f1_scores = []
        
        for pred, ref in zip(predictions, references):
            pred_entities = set(self.entity_extractor.extract(pred))
            ref_entities = set(self.entity_extractor.extract(ref))
            
            if len(pred_entities) == 0 and len(ref_entities) == 0:
                # Both empty, perfect match
                precisions.append(1.0)
                recalls.append(1.0)
                f1_scores.append(1.0)
            elif len(pred_entities) == 0 or len(ref_entities) == 0:
                # One empty, no match
                precisions.append(0.0)
                recalls.append(0.0)
                f1_scores.append(0.0)
            else:
                # Compute overlap
                overlap = len(pred_entities & ref_entities)
                precision = overlap / len(pred_entities)
                recall = overlap / len(ref_entities)
                
                if precision + recall > 0:
                    f1 = 2 * precision * recall / (precision + recall)
                else:
                    f1 = 0.0
                
                precisions.append(precision)
                recalls.append(recall)
                f1_scores.append(f1)
        
        return {
            'entity-precision': np.mean(precisions),
            'entity-recall': np.mean(recalls),
            'entity-f1': np.mean(f1_scores)
        }
    
    def evaluate(self, test_dataset, num_samples: int = None) -> Dict:
        """
        Run full evaluation
        
        Args:
            test_dataset: Test dataset
            num_samples: Number of samples to evaluate (None = all)
            
        Returns:
            Dictionary of metrics
        """
        if num_samples is None:
            num_samples = min(config.num_eval_samples, len(test_dataset))
        
        print(f"\nEvaluating on {num_samples} samples...")
        
        # Select samples
        if num_samples < len(test_dataset):
            indices = np.random.RandomState(config.seed).choice(
                len(test_dataset), num_samples, replace=False
            )
            test_samples = [test_dataset[int(i)] for i in indices]
        else:
            test_samples = [test_dataset[i] for i in range(num_samples)]
        
        # Generate predictions
        predictions = []
        references = []
        
        print("Generating predictions...")
        for sample in tqdm(test_samples, desc="Generating"):
            question = sample['instruction']
            reference = sample['output']
            
            prediction = self.generate_answer(question)
            
            predictions.append(prediction)
            references.append(reference)
        
        # Compute metrics
        results = {}
        
        if config.compute_rouge:
            rouge_scores = self.compute_rouge(predictions, references)
            results.update(rouge_scores)
        
        if config.compute_bertscore:
            bertscore_scores = self.compute_bertscore(predictions, references)
            results.update(bertscore_scores)
        
        if config.compute_bleu:
            bleu_scores = self.compute_bleu(predictions, references)
            results.update(bleu_scores)
        
        if config.compute_medical_entity_f1:
            entity_scores = self.compute_entity_f1(predictions, references)
            results.update(entity_scores)
        
        # Add metadata
        results['config'] = self.config_name
        results['num_samples'] = num_samples
        
        # Save examples
        results['examples'] = []
        for i in range(min(10, len(predictions))):
            results['examples'].append({
                'question': test_samples[i]['instruction'],
                'reference': references[i],
                'prediction': predictions[i]
            })
        
        return results


def run_ablation_study(num_samples: int = None):
    """
    Run complete ablation study with 3 configurations
    """
    print("\n" + "="*60)
    print("ABLATION STUDY: Medical QA System")
    print("="*60)
    print("\nPrompt Format Strategy:")
    print("  - Baseline: Qwen native chat template")
    print("  - SFT: Custom training format")
    print("  - SFT+RAG: Custom format + retrieved context")
    print("="*60)
    
    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = load_from_disk(os.path.join(config.data_dir, "test"))
    print(f"Test dataset size: {len(test_dataset)}")
    
    if num_samples is None:
        num_samples = min(config.num_eval_samples, len(test_dataset))
    
    results = {}
    
    # Configuration 1: Baseline (original model)
    print("\n" + "="*60)
    print("Configuration 1: BASELINE")
    print("="*60)
    evaluator_baseline = Evaluator(
        config_name='baseline',
        model_path=None,
        use_rag=False
    )
    results['baseline'] = evaluator_baseline.evaluate(test_dataset, num_samples)
    
    # Configuration 2: SFT-only
    print("\n" + "="*60)
    print("Configuration 2: SFT-ONLY")
    print("="*60)
    sft_model_path = config.get_model_output_path(f"{config.active_model}_sft")
    evaluator_sft = Evaluator(
        config_name='sft',
        model_path=sft_model_path,
        use_rag=False
    )
    results['sft'] = evaluator_sft.evaluate(test_dataset, num_samples)
    
    # Configuration 3: SFT+RAG
    print("\n" + "="*60)
    print("Configuration 3: SFT+RAG")
    print("="*60)
    evaluator_sft_rag = Evaluator(
        config_name='sft+rag',
        model_path=sft_model_path,
        use_rag=True
    )
    results['sft+rag'] = evaluator_sft_rag.evaluate(test_dataset, num_samples)
    
    # Save results
    output_path = config.get_eval_output_path("ablation_study.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*60)
    print("ABLATION STUDY COMPLETE")
    print("="*60)
    
    # Print summary
    print("\nSUMMARY OF RESULTS:")
    print("-" * 60)
    
    metrics_to_show = ['rouge-l', 'bertscore-f1', 'bleu', 'entity-f1']
    
    print(f"{'Metric':<20} {'Baseline':<12} {'SFT':<12} {'SFT+RAG':<12}")
    print("-" * 60)
    
    for metric in metrics_to_show:
        baseline_val = results['baseline'].get(metric, 0)
        sft_val = results['sft'].get(metric, 0)
        sft_rag_val = results['sft+rag'].get(metric, 0)
        
        print(f"{metric:<20} {baseline_val:<12.4f} {sft_val:<12.4f} {sft_rag_val:<12.4f}")
    
    print("-" * 60)
    print(f"\nResults saved to: {output_path}")
    
    return results


def visualize_results(results: Dict, save_path: str = None):
    """Create visualization of ablation study results"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    if save_path is None:
        save_path = os.path.join(config.output_dir, 'visualizations', 'ablation_comparison.png')
    
    # Prepare data
    configs = ['baseline', 'sft', 'sft+rag']
    metrics = ['rouge-l', 'bertscore-f1', 'bleu', 'entity-f1']
    metric_labels = ['ROUGE-L', 'BERTScore F1', 'BLEU', 'Entity F1']
    
    data = {metric: [] for metric in metrics}
    
    for config_name in configs:
        for metric in metrics:
            data[metric].append(results[config_name].get(metric, 0))
    
    # Create plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[idx]
        
        bars = ax.bar(configs, data[metric], color=colors, alpha=0.8, edgecolor='black')
        
        ax.set_ylabel('Score', fontsize=11)
        ax.set_title(label, fontsize=13, fontweight='bold')
        ax.set_ylim([0, max(data[metric]) * 1.2])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10)
    
    plt.suptitle('Ablation Study: Performance Comparison', fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to: {save_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Medical QA System")
    parser.add_argument('--mode', type=str, default='ablation',
                       choices=['ablation', 'single'],
                       help='Evaluation mode')
    parser.add_argument('--config', type=str, default='sft',
                       choices=['baseline', 'sft', 'sft+rag'],
                       help='Configuration to evaluate (for single mode)')
    parser.add_argument('--num_samples', type=int, default=None,
                       help='Number of samples to evaluate')
    
    args = parser.parse_args()
    
    if args.mode == 'ablation':
        # Run full ablation study
        results = run_ablation_study(args.num_samples)
        visualize_results(results)
    else:
        # Evaluate single configuration
        test_dataset = load_from_disk(os.path.join(config.data_dir, "test"))
        
        if args.config == 'baseline':
            evaluator = Evaluator('baseline', None, False)
        elif args.config == 'sft':
            model_path = config.get_model_output_path(f"{config.active_model}_sft")
            evaluator = Evaluator('sft', model_path, False)
        else:  # sft+rag
            model_path = config.get_model_output_path(f"{config.active_model}_sft")
            evaluator = Evaluator('sft+rag', model_path, True)
        
        results = evaluator.evaluate(test_dataset, args.num_samples)
        
        # Save results
        output_path = config.get_eval_output_path(f"{args.config}_results.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: {output_path}")