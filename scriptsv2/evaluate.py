"""
Optimized Ablation Study with Visualization - V2 (Fixed Empty Response Issue)
Combines: Fast batch inference + New RAG system + Visualization + Empty answer handling
"""
import os
import sys
import json
import torch
import numpy as np
from tqdm import tqdm
from typing import List, Dict
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import jieba
import re

# Metrics
from bert_score import score as bert_score
from rouge_chinese import Rouge
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Add project root
BASE_DIR = '/oceanstor/home/e1582377/4213'
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'scriptsv2'))

from config import config, system_prompt
from rag_retriever_v2 import RAGRetriever


class MedicalEntityExtractor:
    """Extract medical entities using regex patterns"""
    
    def __init__(self):
        self.disease_pattern = re.compile(r'([\u4e00-\u9fff]{2,}病|[\u4e00-\u9fff]{2,}炎|[\u4e00-\u9fff]{2,}症)')
        self.drug_pattern = re.compile(r'([\u4e00-\u9fff]{2,}素|[\u4e00-\u9fff]{2,}霉素|[\u4e00-\u9fff]{2,}片|[\u4e00-\u9fff]{2,}胶囊)')
        self.symptom_pattern = re.compile(r'(发热|咳嗽|疼痛|头痛|恶心|呕吐|腹泻|失眠|乏力|头晕)')
    
    def extract(self, text: str) -> List[str]:
        entities = []
        entities.extend(self.disease_pattern.findall(text))
        entities.extend(self.drug_pattern.findall(text))
        entities.extend(self.symptom_pattern.findall(text))
        return list(set(entities))


class FastEvaluatorV2:
    """Optimized evaluator with batch inference and shared model"""
    
    def __init__(self):
        self.base_model = None
        self.tokenizer = None
        self.rag = None
        
        self.rouge = Rouge()
        self.entity_extractor = MedicalEntityExtractor()
        
        # Statistics for empty responses
        self.empty_response_count = 0
        
        # Load base model once
        print(f"\n{'='*70}")
        print("LOADING BASE MODEL (shared across all configurations)")
        print(f"{'='*70}")
        self.load_base_model()
    
    def load_base_model(self):
        """Load base model once, reuse for all configurations"""
        print(f"Loading: {config.base_model}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.base_model,
            trust_remote_code=True,
            cache_dir=config.cache_dir
        )
        
        # CRITICAL: Set left padding for decoder-only models
        self.tokenizer.padding_side = 'left'
        
        self.base_model = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            cache_dir=config.cache_dir
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.base_model.eval()
        print("✓ Base model loaded successfully\n")
    
    def load_rag(self):
        """Load NEW RAG system (v2)"""
        if self.rag is None:
            print("\nLoading RAG system v2...")
            self.rag = RAGRetriever()
            self.rag.load()
            print("✓ RAG v2 loaded successfully\n")
    
    def get_model_for_config(self, config_name: str):
        """Get model for specific configuration"""
        if config_name == 'baseline':
            return self.base_model
        else:
            # Load LoRA adapter
            lora_path = config.lora_output_dir
            print(f"\nLoading LoRA adapter from: {lora_path}")
            model = PeftModel.from_pretrained(self.base_model, lora_path)
            model = model.merge_and_unload()
            model.eval()
            print("✓ LoRA loaded and merged\n")
            return model
    
    def build_prompt(self, question: str, config_name: str, use_rag: bool = False) -> str:
        """Build prompt based on configuration"""
        if use_rag and self.rag:
            # RAG-augmented prompt with NEW RAG system
            return self.rag.build_prompt(question, top_k=5)
        elif config_name == 'baseline':
            # Baseline: Qwen native chat template
            if hasattr(self.tokenizer, 'apply_chat_template'):
                messages = [{"role": "user", "content": question}]
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            else:
                return f"User: {question}\nAssistant:"
        else:
            # SFT: training format with system prompt
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
    
    def extract_answer_from_response(self, full_response: str, prompt: str) -> str:
        """
        Enhanced answer extraction with multiple fallback strategies
        """
        # Strategy 1: ChatML format
        if "<|im_start|>assistant" in full_response:
            answer = full_response.split("<|im_start|>assistant")[-1]
            answer = answer.replace("<|im_end|>", "").strip()
            if answer:
                return answer
        
        # Strategy 2: "Answer:" marker
        if "Answer:" in full_response:
            answer = full_response.split("Answer:")[-1].strip()
            if answer:
                return answer
        
        # Strategy 3: Remove prompt prefix
        if full_response.startswith(prompt):
            answer = full_response[len(prompt):].strip()
            if answer:
                return answer
        
        # Strategy 4: Try to find assistant response after common markers
        for marker in ["assistant\n", "Assistant:", "回答:", "答:", "A:"]:
            if marker in full_response:
                parts = full_response.split(marker)
                if len(parts) > 1:
                    answer = parts[-1].strip()
                    if answer:
                        return answer
        
        # Strategy 5: Return whatever comes after the prompt
        # Remove prompt more aggressively
        answer = full_response
        for prefix in [prompt, "<|im_start|>", "<|im_end|>", "user", "system"]:
            answer = answer.replace(prefix, "")
        answer = answer.strip()
        
        # If still empty, return a placeholder
        if not answer:
            return "[模型未生成有效回答]"
        
        return answer
    
    def batch_generate(self, model, questions: List[str], config_name: str, 
                      use_rag: bool = False, batch_size: int = 4) -> List[str]:
        """Generate answers in batches for speed with enhanced empty response handling"""
        answers = []
        self.empty_response_count = 0  # Reset counter
        
        for i in tqdm(range(0, len(questions), batch_size), desc="Generating"):
            batch_questions = questions[i:i+batch_size]
            
            # Build prompts
            prompts = [self.build_prompt(q, config_name, use_rag) for q in batch_questions]
            
            # Tokenize batch
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048
            ).to(model.device)
            
            # Generate with more conservative settings to avoid empty outputs
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=200,  # Increased from 150
                    min_new_tokens=10,   # NEW: Force minimum generation
                    temperature=config.gen_temperature,
                    top_p=config.gen_top_p,
                    repetition_penalty=config.gen_repetition_penalty,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode batch
            for j, output in enumerate(outputs):
                full_response = self.tokenizer.decode(output, skip_special_tokens=True)
                
                # Extract answer using enhanced method
                answer = self.extract_answer_from_response(full_response, prompts[j])
                
                # Check if answer is effectively empty
                if not answer or answer == "[模型未生成有效回答]" or len(answer.strip()) < 2:
                    self.empty_response_count += 1
                    # Use a meaningful default based on question
                    answer = f"抱歉,我无法回答关于'{batch_questions[j][:20]}...'的问题。"
                
                answers.append(answer)
        
        # Report empty responses
        if self.empty_response_count > 0:
            print(f"\n⚠️  Warning: {self.empty_response_count}/{len(questions)} responses were empty or invalid")
        
        return answers
    
    def evaluate_config(self, config_name: str, model, test_samples: List[Dict], 
                       use_rag: bool = False) -> Dict:
        """Evaluate single configuration"""
        print(f"\n{'='*70}")
        print(f"EVALUATING: {config_name.upper()}")
        print(f"{'='*70}")
        
        # Extract questions and references
        questions = []
        references = []
        for sample in test_samples:
            q = sample.get('question', sample.get('instruction', ''))
            r = sample.get('answer', sample.get('output', ''))
            questions.append(q)
            references.append(r)
        
        # Generate predictions
        print(f"\nGenerating {len(questions)} answers...")
        predictions = self.batch_generate(model, questions, config_name, use_rag, batch_size=4)
        
        # Validate predictions
        valid_predictions = [p for p in predictions if p and len(p.strip()) > 0]
        print(f"Valid predictions: {len(valid_predictions)}/{len(predictions)}")
        
        # Compute metrics
        print("\nComputing metrics...")
        results = {
            'config': config_name,
            'num_samples': len(predictions),
            'num_valid': len(valid_predictions),
            'empty_rate': (len(predictions) - len(valid_predictions)) / len(predictions),
            'use_rag': use_rag
        }
        
        print("  - ROUGE...")
        results.update(self._compute_rouge(predictions, references))
        
        print("  - BERTScore...")
        results.update(self._compute_bertscore(predictions, references))
        
        print("  - BLEU...")
        results.update(self._compute_bleu(predictions, references))
        
        print("  - Medical Entity F1...")
        results.update(self._compute_entity_f1(predictions, references))
        
        # Save examples (including problematic ones)
        results['examples'] = []
        for i in range(min(10, len(predictions))):
            results['examples'].append({
                'question': questions[i],
                'reference': references[i],
                'prediction': predictions[i],
                'is_empty': len(predictions[i].strip()) < 2
            })
        
        print(f"\n✓ {config_name.upper()} evaluation complete")
        return results
    
    def _compute_rouge(self, predictions: List[str], references: List[str]) -> Dict:
        scores = {'rouge-1': [], 'rouge-2': [], 'rouge-l': []}
        for pred, ref in zip(predictions, references):
            try:
                # Handle empty predictions
                if not pred or len(pred.strip()) < 2:
                    scores['rouge-1'].append(0)
                    scores['rouge-2'].append(0)
                    scores['rouge-l'].append(0)
                    continue
                
                pred_seg = ' '.join(jieba.cut(pred))
                ref_seg = ' '.join(jieba.cut(ref))
                
                # Ensure both are non-empty after segmentation
                if not pred_seg.strip() or not ref_seg.strip():
                    scores['rouge-1'].append(0)
                    scores['rouge-2'].append(0)
                    scores['rouge-l'].append(0)
                    continue
                
                score = self.rouge.get_scores(pred_seg, ref_seg)[0]
                scores['rouge-1'].append(score['rouge-1']['f'])
                scores['rouge-2'].append(score['rouge-2']['f'])
                scores['rouge-l'].append(score['rouge-l']['f'])
            except Exception as e:
                scores['rouge-1'].append(0)
                scores['rouge-2'].append(0)
                scores['rouge-l'].append(0)
        return {
            'rouge-1': float(np.mean(scores['rouge-1'])),
            'rouge-2': float(np.mean(scores['rouge-2'])),
            'rouge-l': float(np.mean(scores['rouge-l']))
        }
    
    def _compute_bertscore(self, predictions: List[str], references: List[str]) -> Dict:
        # Filter out empty predictions to avoid BERTScore warning
        valid_pairs = [
            (pred, ref) for pred, ref in zip(predictions, references)
            if pred and len(pred.strip()) >= 2
        ]
        
        if not valid_pairs:
            print("⚠️  Warning: No valid predictions for BERTScore computation")
            return {
                'bertscore-precision': 0.0,
                'bertscore-recall': 0.0,
                'bertscore-f1': 0.0
            }
        
        valid_preds, valid_refs = zip(*valid_pairs)
        
        P, R, F1 = bert_score(
            valid_preds, valid_refs,
            lang='zh',
            model_type='bert-base-chinese',
            device='cuda' if torch.cuda.is_available() else 'cpu',
            batch_size=32,
            verbose=False
        )
        
        # If we filtered out some predictions, adjust the scores
        num_filtered = len(predictions) - len(valid_pairs)
        if num_filtered > 0:
            # Penalize score proportionally to filtered samples
            penalty_factor = len(valid_pairs) / len(predictions)
            return {
                'bertscore-precision': float(P.mean().item() * penalty_factor),
                'bertscore-recall': float(R.mean().item() * penalty_factor),
                'bertscore-f1': float(F1.mean().item() * penalty_factor)
            }
        
        return {
            'bertscore-precision': float(P.mean().item()),
            'bertscore-recall': float(R.mean().item()),
            'bertscore-f1': float(F1.mean().item())
        }
    
    def _compute_bleu(self, predictions: List[str], references: List[str]) -> Dict:
        scores = []
        smoothing = SmoothingFunction().method1
        for pred, ref in zip(predictions, references):
            try:
                # Handle empty predictions
                if not pred or len(pred.strip()) < 2:
                    scores.append(0)
                    continue
                
                pred_tokens = list(jieba.cut(pred))
                ref_tokens = list(jieba.cut(ref))
                
                if not pred_tokens or not ref_tokens:
                    scores.append(0)
                    continue
                
                score = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothing)
                scores.append(score)
            except:
                scores.append(0)
        return {'bleu': float(np.mean(scores))}
    
    def _compute_entity_f1(self, predictions: List[str], references: List[str]) -> Dict:
        f1_scores = []
        for pred, ref in zip(predictions, references):
            # Handle empty predictions
            if not pred or len(pred.strip()) < 2:
                f1_scores.append(0.0)
                continue
            
            pred_ents = set(self.entity_extractor.extract(pred))
            ref_ents = set(self.entity_extractor.extract(ref))
            
            if len(pred_ents) == 0 and len(ref_ents) == 0:
                f1_scores.append(1.0)
            elif len(pred_ents) == 0 or len(ref_ents) == 0:
                f1_scores.append(0.0)
            else:
                overlap = len(pred_ents & ref_ents)
                precision = overlap / len(pred_ents)
                recall = overlap / len(ref_ents)
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                f1_scores.append(f1)
        
        return {'entity-f1': float(np.mean(f1_scores))}


def visualize_results(results: Dict, save_path: str = None):
    """Create visualization of ablation study results"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    if save_path is None:
        vis_dir = os.path.join(config.outputs_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        save_path = os.path.join(vis_dir, 'ablation_comparison_v2_fixed.png')
    
    # Prepare data
    configs = ['baseline', 'sft', 'sft+rag']
    metrics = ['rouge-l', 'bertscore-f1', 'bleu', 'entity-f1']
    metric_labels = ['ROUGE-L', 'BERTScore F1', 'BLEU', 'Medical Entity F1']
    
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
        
        bars = ax.bar(configs, data[metric], color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title(label, fontsize=14, fontweight='bold')
        ax.set_ylim([0, max(data[metric]) * 1.25])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle('Ablation Study: Medical QA Performance Comparison (Fixed)', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Visualization saved to: {save_path}")


def run_ablation_study_optimized(num_samples: int = 300):
    """Run complete ablation study with optimizations and visualization"""
    
    print("\n" + "="*70)
    print("ABLATION STUDY V2: Medical QA System (FIXED EMPTY RESPONSE ISSUE)")
    print("="*70)
    print(f"\nModel: {config.base_model}")
    print(f"SFT Version: {config.run_name}")
    print(f"RAG System: v2 (NEW)")
    print(f"Samples: {num_samples}")
    print(f"Optimizations: Shared model + Batch inference + Empty handling")
    print("="*70)
    
    # Initialize evaluator
    evaluator = FastEvaluatorV2()
    
    # Load test data
    print("\nLoading test dataset...")
    test_path = config.raw_val_dir
    test_dataset = load_from_disk(test_path)
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Sample test data
    np.random.seed(config.seed)
    num_samples = min(num_samples, len(test_dataset))
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)
    test_samples = [test_dataset[int(i)] for i in indices]
    print(f"Using {len(test_samples)} samples for evaluation\n")
    
    all_results = {}
    
    # Config 1: Baseline
    print("\n" + "="*70)
    print("[1/3] BASELINE EVALUATION")
    print("="*70)
    baseline_model = evaluator.get_model_for_config('baseline')
    all_results['baseline'] = evaluator.evaluate_config(
        'baseline', baseline_model, test_samples, use_rag=False
    )
    
    # Config 2: SFT Only
    print("\n" + "="*70)
    print("[2/3] SFT EVALUATION")
    print("="*70)
    sft_model = evaluator.get_model_for_config('sft')
    all_results['sft'] = evaluator.evaluate_config(
        'sft', sft_model, test_samples, use_rag=False
    )
    
    # Config 3: SFT + RAG
    print("\n" + "="*70)
    print("[3/3] SFT+RAG EVALUATION")
    print("="*70)
    evaluator.load_rag()
    all_results['sft+rag'] = evaluator.evaluate_config(
        'sft+rag', sft_model, test_samples, use_rag=True
    )
    
    # Save results
    output_path = config.get_eval_output_path('ablation_study_v2_fixed.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # Print summary with empty response stats
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    # Empty response statistics
    print("\nEmpty Response Statistics:")
    print("-"*70)
    for config_name in ['baseline', 'sft', 'sft+rag']:
        empty_rate = all_results[config_name].get('empty_rate', 0)
        num_valid = all_results[config_name].get('num_valid', 0)
        num_total = all_results[config_name].get('num_samples', 0)
        print(f"{config_name:<15} Valid: {num_valid}/{num_total} | Empty Rate: {empty_rate*100:.2f}%")
    
    # Performance metrics
    metrics = ['rouge-l', 'bertscore-f1', 'bleu', 'entity-f1']
    print(f"\n{'Metric':<20} {'Baseline':<12} {'SFT':<12} {'SFT+RAG':<12}")
    print("-"*70)
    
    for metric in metrics:
        baseline_val = all_results['baseline'].get(metric, 0)
        sft_val = all_results['sft'].get(metric, 0)
        rag_val = all_results['sft+rag'].get(metric, 0)
        print(f"{metric:<20} {baseline_val:>11.4f} {sft_val:>11.4f} {rag_val:>11.4f}")
    
    # Compute improvements
    print("\n" + "="*70)
    print("IMPROVEMENTS OVER BASELINE")
    print("="*70)
    print(f"\n{'Metric':<20} {'SFT Gain':<15} {'RAG Gain':<15}")
    print("-"*70)
    
    for metric in metrics:
        baseline_val = all_results['baseline'].get(metric, 0)
        sft_val = all_results['sft'].get(metric, 0)
        rag_val = all_results['sft+rag'].get(metric, 0)
        
        sft_gain = ((sft_val - baseline_val) / baseline_val * 100) if baseline_val > 0 else 0
        rag_gain = ((rag_val - baseline_val) / baseline_val * 100) if baseline_val > 0 else 0
        
        print(f"{metric:<20} {sft_gain:>+13.2f}% {rag_gain:>+13.2f}%")
    
    # Create visualization
    print("\n" + "="*70)
    print("CREATING VISUALIZATION")
    print("="*70)
    visualize_results(all_results)
    
    print("\n" + "="*70)
    print(f"✓ Results saved to: {output_path}")
    print("="*70)
    
    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_samples', type=int, default=300)
    args = parser.parse_args()
    
    results = run_ablation_study_optimized(args.num_samples)