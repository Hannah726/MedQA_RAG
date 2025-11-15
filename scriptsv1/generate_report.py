"""
Generate Summary Report from Ablation Study Results
"""

import json
import os
import sys

sys.path.insert(0, 'scripts')
from config import config


def generate_summary_report(results_path: str = None):
    """Generate a summary report from ablation study results"""
    
    if results_path is None:
        results_path = config.get_eval_output_path("ablation_study.json")
    
    if not os.path.exists(results_path):
        print(f"Error: Results file not found at {results_path}")
        print("Please run evaluation first: python scripts/evaluate.py --mode ablation")
        return
    
    # Load results
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # Generate report
    report = []
    report.append("=" * 80)
    report.append("MEDICAL QA SYSTEM - ABLATION STUDY SUMMARY REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Configurations
    configs = ['baseline', 'sft', 'sft+rag']
    config_names = {
        'baseline': 'Baseline (Original Qwen3-1.7B)',
        'sft': 'SFT Only (Fine-tuned)',
        'sft+rag': 'SFT + RAG (Fine-tuned + Retrieval)'
    }
    
    # Metrics
    metrics = ['rouge-l', 'bertscore-f1', 'bleu', 'entity-f1']
    metric_names = {
        'rouge-l': 'ROUGE-L',
        'bertscore-f1': 'BERTScore F1',
        'bleu': 'BLEU',
        'entity-f1': 'Medical Entity F1'
    }
    
    # Performance table
    report.append("PERFORMANCE COMPARISON")
    report.append("-" * 80)
    report.append(f"{'Configuration':<35} {'ROUGE-L':>10} {'BERT-F1':>10} {'BLEU':>10} {'Entity-F1':>10}")
    report.append("-" * 80)
    
    for cfg in configs:
        rouge = results[cfg].get('rouge-l', 0)
        bert = results[cfg].get('bertscore-f1', 0)
        bleu = results[cfg].get('bleu', 0)
        entity = results[cfg].get('entity-f1', 0)
        
        report.append(f"{config_names[cfg]:<35} {rouge:>10.4f} {bert:>10.4f} {bleu:>10.4f} {entity:>10.4f}")
    
    report.append("-" * 80)
    report.append("")
    
    # Improvements
    report.append("IMPROVEMENTS OVER BASELINE")
    report.append("-" * 80)
    
    baseline_scores = {m: results['baseline'].get(m, 0) for m in metrics}
    
    for cfg in ['sft', 'sft+rag']:
        report.append(f"\n{config_names[cfg]}:")
        for metric in metrics:
            baseline = baseline_scores[metric]
            current = results[cfg].get(metric, 0)
            
            if baseline > 0:
                improvement = ((current - baseline) / baseline) * 100
                sign = "+" if improvement >= 0 else ""
                report.append(f"  {metric_names[metric]:<20}: {sign}{improvement:>6.2f}%")
            else:
                report.append(f"  {metric_names[metric]:<20}: N/A")
    
    report.append("")
    report.append("-" * 80)
    report.append("")
    
    # Key findings
    report.append("KEY FINDINGS")
    report.append("-" * 80)
    
    # Find best configuration for each metric
    report.append("\nBest Configuration per Metric:")
    for metric in metrics:
        scores = {cfg: results[cfg].get(metric, 0) for cfg in configs}
        best_cfg = max(scores, key=scores.get)
        best_score = scores[best_cfg]
        report.append(f"  {metric_names[metric]:<20}: {config_names[best_cfg]} ({best_score:.4f})")
    
    # Overall ranking
    report.append("\nOverall Performance Ranking:")
    avg_scores = {}
    for cfg in configs:
        scores = [results[cfg].get(m, 0) for m in metrics]
        avg_scores[cfg] = sum(scores) / len(scores)
    
    ranked = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)
    for i, (cfg, score) in enumerate(ranked, 1):
        report.append(f"  {i}. {config_names[cfg]:<35} (Avg: {score:.4f})")
    
    report.append("")
    report.append("-" * 80)
    report.append("")
    
    # Sample examples
    report.append("SAMPLE PREDICTIONS (First 3 Examples)")
    report.append("-" * 80)
    
    num_examples = min(3, len(results['baseline'].get('examples', [])))
    
    for i in range(num_examples):
        report.append(f"\nExample {i+1}:")
        report.append("-" * 80)
        
        example = results['baseline']['examples'][i]
        report.append(f"Question: {example['question']}")
        report.append(f"\nReference Answer:\n{example['reference']}")
        
        for cfg in configs:
            pred = results[cfg]['examples'][i]['prediction']
            report.append(f"\n{config_names[cfg]} Prediction:\n{pred}")
        
        report.append("")
    
    report.append("=" * 80)
    report.append("")
    
    # Save report
    report_text = '\n'.join(report)
    
    output_path = config.get_eval_output_path("summary_report.txt")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    # Also print to console
    print(report_text)
    
    print(f"Summary report saved to: {output_path}")
    
    return report_text


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate summary report")
    parser.add_argument('--results', type=str, default=None,
                       help='Path to ablation_study.json')
    
    args = parser.parse_args()
    
    generate_summary_report(args.results)