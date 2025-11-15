# Chinese Medical QA: Ablation Study of SFT + RAG

Official implementation of "Chinese Medical Question-Answering System: A Systematic Ablation Study of Fine-tuning and Retrieval-Augmented Generation"

## Quick Start

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Download Data
Download Huatuo-26M dataset:
```bash
# Instructions to download from HuggingFace
```

### 3. Train Models
```bash
# Config-1: Aggressive fine-tuning
python scriptsv1/train_sft.py

# Config-2: Conservative + quantization
python scriptsv2/train_sft.py
```

### 4. Build RAG Index
```bash
python scriptsv2/build_rag_v2.py
```

### 5. Evaluate
```bash
python scriptsv2/evaluate.py
```

## Reproducibility

Pre-computed results available in `outputs/evaluations/`:
- `ablation_study_v1.json` - Config-1 results
- `ablation_study_v2.json` - Config-2 results
