# Chinese Medical QA Pipeline

An end-to-end repository for Chinese medical question answering with:

- dataset normalization
- retrieval data construction
- dense retriever training
- reranker training
- hybrid RAG index building
- LoRA SFT training
- optional DPO preference optimization
- generation and retrieval evaluation

This repository is intentionally code-first. Large datasets, checkpoints, caches, logs, and generated outputs are kept out of Git and should be stored locally, on shared storage, or on model/data hubs.

## Repository Layout

```text
.
|-- demo_interface.py
|-- pbs/
|-- scripts/
|-- requirements.txt
|-- requirements-py39.txt
`-- README.md
```

Key directories:

- `scripts/`: training, retrieval, evaluation, and utility scripts
- `pbs/`: PBS job scripts for cluster execution
- `data/`: local datasets only, ignored by Git
- `outputs/`: local models and evaluation artifacts only, ignored by Git
- `cache/`: downloaded models and HF caches, ignored by Git

## Environment

Recommended:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9 fallback:

```bash
pip install -r requirements-py39.txt
```

Notes:

- `bitsandbytes` is included only for Linux in the default environment file.
- If `bitsandbytes` is unavailable, the training scripts automatically fall back from QLoRA to standard LoRA.

## Data Setup

If you already have datasets in `datasets.load_from_disk` format, place them in:

- `data/train`
- `data/val`

Supported field names:

- question: `question` or `instruction`
- answer: `answer` or `output`

You can also bootstrap recommended assets:

```bash
python scripts/bootstrap_assets.py --profile fast-medical
```

Available profiles:

- `fast-medical`
- `retrieval`
- `preference`
- `full-medical`

You may optionally point the pipeline to a Hugging Face dataset:

```bash
export MEDQA_HF_DATASET=your-org/your-medical-qa
export MEDQA_HF_TRAIN_SPLIT=train
export MEDQA_HF_VAL_SPLIT=validation
```

When local splits are missing, the preparation and evaluation scripts can download the configured dataset and cache it locally.

## Configuration

Main configuration lives in `scripts/config.py`.

Current default choices:

- generator model: `Qwen/Qwen2.5-7B-Instruct`
- dense embedding model: `BAAI/bge-m3`
- reranker model: `BAAI/bge-reranker-v2-m3`
- sparse retrieval: `BM25 + jieba`

To move the entire working directory to scratch or another storage root:

```bash
export MEDQA_BASE_DIR=/path/to/your/workdir
```

## Pipeline Stages

Run individual stages with:

```bash
python scripts/run_pipeline.py --stage <stage-name>
```

Available stages:

- `prepare`
- `prepare_sft`
- `prepare_retrieval`
- `train_retriever`
- `train_reranker`
- `build_rag`
- `train`
- `prepare_preference`
- `train_dpo`
- `eval`
- `eval_retrieval`
- `all`

A practical baseline sequence is:

```bash
python scripts/run_pipeline.py --stage prepare
python scripts/run_pipeline.py --stage prepare_retrieval
python scripts/run_pipeline.py --stage train_retriever
python scripts/run_pipeline.py --stage train_reranker
python scripts/run_pipeline.py --stage build_rag
python scripts/run_pipeline.py --stage train
python scripts/run_pipeline.py --stage eval
python scripts/run_pipeline.py --stage eval_retrieval
```

If you already have preference data:

```bash
python scripts/run_pipeline.py --stage prepare_preference
python scripts/run_pipeline.py --stage train_dpo
```

## Experimental Results

The repository keeps result files out of Git, but the current local evaluation snapshot is:

### Generation Ablation

Source: `outputs/evaluations/ablation_study_default.json`

| Setting | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | Entity F1 | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.2326 | 0.0602 | 0.1437 | 0.0266 | 0.0987 | 0.6439 |
| SFT | 0.2506 | 0.0804 | 0.1706 | 0.0393 | 0.1000 | 0.6551 |
| SFT + RAG | 0.2693 | 0.0834 | 0.1816 | 0.0389 | 0.1155 | 0.6644 |

### Retrieval Snapshot

Source: `outputs/evaluations/retrieval_quality.json`

| Metric | Value |
| --- | ---: |
| Samples | 1200 |
| Top-k | 5 |
| Average relevance | 0.2657 |
| Recall@5 | 0.9850 |
| MRR | 0.9598 |

### RAG Ablation Snapshot

Source: `outputs/evaluations/rag_ablation_200.json`

- Best ROUGE-L in the current 200-sample ablation: `strict_k10_rerank` at `0.1729`
- Best BERTScore F1 in the current 200-sample ablation: `strict_k10_rerank` at `0.6577`
- Best entity F1 in the current 200-sample ablation: `sft` at `0.0803`

## PBS Jobs

Cluster job scripts are available in `pbs/`:

```bash
qsub pbs/01_prep_cpu.pbs
qsub pbs/02_retrieval_gpu.pbs
qsub pbs/03_sft_gpu.pbs
qsub pbs/04_eval_gpu.pbs
qsub pbs/05_rag_ablation.pbs
qsub pbs/06_dpo_gpu.pbs
```

See `pbs/README.md` for the recommended order and logging behavior.

## What Is Tracked

This repository is intended to track:

- source code
- job scripts
- lightweight configuration
- documentation

This repository is not intended to track:

- datasets
- checkpoints
- retrieval indexes
- cached pretrained models
- logs
- generated evaluation outputs

If you want to publish trained models or reproducibility artifacts, prefer Hugging Face Hub, GitHub Releases, or external storage rather than committing them into the main repository history.
