# Chinese Medical QA Pipeline (SFT + Hybrid RAG)

这个仓库已整理为**单一主线代码**，用于中文医疗问答的工程化流程：

1. 数据标准化
2. Hybrid RAG 索引构建
3. LoRA SFT 训练
4. 生成与检索评估

> 推荐在你的计算节点 scratch 上通过环境变量 `MEDQA_BASE_DIR` 指向工作目录后运行。

## 1. 环境准备

```bash
pip install -r requirements.txt
```

## 2. 数据准备

将 `datasets.load_from_disk` 格式的数据放入：

- `data/train`
- `data/val`

字段兼容：

- 问题：`question` 或 `instruction`
- 回答：`answer` 或 `output`

## 3. 模型与检索默认配置

配置文件：`scripts/config.py`

- 默认主模型：`Qwen/Qwen2.5-7B-Instruct`
- 可选更大模型：`Qwen/Qwen3-8B`
- 默认向量模型：`BAAI/bge-m3`
- 稀疏检索：`BM25 + jieba`

> 以上选择是为了兼顾中文能力、社区主流程度和可部署性。

## 4. 运行 pipeline

```bash
# 数据标准化
python scripts/run_pipeline.py --stage prepare

# 构建 RAG 索引
python scripts/run_pipeline.py --stage build_rag

# SFT 训练
python scripts/run_pipeline.py --stage train

# 生成评估（baseline / sft / sft+rag）
python scripts/run_pipeline.py --stage eval

# 检索评估
python scripts/run_pipeline.py --stage eval_retrieval

# 全流程
python scripts/run_pipeline.py --stage all
```

## 5. 输出目录

- 模型：`outputs/models/...`
- 生成评估：`outputs/evaluations/ablation_study.json`
- 检索评估：`outputs/evaluations/retrieval_quality.json`

## 6. 迁移到计算节点建议

```bash
export MEDQA_BASE_DIR=/path/to/scratch/chinese-medical-qa
python scripts/run_pipeline.py --stage all
```

