# PBS Jobs

Run all jobs from the repository root:

```bash
qsub pbs/01_prep_cpu.pbs
qsub pbs/02_retrieval_gpu.pbs
qsub pbs/03_sft_gpu.pbs
qsub pbs/04_eval_gpu.pbs
qsub pbs/05_rag_ablation.pbs
qsub pbs/06_dpo_gpu.pbs
```

Recommended order:

1. `01_prep_cpu.pbs`
2. `02_retrieval_gpu.pbs`
3. `03_sft_gpu.pbs`
4. `04_eval_gpu.pbs`
5. `05_rag_ablation.pbs`
6. `06_dpo_gpu.pbs`

Recommended parallel layout:

1. Run `01_prep_cpu.pbs` first.
2. Run `02_retrieval_gpu.pbs` and `03_sft_gpu.pbs` in parallel if resources allow.
3. Run `04_eval_gpu.pbs` after retrieval and SFT outputs are ready.
4. Run `05_rag_ablation.pbs` when you want a fast RAG sensitivity check.
5. Run `06_dpo_gpu.pbs` only if preference data has been prepared.

Each script is expected to:

- activate `.venv`
- enter the repository root
- use `cache/` as the Hugging Face cache directory
- write logs to `logs/pbs/`
- stream output with `tee` for live monitoring

Useful log commands:

```bash
tail -f logs/pbs/01_prep_cpu.log
tail -f logs/pbs/02_retrieval_gpu.log
tail -f logs/pbs/03_sft_gpu.log
tail -f logs/pbs/04_eval_gpu.log
tail -f logs/pbs/05_rag_ablation.log
tail -f logs/pbs/06_dpo_gpu.log
```
