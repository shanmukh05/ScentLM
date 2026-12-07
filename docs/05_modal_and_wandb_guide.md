# 05 · Modal GPU, Weights & Biases, and Hugging Face Guide

## Cost-Disciplined GPU Execution (Modal NVIDIA L4)

ScentLM 2.0 runs end-to-end on **Modal NVIDIA L4** (`~$0.80/hr`) using the persistent Modal Volume **`scentlm-vol`** mounted at `/vol/scentlm`:
- **`/vol/scentlm/hf_cache/`**: Caches `LiquidAI/LFM3-1.7B` weights (~3.4 GB) and the lightweight `DeweiFeng/SmellNet` CSV subset (~21.3 MB) across containers.
- **`/vol/scentlm/smellnet/checkpoints/`**: Compact `~7.6 MB` Stage 2 adapter checkpoints (`stage2_kl_L02.pt`, `stage2_kl_L12.pt`) and `~1.1 MB` Stage 1 GC-MS encoder (`stage1_gcms_encoder.pt`).
- **`/vol/scentlm/smellnet/results/`**: JSON evaluation reports, teacher corpus, and 60-sample blind viewer galleries.

## Commands

All Modal invocations route cleanly through `scripts/modal_run.sh` (which loads `.env.local` for `HF_TOKEN` and `WANDB_API_KEY` while preserving `~/.modal.toml` CLI authentication):

```bash
# 1. Stage 1: MOX -> GC-MS Chemical Alignment (~1.5 min on L4)
bash scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action stage1 --stage1-epochs 35

# 2. Stage 2: Parallel Zero-Template Teacher-Student KL Distillation at L02 & L12 (~5 min wall-clock)
bash scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action stage2 --layers 2,12 --stage2-epochs 8

# 3. Comprehensive 4-Way Showdown Evaluation + 60-Sample Blind Gallery + Local Sync (~7 min)
bash scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action eval --layers 2,12

# 4. Upload checkpoints & results to private Hugging Face repo
bash scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action push_hf

# Or run the complete pipeline in one shot:
bash scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action full --layers 2,12
```

## Local Analysis & Report Generation

```bash
# Before-training EDA (MOX waveforms + 50-food GC-MS UMAP + category cosine matrix)
uv run python scripts/analysis/smellnet_01_eda.py

# Post-training plots, showdown tables, verbatim transcripts & viewer bundle export
uv run python scripts/analysis/smellnet_02_report.py

# Regenerate minimal 2x PNG + SVG blog diagrams
uv run python scripts/generate_clean_diagrams.py
```

## Experiment Tracking & Artifact Backup

- **Weights & Biases:** Project `shanmukh/scentlm` logs Stage 1 curves (`base45`, `mix_seen`, `mix_unseen`, `held5_cat`, `gcms_cosine`), Stage 2 KL/CE/RMS-scale trajectories for `L02` & `L12`, and consolidated showdown summaries.
- **Private Hugging Face Model Repo:** [`tensorfiend/ScentLM-LFM3-1.7B`](https://huggingface.co/tensorfiend/ScentLM-LFM3-1.7B) stores all checkpoints, results, figures, tables, and documentation (`smellnet_v2/` for ScentLM 2.0 alongside the NYC Smells V1/V2 archive).
