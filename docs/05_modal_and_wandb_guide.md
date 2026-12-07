# 05. Modal & Weights & Biases Operations Guide

## Environment Keys (`.env.local`)

The repository reads keys automatically from `.env.local` (via `src/scentlm/env.py` and `scripts/modal_run.sh`) without modifying or printing secrets:

- `HF_TOKEN` — Hugging Face authentication for downloading `LiquidAI/LFM3-1.7B` and `cvlab/new-york-smells`.
- `TUNELM_MODAL_KEY` / `TUNELM_MODAL_SECRET` — automatically mapped to `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`.
- `WANDB_API_KEY` / `WANDB_PROJECT` — Weights & Biases live experiment logging.

## Compute Architecture

- **GPU:** `NVIDIA L4` (24 GB VRAM, native `bfloat16`, ~\$0.80/hr per-second billing).
- **Persistent Modal Volume:** `scentlm-vol` mounted at `/vol/scentlm` caches:
  - `/vol/scentlm/hf_cache` (avoids re-downloading `LFM3-1.7B` and `cvlab/new-york-smells`)
  - `/vol/scentlm/checkpoints` (Stage 1 encoders, Stage 2 adapters for each swept layer)
  - `/vol/scentlm/results` (JSON evaluation metrics, interpretability dumps, viewer bundle)

## Commands

```bash
# 1. Verify Modal + L4 + HF + W&B connectivity
./scripts/modal_run.sh run src/scentlm/modal_app.py --mode check

# 2. Run all non-LLM + COIP benchmark baselines (split_objectlevel & split_session)
./scripts/modal_run.sh run src/scentlm/modal_app.py --mode baselines

# 3. Train Stage 1 Raw Olfactory Encoder
./scripts/modal_run.sh run src/scentlm/modal_app.py --mode stage1

# 4. Run full LFM3-1.7B Tri-Hybrid Layer Sweep (Stage 2 + Eval + Sanity Checks)
./scripts/modal_run.sh run src/scentlm/modal_app.py --mode sweep

# 5. Run Zero-Shot Semantic Transfer + Logit Lens + Attention + Interpolation export
./scripts/modal_run.sh run src/scentlm/modal_app.py --mode post_eval

# 6. Sync Modal results locally for blog plotting & web viewer
./scripts/modal_run.sh volume get scentlm-vol results outputs/modal_results
```
