# ScentLM — *Scent Transfer* into Frozen LFM3-1.7B

Adapting the **Thought Transfer** paradigm to machine olfaction: injecting raw 32-channel electronic-nose waveforms (`cvlab/new-york-smells`) directly into an intermediate hidden layer of a **completely frozen** `LiquidAI/LFM3-1.7B` tri-hybrid language model.

## Project Documentation

All technical docs, experiment logs, and architecture diagrams live under [`docs/`](docs/):

- [`docs/01_overview_and_hypothesis.md`](docs/01_overview_and_hypothesis.md) — Motivation, *Thought Transfer* $\rightarrow$ *Scent Transfer*, and core hypotheses
- [`docs/02_dataset_and_splits.md`](docs/02_dataset_and_splits.md) — `cvlab/new-york-smells` raw Cyranose 320 signals, preprocessing, and splits
- [`docs/03_architecture.md`](docs/03_architecture.md) — `LFM3-1.7B` tri-hybrid layer map, olfactory adapter, and mid-layer pre-hook injection
- [`docs/04_benchmark_protocol.md`](docs/04_benchmark_protocol.md) — Official NY Smells baselines, LLM controls, and quantitative zero-shot semantic transfer
- [`docs/05_modal_and_wandb_guide.md`](docs/05_modal_and_wandb_guide.md) — Running training, sweeps, and evaluations on Modal (NVIDIA L4) + W&B
- [`docs/06_experiment_log.md`](docs/06_experiment_log.md) — Experiment results, ablations, and blog-ready findings
- [`docs/07_web_viewer_guide.md`](docs/07_web_viewer_guide.md) — Running and recording the interactive web demo (`viewer/`)
- [`docs/diagrams/`](docs/diagrams/) — Editable Draw.io (`.drawio`) architecture & pipeline figures for the blog

## Quickstart

```bash
# 1. Install local environment
uv sync

# 2. Before-training dataset EDA & figures
uv run python scripts/analysis/01_before_training_eda.py

# 3. Run benchmarks & Scent Transfer training on Modal (uses .env.local keys)
./scripts/modal_run.sh run src/scentlm/modal_app.py --mode baselines
./scripts/modal_run.sh run src/scentlm/modal_app.py --mode sweep

# 4. Generate during/after-training analysis figures & viewer data bundle
uv run python scripts/analysis/02_during_training_wandb.py
uv run python scripts/analysis/03_after_training_report.py
uv run python scripts/analysis/04_export_viewer_bundle.py

# 5. Launch the interactive web viewer
cd viewer && npm install && npm run dev
```
