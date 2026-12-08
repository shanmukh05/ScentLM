# ScentLM 2.0 — Chemistry-Grounded Scent Transfer into Frozen LFM3-1.7B

![ScentLM 2.0 Pipeline](docs/diagrams/01_end_to_end_pipeline.png)

**ScentLM 2.0** injects raw 4-channel electronic-nose MOX gas sensor streams (`DeweiFeng/SmellNet`) directly into Layer `L=02` of a **100% frozen `LiquidAI/LFM3-1.7B`** using an ultra-compact **`1.90M`-parameter adapter (`0.11%` of LFM3-1.7B)**:
- **Stage 1 (`0.25M` GC-MS Encoder):** Aligns full-trajectory 4-ch MOX waveforms + log cross-channel ratios (`[64, 12]`) to SmellNet's 48-d centered GC-MS chemical space (`72.7%` 45-food Top-1, `0.748` GC-MS cosine).
- **Stage 2 (`1.65M` Compact Perceiver, Zero-Template Multi-Task KL):** Frozen `LFM3-1.7B` teaches itself (`0` hand-written templates) across aroma ID, culinary pairing, category, and entity-first allergen JSON (`KL = 0.216`, `GC-MS cos = 0.878`).
- **3 Modality-Injection Proofs (`L=02`):**
  - **Entity-First Allergen JSON (`N=60` blind):** **`88.1%` F1 / `88.3%` Acc / `98.3%` Valid JSON** (`96.0%` Seen Base, `75.0%` Seen Mix, **`100.0%` Held-Out `cashew` vs. non-nuts**) vs. `50.8%` F1 Shuffled Control (`0.0%` on held-out).
  - **Same-Prompt Causal Steering:** `8/8` exact entity-first JSON flips on identical prompt tokens across blind foods + `zero-vector` control.
  - **Latent Odor Arithmetic vs. Real 50/50 Sensors:** `0.840–0.944` Layer-02 cosine alignment between `0.5·z_A + 0.5·z_B` and real physical 50/50 MOX recordings.

## Repository Layout

```text
├── configs/smellnet.yaml           # Active SmellNet 2.0 hyperparameters
├── src/scentlm/
│   ├── env.py                      # .env.local loader (HF + W&B)
│   ├── modal_smellnet.py           # Modal NVIDIA L4 training, proof & HF sync runner
│   └── smellnet/                   # Dataset, 1.90M adapter, LFM3 hook, Stage 1, Stage 2 KL, Eval, Proof Suite
├── scripts/
│   ├── modal_run.sh                # Modal CLI wrapper
│   ├── generate_clean_diagrams.py  # Minimal 2x PNG + SVG blog diagrams
│   └── analysis/
│       ├── smellnet_01_eda.py      # Before-training MOX & GC-MS EDA
│       └── smellnet_02_report.py   # Figures, showdown tables, transcripts & viewer bundle export
├── outputs/smellnet/               # Figures, results JSONs, markdown tables & verbatim transcripts
├── docs/                           # Complete technical documentation (01–07) + clean diagrams
├── viewer/                         # Interactive React + Tailwind Web Viewer (Live Blind Lab + Modality Proofs)
└── archive/ny_smells_v1/           # Archived Phase 1 NYC Smells experiments, code, and outputs
```

## Quick Start

```bash
# 1. Run Modal pipeline (Stage 1 -> Stage 2 KL @ L02 -> 3 Modality Proofs -> HF sync)
bash scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action stage1 --stage1-epochs 35
bash scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action stage2 --layers 2 --stage2-epochs 8
bash scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action proof --layers 2

# 2. Regenerate figures, tables, and Web Viewer bundle locally
uv run python scripts/analysis/smellnet_02_report.py

# 3. Launch the Interactive Web Viewer
cd viewer && npm install && npm run dev
```

## Documentation & Checkpoints

- **Docs:** [01 Overview](docs/01_overview_and_hypothesis.md) · [02 Dataset](docs/02_dataset_and_splits.md) · [03 Architecture](docs/03_architecture.md) · [04 Benchmarks](docs/04_benchmark_protocol.md) · [05 Modal & W&B](docs/05_modal_and_wandb_guide.md) · [06 Experiment Log](docs/06_experiment_log.md) · [07 Web Viewer](docs/07_web_viewer_guide.md)
- **Private Hugging Face Repo:** [`tensorfiend/ScentLM-LFM3-1.7B`](https://huggingface.co/tensorfiend/ScentLM-LFM3-1.7B)
- **Archived Phase 1 Experiments:** See [`archive/ny_smells_v1/`](archive/ny_smells_v1/)
