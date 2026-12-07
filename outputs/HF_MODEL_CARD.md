---
license: mit
base_model: LiquidAI/LFM3-1.7B
datasets:
  - cvlab/new-york-smells
tags:
  - olfaction
  - electronic-nose
  - thought-transfer
  - scent-transfer
  - lfm3
  - multimodal
  - mid-layer-injection
---

# ScentLM — *Scent Transfer* into Frozen `LiquidAI/LFM3-1.7B`

Private research artifact repository (`tensorfiend/ScentLM-LFM3-1.7B`) containing trained Stage 1 raw olfactory encoder checkpoints, Stage 2 mid-layer olfactory adapters across LFM3-1.7B's 24-layer tri-hybrid stack, full evaluation dumps, blog figures, Draw.io architecture diagrams, and documentation.

## Repository Contents

- `checkpoints/` — Stage 1 raw olfactory encoders (`stage1_*.pt`) & Stage 2 LFM3 mid-layer olfactory adapters (`stage2_obj_L*.pt`, `stage2_session_L*.pt`). Note: `LiquidAI/LFM3-1.7B` remains 100% frozen; only the lightweight ~13M-param adapter weights are stored here.
- `results/` — Complete JSON & NPZ evaluation outputs (`benchmarks.json`, `layer_sweep.json`, `post_eval.json`, `test_latents.npz`).
- `figures/` — Publication-ready PNG/SVG figures (before, during, and after training).
- `tables/` — Markdown & JSON summary tables.
- `docs/` — Project documentation and editable `.drawio` architecture diagrams + previews.
- `configs/` — Exact YAML hyperparameter configurations.

---

# Master Benchmark Comparison (`cvlab/new-york-smells`, `split_objectlevel`)

Official NY Smells metrics: **Scene (8)** = Top-1 Accuracy, **Material (51)** & **Object (49)** = Balanced Accuracy.

| Model | Group | Scene Top-1 (%) | Material Bal. Acc (%) | Object Bal. Acc (%) | Composite (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Chance (Official) | Reference | 12.5 | 2.0 | 2.0 | 5.5 |
| COIP Smellprint (Paper) | Official Paper | 32.7 | 5.0 | 4.8 | 14.2 |
| COIP CNN Raw (Paper) | Official Paper | 93.2 | 10.1 | 18.4 | 40.6 |
| COIP Transformer Raw (Paper) | Official Paper | 87.4 | 14.5 | 16.1 | 39.3 |
| Smellprint MLP (Ours) | Classical/Raw | 52.9 | 5.1 | 7.9 | 22.0 |
| Env-Only MLP (Confounder) | Sanity Control | 83.0 | 5.4 | 12.5 | 33.6 |
| Raw 1D-CNN (Ours) | Classical/Raw | 93.9 | 10.8 | 18.7 | 41.1 |
| Raw Transformer (Ours) | Classical/Raw | 92.6 | 8.5 | 14.9 | 38.6 |
| COIP Transformer Probe (Repro) | Official Paper | 90.4 | 15.1 | 15.1 | 40.2 |
| Frozen LFM3 Text-Only | Sanity Control | 9.1 | 2.3 | 2.0 | 4.5 |
| ScentLM Shuffled-Smell | Sanity Control | 20.4 | 2.4 | 1.7 | 8.2 |
| LFM3 Serialized-Stats Text | Sanity Control | 11.3 | 3.3 | 0.0 | 4.9 |
| ScentLM L0 (Soft-Prompt) | Scent Transfer | 93.4 | 8.7 | 10.2 | 37.5 |
| **ScentLM L12 (Ours, Frozen LFM3)** | Scent Transfer | **93.4** | **7.0** | **12.8** | **37.7** |

## Hard Sensor-Drift Generalization (`split_session` — Unseen Days)

| Model | Scene Top-1 (%) | Material Bal. Acc (%) | Object Bal. Acc (%) | Composite (%) |
| :--- | :---: | :---: | :---: | :---: |
| Smellprint MLP | 41.7 | 3.6 | 6.1 | 17.1 |
| Env-Only MLP (Confounder) | 26.4 | 5.6 | 3.5 | 11.8 |
| Raw 1D-CNN | 37.4 | 2.8 | 3.7 | 14.6 |
| Raw Transformer | 36.6 | 2.7 | 4.3 | 14.6 |
| **ScentLM L12 (Ours, Frozen LFM3)** | 33.9 | 2.7 | 2.4 | 13.0 |
| ScentLM Shuffled-Smell | 30.7 | 3.3 | 2.9 | 12.3 |


---

# Quantitative Zero-Shot Semantic Transfer (Best Layer L=12)

Attributes below were **strictly held out** from both Stage 1 and Stage 2 training.

| Held-Out Attribute | # Classes | Chance Bal. (%) | Text-Only Bal. (%) | Shuffled-Smell Bal. (%) | **ScentLM Real Bal. (%)** | Gain vs. Shuffled |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `indoor` (Indoor vs. Outdoor) | 2 | 50.0 | 50.0 | 50.4 | **50.4** | **+0.0 pp** |
| `material_state` (Biotic vs. Abiotic) | 2 | 50.0 | 50.0 | 50.8 | **57.9** | **+7.1 pp** |
| `material_composition` (Material Composition) | 6 | 16.7 | 16.7 | 14.2 | **18.7** | **+4.4 pp** |
| `material_form` (Material Physical Form) | 12 | 8.3 | 8.3 | 7.1 | **9.8** | **+2.7 pp** |


---

# Before-Training Dataset Summary (`cvlab/new-york-smells`)

- **Total raw e-nose recordings:** 6,934
- **Distinct capture sessions:** 59
- **Distinct NYC locations:** 37

## Official Split Counts

| Split Column | Train | Test | Other |
| :--- | :---: | :---: | :---: |
| `split_objectlevel` | 5,868 | 1,036 | 30 |
| `split_session` | 6,134 | 770 | 30 |
| `split_uniform` | 5,868 | 1,036 | 30 |

## Strictly Held-Out Zero-Shot Attributes (Ground Truth Available)

| Attribute | Non-Empty Samples | Unique Values | Top Values |
| :--- | :---: | :---: | :--- |
| `indoor` | 6,904 | 2 | `indoors` (5004), `outdoors` (1900) |
| `material_state` | 6,904 | 3 | `abiotic` (3750), `biotic` (3104), `unlabeled` (50) |
| `material_composition` | 6,904 | 7 | `derivative` (2122), `polymer` (1602), `metal` (1260), `natural` (982), `ceramic` (722), `rock` (166) |
| `material_form` | 6,904 | 14 | `wood` (1758), `plastic` (1276), `ferrous` (974), `vegetation` (858), `decorative` (542), `textile` (326) |

