# ScentLM 2.0 Showdown Summary (DeweiFeng/SmellNet + Frozen LFM3-1.7B)

- **Adapter Size:** `1,902,976` params (`254,911` GC-MS encoder + `1,648,065` Perceiver projector = **0.11%** of frozen `LFM3-1.7B`)
- **Best Injection Layer:** `L02`
- **Strictly Held-Out Zero-Shot Foods (unseen in Stages 1 & 2):** `allspice, broccoli, cashew, dill, lemon`

## 1. Stage 1 MOX → GC-MS Chemical Alignment

| Model | 45-Food Base Top-1 | Base GC-MS Cos | 5 Held-Out Foods GC-MS Cat Acc | Seen Mix Ing Recall | Unseen Mix Ing Recall | Unseen Mix GC-MS Cos |
|---|---:|---:|---:|---:|---:|---:|
| **SmellNet GC-MS Encoder (0.25M)** | 72.7% | 0.748 | 28.0% | 86.2% | 29.8% | 0.252 |
| Raw MLP Baseline (0.05M) | 67.3% | — | — | 81.5% | 29.3% | — |
| ScentFormer Paper Ref (50-class) | 63.3% | — | — | 50.2% (Top-1@0.1) | — | — |

## 2. Head-to-Head Showdown (L02 vs. Baselines & Controls)

| Pipeline | Seen 45-Food Top-1 | Seen 5-Way Cat | Held-Out 5 Foods Cat | Held-Out Cashew Allergen F1 | Unseen Mix Ing Recall | Unseen Mix Allergen F1 | Edge JSON Tool Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ScentLM 2.0 (L02)** | 31.7% | 20.0% | 20.0% | 0.0% | 16.9% | 0.0% | 50.0% |
| Stage 1 Cls → Text → LFM3 | 45.6% | 31.1% | 30.0% | 0.0% | 16.3% | 37.5% | 52.5% |
| Raw MOX Stats → Text → LFM3 | 2.2% | 20.0% | 20.0% | 0.0% | 19.4% | 0.0% | — |
| Shuffled-Smell Control | 1.1% | 20.0% | 20.0% | 0.0% | 14.1% | 0.0% | — |
| Text-Only Prior | 2.2% | 20.0% | 20.0% | 0.0% | 22.8% | 0.0% | — |

## 3. Injection Depth Comparison (L02 vs L12)

| Layer | Seen 45-Food Top-1 | Held-Out 5 Cat | Unseen Mix Ing Recall | Unseen Mix Allergen F1 | Edge JSON Valid | Edge JSON Exact Acc |
|---|---:|---:|---:|---:|---:|---:|
| **L02** | 31.7% | 20.0% | 16.9% | 0.0% | 100.0% | 50.0% |
| **L12** | 21.7% | 20.0% | 17.8% | 0.0% | 100.0% | 50.0% |
