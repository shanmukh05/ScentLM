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
