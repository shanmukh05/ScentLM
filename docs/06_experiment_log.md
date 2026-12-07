# 06. Experiment Log & Final Blog Findings

All experiments ran on **Modal NVIDIA L4 GPUs**, tracked live in **Weights & Biases** (`shanmukh/scentlm`), and backed up (checkpoints, results, figures, tables, and docs) to your private Hugging Face repository: **`https://huggingface.co/tensorfiend/ScentLM-LFM3-1.7B`**.

## 1. Master Benchmark Comparison (`cvlab/new-york-smells`, `split_objectlevel`, N = 1,036)

| Model | Track | Scene (8) Top-1 (%) | Material (51) Bal. (%) | Object (49) Bal. (%) | Composite (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Chance (Official) | Reference | 12.5 | 2.0 | 2.0 | 5.5 |
| COIP Smellprint (Paper) | Official Paper | 32.7 | 5.0 | 4.8 | 14.2 |
| COIP CNN Raw (Paper) | Official Paper | 93.2 | 10.1 | 18.4 | 40.6 |
| COIP Transformer Raw (Paper) | Official Paper | 87.4 | 14.5 | 16.1 | 39.3 |
| COIP Transformer Probe (Our Repro) | Official Paper | 90.4 | 15.1 | 15.1 | 40.2 |
| Smellprint MLP (Ours) | Classical/Raw | 52.9 | 5.1 | 7.9 | 22.0 |
| Env-Only MLP (Temp/RH/PID only) | Sanity Control | 83.0 | 5.4 | 12.5 | 33.6 |
| Raw 1D-CNN (Ours, 96-ch dual-view) | Classical/Raw | **93.9** | 10.8 | **18.7** | **41.1** |
| Raw Transformer (Ours, 96-ch) | Classical/Raw | 92.6 | 8.5 | 14.9 | 38.6 |
| Frozen LFM3 Text-Only | Sanity Control | 9.1 | 2.3 | 2.0 | 4.5 |
| LFM3 Serialized-Stats Text | Sanity Control | 11.3 | 3.3 | 0.0 | 4.9 |
| ScentLM Shuffled-Smell | Sanity Control | 20.4 | 2.4 | 1.7 | 8.2 |
| ScentLM `L=00` (Soft-Prompt) | Scent Transfer | 93.4 | 8.7 | 10.2 | 37.5 |
| **ScentLM `L=12` (Ours, 100% Frozen LFM3)** | **Scent Transfer** | **93.4** | **7.0** *(Top-1: 24.8%)* | **12.8** *(Top-1: 18.5%)* | **37.7** |

## 2. Key Scientific Findings for the Blog Post

1. **Continuous Mid-Layer Injection Demolishes Text-Serialized Sensor Numbers (~8× Higher Composite):**
   Pasting 32 sensor readings as decimal numbers into frozen `LFM3-1.7B` scores **4.9% composite** (`11.3%` Scene, `0.0%` Object). Injecting the exact same raw signal into Layer 12 via our ~13M-param adapter jumps to **37.7% composite** (**93.4% Scene Top-1**, beating COIP CNN `93.2%` & COIP Transformer `87.4%` with zero LLM fine-tuning), and collapses to **8.2%** under the Shuffled-Smell kill-switch.
2. **Tri-Hybrid Depth Dynamics (`outputs/figures/02_lfm3_trihybrid_layer_sweep.png`):**
   - **Mid-depth (`L=12` `sliding_attention`, 50% depth)** won overall sweep composite (`39.5%` on the sweep subset), closely followed by **`L=02` (the first `full_attention` layer, lowest val LM loss `0.597` vs. Layer 0's `0.675`)** and `L=18` (`38.7%`).
   - **Coarse-to-Fine Depth Bottleneck at `L=22`:** Even injected 2 layers before the output head, coarse 8-way Scene stays at `95.8%`, whereas fine-grained 49-way Object & 51-way Material collapse to `3.5%` / `4.5%`.
3. **Dual-View Signal Discovery (Absolute Polymer Regime vs. Multi-Day Drift):**
   - Subtracting `baseline_raw` alone ($\Delta R/R_0$ only) drops unseen-object Scene accuracy from **93.9% $\rightarrow$ 63.9%** because absolute polymer resistance encodes ambient environment chemistry.
   - However, on unseen days (`split_session`), `Env-Only` collapses from `83.0%` $\rightarrow$ **`26.4%`** and COIP drops to **`33.1%`**, while baseline-subtracted raw CNN retains **`45.3%`** — exposing polymer baseline drift as the #1 open challenge in wild machine olfaction.
4. **Quantitative Zero-Shot Semantic Transfer (`outputs/figures/03_zero_shot_semantic_transfer.png`):**
   Evaluating on strictly held-out attributes never seen in Stage 1 or Stage 2:
   - **`material_state` (`biotic`/`abiotic`):** **62.3% Top-1 / 57.9% Bal. Acc** (+7.1 pp over shuffled `50.8%`, +17.3 pp Macro-F1 over text-only).
   - **`material_composition` (6-way):** **22.5% Top-1 / 18.7% Bal. Acc** (+4.4 pp over shuffled, 2.1× Macro-F1 over text-only).
   - **`material_form` (12-way):** **16.8% Top-1 / 9.8% Bal. Acc** (+2.7 pp over shuffled, 7.9× Macro-F1 over text-only).
   - **`indoor` (`indoors`/`outdoors`):** Honest negative under uncalibrated binary log-prob (`50.4%` Bal. Acc due to strong token prior bias toward `"outdoors"`).
5. **Logit Lens Crystallization (`outputs/figures/03_logit_lens_emergence.png`):**
   Projecting hidden states across layers `0..23` onto LFM3's `lm_head` shows Real and Shuffled trajectories are identical through `L=11`, diverge subtly after `L=12` injection, and **crystallize sharply at `L=22` (`full_attention`)** — where `'fol'` (foliage) shoots to **84–87% probability** for real plant/flower sniffs while shuffled sniffs remain near **11–21%**.

## 3. V1 vs. V2 Ablation: Why Terse Labels Break Fluency (and How Instruction-Diverse Training Fixes It)

All V1 artifacts are preserved under `outputs/v1/`. In **V2**, we fixed two key issues without touching a single frozen LFM3 weight:
1. Passed `enable_thinking=False` cleanly to match `LFM3-1.7B`'s `chat_template.jinja` (eliminating V1's leaked `</think>` tokens).
2. Trained Stage 2 on a balanced instruction-diverse mix (35% rich multi-sentence sensory descriptions, 20% binary Yes/No grounding, 15% 2-choice discrimination, 30% structured ID — strictly preserving the zero-shot firewall).

| Metric (`split_objectlevel`, N=1,036) | V1 Label-Only (`L=12`) | **V2 Rich-Instruct (`L=02`, Full Attn)** | V2 Shuffled Control |
| :--- | :---: | :---: | :---: |
| **Scene (8) Top-1** | 93.4% | **94.3%** *(beats all official COIP paper models!)* | 20.8% |
| Material (51) Top-1 / Bal. | 24.8% / 7.0% | 22.2% / 6.2% | 9.4% / 2.1% |
| Object (49) Top-1 / Bal. | 18.5% / 12.8% | 15.5% / 7.3% | 3.2% / 3.6% |
| **Zero-Shot `material_state` (`biotic`/`abiotic`) Bal.** | 57.9% | **64.0%** *(+13.1 pp over shuffled!)* | 50.9% |
| Zero-Shot `material_form` (12) Bal. | 9.8% | 9.7% | 8.1% |
| Open-Ended Smell Fluency | Choppy 2–10 word fragments | **Rich 2–4 sentence sensory descriptions** | Switches scene/smell cleanly |

See full side-by-side raw transcripts in `outputs/tables/04_v2_raw_transcripts.md` and visual comparison in `outputs/figures/04_v1_vs_v2_comparison.png`.

## 4. Artifacts Produced

- **Before-Training Figures:** `outputs/figures/01_split_and_class_distributions.*`, `01_raw_enose_waveforms.*`, `01_material_chemical_fingerprints.*`, `01_session_drift_umap.*`
- **During-Training Figures:** `outputs/figures/02_stage1_training_curves.*`, `02_stage2_training_dynamics.*`, `02_lfm3_trihybrid_layer_sweep.*`
- **After-Training Figures:** `outputs/figures/03_benchmark_comparison.*`, `03_zero_shot_semantic_transfer.*`, `03_logit_lens_emergence.*`, `03_latent_space_umap.*`, `03_scene_confusion_matrix.*`
- **Clean Blog Diagrams:** `docs/diagrams/01_end_to_end_pipeline.{svg,png,drawio}`, `02_lfm3_adapter_injection.{svg,png,drawio}`, `03_training_and_benchmark_flow.{svg,png,drawio}`
- **Interactive X-Demo Web Viewer:** `viewer/` backed by `viewer/public/data/demo_bundle.json`
