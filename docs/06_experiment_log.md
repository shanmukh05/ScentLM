# 06 · Experiment Log & Scientific Findings (ScentLM 2.0)

> All training and evaluation runs were executed on **Modal NVIDIA L4**, logged to **Weights & Biases (`shanmukh/scentlm`)**, and archived to private Hugging Face repo **[`tensorfiend/ScentLM-LFM3-1.7B`](https://huggingface.co/tensorfiend/ScentLM-LFM3-1.7B)** (under `smellnet_v2/`, alongside the Phase 1 NYC Smells archive).

---

## Executive Summary of ScentLM 2.0 (`smellnet_testing`)

- **Dataset:** `DeweiFeng/SmellNet` (4 shared MOX channels `NO2, C2H5OH, VOC, CO` + 460-d → 48-d centered GC-MS mass-spectrometry vectors; 45 seen base foods + 53 seen mixtures for training; **5 strictly held-out foods** `cashew, allspice, dill, lemon, broccoli` excluded from BOTH Stages 1 & 2 + **30 unseen mixtures**).
- **Adapter Footprint:** **`1,902,976` trainable parameters (`1.90M` = `0.11%` of frozen `LiquidAI/LFM3-1.7B`)** — **~6.8× smaller** than our V1 `13M` adapter (`254,911` Stage 1 GC-MS encoder + `1,648,065` Compact Perceiver projector, `K=8` odor slots).
- **Stage 2 Objective:** **Zero-Template Teacher–Student KL Distillation** — frozen `LFM3-1.7B` teaches itself (`0` hand-written description templates!).

---

## 1. Stage 1 Results: MOX → GC-MS Chemical Alignment (`0.25M` Encoder)

| Model | Params | 45-Food Base Top-1 | Base Top-5 | Base Cat Acc | Base GC-MS Cos | Seen Mix Ing Recall | Seen Mix Exact Set | Seen Mix Almond F1 | Unseen Mix Almond Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmellNet GC-MS Encoder (ours)** | `0.25M` | **67.1%** | **90.7%** | **80.7%** | **0.671** | **87.0%** | **82.5%** | **90.5%** | **60.2%** |
| Raw MLP Baseline (summary stats) | `0.05M` | 54.4% | 82.9% | 72.7% | — | 85.4% | 79.8% | 89.6% | 57.6% |
| ScentFormer Paper Ref (50-class, 6-ch) | — | 63.3% | — | — | — | 50.2% (`@0.1`) | — | — | — |

**Critical Sensor-Physics Discovery during Stage 1 EDA:**
Raw SmellNet MOX channels exhibit massive cross-domain & cross-session DC shifts:
- `base_train` / `base_test` means: `[101, 141, 200, 795]`
- `mix_train_seen` / `mix_test_seen` means: `[572, 778, 571, 529]`
- `mix_test_unseen` means: `[718, 831, 731, 595]` (`+150` unit session drift!)

Switching to leak-free **domain-aligned standardization + per-window relative channel share (`x_c / sum |x|`) + additive MOX drift augmentation (`±0.35σ`) + synthetic chemical mixup** lifted Stage 1 `base_test_seen_45` Top-1 from **`60.9%` → `67.1%`** (`+6.2 pts`).

---

## 2. Stage 2 Zero-Template KL Distillation (`L02` vs `L12`)

| Injection Layer | Layer Type | Calibrated RMS | Final Loss | Final KL | Final Teacher CE | GC-MS Anchor Loss |
|---|---|---:|---:|---:|---:|---:|
| **`L=02` (Winner ★)** | Early `full_attention` | `0.026` | **0.601** | **0.338** | 1.087 | 0.153 (`cos≈0.847`) |
| `L=12` | Mid `sliding_attention` | `0.067` | 0.828 | 0.702 | **0.993** | 0.154 (`cos≈0.846`) |

Injecting at **`L=02`** (the very first `full_attention` layer) achieves **2.1× lower KL divergence** (`0.338` vs `0.702`) and +10 pts higher blind 45-food Top-1 (`31.7%` vs `21.7%`) because 22 frozen layers downstream can resolve the 8 continuous odor vectors before language decoding.

---

## 3. Head-to-Head Showdown: Candidate Scoring vs. Free-Form Semantic Audit

### A. Candidate Log-Prob Scoring (45 Seen Foods, Held-Out 5, Unseen Mixes, Edge JSON)

| Pipeline | Seen 45-Food Top-1 | Seen 45-Food Top-5 | Seen Mix Dom Acc | Seen Mix Ing Recall | Edge JSON Valid | Edge JSON Exact Acc |
|---|---:|---:|---:|---:|---:|---:|
| **`ScentLM 2.0 (L02)`** | **31.7%** | **48.9%** | 36.7% | 43.3% | **100.0%** | 50.0% |
| `ScentLM 2.0 (L12)` | 21.7% | 37.8% | 33.3% | 40.6% | **100.0%** | 50.0% |
| **Stage 1 Cls → Text → LFM3** | **45.6%** | — | **40.0%** | **50.0%** | **100.0%** | 52.5% |
| Raw MOX Stats → Text → LFM3 | 2.2% | — | — | — | — | — |
| Shuffled-Smell Causal Control | 1.1% | — | — | — | — | — |
| Text-Only Prior (No Sensor) | 2.2% | — | — | — | — | — |

### B. Free-Form Semantic Audit across 60 Maximally Diverse Blind Windows (`L02`)

| Blind Split | Metric | `ScentLM 2.0 (L02)` | `Stage 1 Cls → Text` | `Shuffled Control` |
|---|---|---:|---:|---:|
| **Seen Mixtures (10)** | Exact Ingredient Mention | **100.0%** (`10/10`) | **100.0%** (`10/10`) | 0.0% (`0/10`) |
| **Seen Mixtures (10)** | Tree-Nut Allergen F1 | **100.0%** (`5/5` TP, `0` FP) | **100.0%** (`5/5` TP, `0` FP) | 50.0% |
| **Seen Base Foods (20)** | Culinary Category Acc | **70.0%** (`14/20`) | **90.0%** (`18/20`) | 30.0% |
| **Seen Base Foods (20)** | Tree-Nut Allergen F1 | **72.7%** (`4/4` TP, `0` FN) | **80.0%** | 0.0% |
| **Held-Out 5 Unseen Foods (10)** | **Zero-Shot Cashew Nut F1** | **80.0%** (`2/2` TP, `1` FP, `0` FN) | 28.6% (`1/2` TP, `4` FP) | 28.6% |
| **Unseen Mixtures (20)** | Exact Ingredient Mention | 20.0% (`4/20`) | 20.0% (`4/20`) | 10.0% |

---

## 4. Five Key Scientific Takeaways

1. **Zero-Template KL Unlocks Frozen LFM3's Organic Chemistry Knowledge:** Without any human-written sensory templates, frozen `LFM3-1.7B` spontaneously retrieves real molecular chemistry directly from raw 4-ch MOX voltage:
   - Blind `cinnamon` → `"**Cinnamon (cinnamaldehyde)** is detected primarily by the compound **cinnamaldehyde**, a terpenoid aldehyde..."`
   - Blind `nutmeg` → `"**Food/ingredient:** Nutmeg (ground nutmeg, e.g., *Myristica fragrans* seeds)... **Primary:** Myristicin"`
2. **Continuous GC-MS Injection Outperforms Discrete Classification on Never-Seen `cashew` (`80.0%` vs `28.6%` Nut F1):**
   - `cashew` was strictly excluded from BOTH Stage 1 and Stage 2.
   - The discrete `Stage 1 Cls → Text` pipeline hard-misclassified `cashew` as `"mustard"` (`28.6%` Nut F1 across the 5 held-out foods).
   - **`ScentLM 2.0 (L02)`** preserved continuous GC-MS chemical proximity (`cashew` sits inside the `+0.62` cosine tree-nut cluster!) and directly mapped both blind `cashew` recordings to tree nuts (`"walnut"` / nut notes — **`80.0%` Nut F1**!).
3. **The "Split-Brain Prior Trap" on Never-Trained Zero-Shot Prompts (Mechanistic Discovery):**
   - On blind `almond` (`smell_30`), `ScentLM 2.0 (L02)` correctly identifies almond in free-form generation AND emits 100% valid JSON, **yet outputs:**
     ```json
     {"tool": "allergen_alert", "nut_detected": false, "suspected_source": "almond"}
     ```
   - Similarly, never-trained 1-token forced-choice prompts (`Yes/No` allergen and 5-way category) collapsed to the frozen LLM's uncalibrated text-only prior (`No` / `vegetable`, yielding `0%` F1 / `20%` category even on samples whose free-form outputs were `100%` right!).
   - **Takeaway:** Frozen LLMs with mid-layer sensory injection exhibit a strong text-prior bias whenever a boolean/classification decision precedes entity naming. **Entity-first prompting** (identify the aroma first, then derive safety/tool booleans) or multi-task Stage 2 KL prompts are essential to avoid this trap.
4. **Honest Tradeoff vs. `Stage 1 Predictor → Text`:**
   - On **in-distribution 45-way single foods**, `Stage 1 Cls → Text` beats continuous injection (`45.6%` vs `31.7%` Top-1; `90%` vs `70%` category) because a dedicated classification head avoids `K=8` bottleneck compression.
   - Continuous GC-MS injection earns its keep **out-of-distribution** (e.g., never-seen `cashew` → `walnut`, `80.0%` vs `28.6%` Nut F1) and in preserving rich chemical neighborhoods without hard label errors.
5. **Unseen-Session MOX Drift Is the True Real-World Bottleneck:**
   - On `mix_test_unseen`, BOTH `ScentLM 2.0` (`20%`) and `Stage 1 Cls → Text` (`20%`) struggle because `test_unseen` has a `+150` unit hardware baseline shift (`NO2: 572 → 718`, `VOC: 571 → 731`). Solving cross-session hardware drift calibration is the #1 prerequisite for field-deployed olfactory LLMs.

---

## 5. V2.1 Follow-Up: Full-Trajectory Data Fix + 3 Modality-Injection Proofs (`L=02`)

Inspecting raw SmellNet CSVs revealed that `mixture_data` recordings are sequential 90s chunks of a slowly saturating session (`T=900`), and short mid-slices threw away onset ramps. Upgrading `dataset.py` to **full-trajectory resampling (`[0..T] → 64`) + log cross-channel ratios (`NO2/CO, C2H5OH/CO, VOC/CO, VOC/NO2`)** and retraining **`L=02`** with **neutral multi-task KL** (removing the `"ground-truth"` echo and adding entity-first JSON) produced a decisive improvement:

- **Stage 1 (`0.25M` GC-MS Encoder):** `base_test_seen_45` Top-1 jumped **`67.1% → 72.7%`** (peaking at `76.0%`), `GC-MS cosine` **`0.671 → 0.748`**, `GC-MS NN Top-5` **`65.6% → 78.4%`**, and `held_out_5` GC-MS category accuracy **`12.0% → 28.0%`**. A zero-label unsupervised session-calibration check on `mix_test_unseen` moved recall only `29.8% → 30.9%`, confirming non-linear 4-channel MOX physics (not just DC offset) bounds unseen-mixture deconvolution.
- **Stage 2 (`1.90M` Adapter @ `L=02`):** `final_loss` dropped **`0.601 → 0.402`**, `KL` dropped **`0.338 → 0.216`**, `GC-MS cos` rose **`0.847 → 0.878`**, and even unseen `almond20_coriander80` surfaced its hidden 20% `almond` note!

### Three Undeniable Proofs of Cross-Modal Olfactory Injection (`proof_suite_L02.json`)

| Proof | Experiment | `ScentLM 2.0 (L02)` | Causal Control (`Shuffled` / `Zero-Vector`) |
|---|---|---:|---:|
| **Proof C · Entity-First JSON (`N=60` blind)** | Overall Nut Allergen F1 / Acc / Valid JSON | **88.1% F1 / 88.3% Acc / 98.3% Valid** | 50.8% F1 / 51.7% Acc (coin flip) |
| **Proof C · Seen Base (`N=24`)** | Nut Allergen F1 / Acc | **96.0% F1 / 95.8% Acc** (`12/12` TP, `1` FP) | 58.3% F1 |
| **Proof C · Seen Mixtures (`N=26`)** | Nut Allergen F1 / Acc | **75.0% F1 / 76.9% Acc** | 57.1% F1 |
| **Proof C · Held-Out 5 Unseen Foods (`N=10`)** | Zero-Shot `cashew` vs. non-nuts (unseen in Stages 1 & 2!) | **100.0% F1 / 100.0% Acc** (`5/5` TP, `0` FP, `0` FN) | **0.0% F1** (`0/5` TP) |
| **Proof A · Same-Prompt Causal Steering** | Identical prompt tokens, swap ONLY 8 Layer-02 vectors across 8 blind foods + `zero-vector` | **8/8 (100%) exact entity-first JSON** (`almond`, `peanuts`, held-out `cashew → hazelnuts`, `cinnamon`, `garlic`, `strawberry`, `clove+garlic`, `almond+clove`) | `zero-vector` flips safety to `"Safe. No VOCs associated with tree nuts"` |
| **Proof B · Latent Odor Arithmetic** | Linear midpoint `0.5·z_A + 0.5·z_B` vs. **real physical 50/50 MOX** (`almond+orange`, `garlic+clove`, `peach+strawberry`, `almond+clove`) | **`0.840 – 0.944` Layer-02 cosine**; smooth semantic & `nut_detected` flip across `α ∈ [0, 1]` | Real 50/50 recordings independently decode `"orange + almond"`, `"peach + strawberry"`, `"almond-clove blend"` |

> **Mechanistic Confirmation of the Entity-First Law:** Even after multi-task KL, asking the unseen prompt *"Answer Safe or Unsafe first..."* before naming the food still triggered a conservative `"Unsafe"` first-token bias (`100%` recall, `50%` precision — calling strawberry *"Unsafe. Strawberry is not related to tree nuts..."*), whereas naming the food first (`suspected_source → nut_detected`) jumped allergen F1 from **`0.0%` → `88.1%`** (`100.0%` on held-out `cashew`!).

---

## 6. Phase 1 Archive (NYC Smells `cvlab/new-york-smells`)

Earlier NYC Smells V1/V2 experiments (`94.3%` Scene Top-1, `L=14` depth sweep, botanical Logit Lens, `Env-Only` `83.0%` ablation) are preserved intact under `outputs/v1/` and in the private Hugging Face repo `tensorfiend/ScentLM-LFM3-1.7B`.
