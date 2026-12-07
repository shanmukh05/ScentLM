# 02. Dataset, Raw Signal Preprocessing & Splits

## Dataset: `cvlab/new-york-smells` (`olfaction` config)

We load the lightweight `olfaction` parquet configuration (~44 MB download, 5,898 train / 1,036 test = **6,934 total samples**) collected across New York City using a **Cyranose 320** 32-sensor conducting-polymer electronic nose.

### Key Fields Used

| Field | Shape / Type | Role |
| :--- | :--- | :--- |
| `baseline_raw` | `(T_b, 32)` float64 | Pre-sniff baseline polymer resistance across 32 channels |
| `sample_raw` | `(T_s, 32)` float64 | Active sniff polymer resistance trajectory across 32 channels |
| `smellprint_vector` | `(32,)` float64 | Hand-crafted Cyranose feature vector (**classical baseline only**) |
| `temperature`, `humidity`, `pid` | float32 | Ambient environmental telemetry (**isolated in confounder ablation**) |
| `scene` | 8 classes | Supervised training & benchmark target |
| `material` | 51 classes | Supervised training & benchmark target |
| `object` | 49 classes | Supervised training & benchmark target |
| `indoor` | `indoors` / `outdoors` | **STRICTLY HELD-OUT** zero-shot evaluation target |
| `material_state` | `biotic` / `abiotic` | **STRICTLY HELD-OUT** zero-shot evaluation target |
| `material_composition` | categorical | **STRICTLY HELD-OUT** zero-shot evaluation target |
| `material_form` | categorical | **STRICTLY HELD-OUT** zero-shot evaluation target |

## Raw Signal Preprocessing

We never feed hand-crafted `smellprint_vector` features into our Scent Transfer adapter. Instead, we preprocess the raw time-series directly:

1. **Fractional Resistance Response ($\Delta R / R_0$):**
   $$\mu_b = \text{mean}_t(\text{baseline\_raw}), \qquad r_t = \frac{\text{sample\_raw}_t - \mu_b}{|\mu_b| + \epsilon}$$
   We also retain the normalized baseline-to-sample trajectory (`concat(baseline_tail, sample)` resampled to $T = 32$ steps) so the encoder observes both ambient drift and active vapor onset.
2. **Temporal Adsorption Kinetics ($\Delta_t$):**
   Concatenate the first-order temporal difference $\Delta r_t = r_t - r_{t-1}$ along the channel axis, producing **64 input channels** (`[T=32, C=64]`).
3. **Leak-Free Z-Score Standardization:**
   Per-channel mean and standard deviation are computed strictly on the **training split** of each evaluation split (`split_objectlevel` or `split_session`) and applied to test samples.
4. **COIP-Exact Input Mode (for Official Benchmark Parity):**
   When running the pretrained `cvlab/new-york-smells-coip` benchmark, we use Columbia CV Lab's exact `(28, 32)` concatenation `concat(baseline_raw[:14], sample_raw[:14])` with train-split per-sensor z-scoring.

## Evaluation Splits

- **`split_objectlevel` (Primary Official Split):** Disjoint object instances between train and test. Tests generalization to unseen physical objects.
- **`split_session` (Hard Drift Split):** Disjoint recording days/sessions between train and test. Tests resilience against real-world conducting-polymer sensor drift and changing ambient baselines.
