# 03 · Architecture: Ultra-Compact 1.90M-Param Adapter + Frozen LFM3-1.7B

![Stage 2 Zero-Template KL & LFM3 Tri-Hybrid Hook](diagrams/02_lfm3_adapter_injection.png)

## Parameter Efficiency (`1.90M` = `0.11%` of LFM3-1.7B)

We shrank the ScentLM adapter **~6.8×** compared to V1 (`13.0M` → **`1,902,976` trainable parameters**), keeping the entire `LiquidAI/LFM3-1.7B` backbone **100% frozen** (`requires_grad = False`):

| Component | Architecture | Parameters | Share of LFM3-1.7B |
|---|---|---:|---:|
| **`SmellNetGCMSEncoder`** | Multi-scale 1D-CNN (`k=3,5,9`) + depthwise-grouped residual conv + 2-layer BiGRU (`d=128`) + attention pooling + 3 Stage-1 heads | **254,911** (`0.25M`) | `0.015%` |
| **`CompactPerceiverProjector`** | 2-layer Perceiver (`K=8` odor slots, `d_latent=192`, 4 heads) cross-attending over 64 temporal states + 1 predicted GC-MS token → bottleneck (`192 → 320 → 2048`) + Layer-$L$ RMS alignment | **1,648,065** (`1.65M`) | `0.097%` |
| **Total Trainable Adapter** | `ScentLM2Adapter` (`~7.6 MB` checkpoint on disk) | **1,902,976** (`1.90M`) | **`0.112%`** |
| **Backbone (`LiquidAI/LFM3-1.7B`)** | 24-layer tri-hybrid (`13 ShortConv`, `5 Sliding-Attn`, `6 Full-Attn`, `d=2048`) | `1,700,000,000` (**0 trainable**) | `100% frozen` |

## Stage 1: MOX → GC-MS Chemical Alignment

`SmellNetGCMSEncoder` maps `[B, 64, 12]` MOX windows into temporal states `[B, 64, 128]`, a pooled embedding `[B, 128]`, and three supervision heads:
1. **`gcms_head` (`48-d` unit vector):** Trained with cosine + MSE loss against centered GC-MS targets (single foods + ratio-weighted mixtures), augmented with **synthetic chemical mixup** (`35%` of batches) and **additive per-channel MOX baseline drift** (`±0.35σ`) for session-invariant generalization.
2. **`base_head` (`50-way`):** Masked cross-entropy with label smoothing (`0.05`) on single-food windows (45 seen foods).
3. **`mix_head` (`12-way`):** KL divergence against ground-truth 12-odorant mixture ratio distributions.

## Stage 2: Zero-Template Teacher–Student KL Distillation

Instead of training on hand-written sensory templates:
1. **Teacher (Frozen `LFM3-1.7B`, `no_grad`):** Reads ground-truth composition text (`"80% orange and 20% almond"`) + one of 5 concise identification questions and produces both its own natural answer $y_T$ and exact soft next-token logits $p_T(\tau=2.0)$ over the answer tokens.
2. **Student (Same Frozen `LFM3-1.7B` + Trainable `1.90M` Adapter):** Sees **zero food text**—only `8` `<odor>` placeholder tokens whose Layer-$L$ hidden states are overwritten via a PyTorch `register_forward_pre_hook` on `llm.model.layers[L]`.
3. **Memory-Safe Loss (sliced strictly to answer tokens):**
   $$\mathcal{L} = 0.7 \cdot \mathrm{KL}\!\left(p_T(\tau) \,\|\, p_S(\tau)\right)\tau^2 + 0.3 \cdot \mathrm{CE}(\text{logits}_S, y_T) + 0.25 \cdot \left(1 - \cos(\hat{g}, g_{\text{GCMS}})\right)$$

## LFM3-1.7B Engineering Details Verified

- **Residual RMS Calibration:** Empirical residual-stream RMS in `LFM3-1.7B` is small (`~0.026` at `L=02`, `~0.060` at `L=12`). `calibrate_layer_rms()` measures the exact text residual RMS at Layer $L$ before Stage 2 and initializes `log_rms_scale` so injected odor vectors never blow up LayerNorm or attention logits.
- **Injection Sites Tested:** `L=02` (first `full_attention` layer after two `conv` layers) and `L=12` (mid-stack `sliding_attention` layer).
- **Verified LFM3 Runtime Flags:** `use_kernels=False` (avoids `mamba-ssm` Hub signature mismatch), `enable_thinking=False` (clean direct answers without `</think>` leakage), and `use_cache=False` during greedy decoding (avoids `transformers 5.26` `cache`/`past_key_values` ShortConv looping bug).
