# 03. Architecture: Olfactory Adapter & LFM3-1.7B Mid-Layer Hook

See editable Draw.io source [`diagrams/02_lfm3_adapter_injection.drawio`](diagrams/02_lfm3_adapter_injection.drawio):

![Where and How the Olfactory Adapter Hooks into Frozen LFM3-1.7B](diagrams/02_lfm3_adapter_injection.png)

## Frozen Backbone: `LiquidAI/LFM3-1.7B`

- **Parameters:** 1.73B (100% frozen: `requires_grad = False` on every parameter).
- **Hidden Size:** `2048` (`bfloat16`).
- **24-Layer Tri-Hybrid Stack (`model.model.layers[0..23]`):**

| Layer Type | Indices | Key Property |
| :--- | :--- | :--- |
| `conv` (ShortConv, `L_cache = 7`) | `0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23` | Local 7-token temporal mixing only |
| `sliding_attention` (`window = 256`) | `4, 8, 12, 16, 20` | Medium-range local attention |
| `full_attention` | **`2, 6, 10, 14, 18, 22`** | Global cross-token routing hubs |

## Trainable Olfactory Adapter (~8.4M Parameters, ~0.48% of LFM3)

### Stage 1: Raw Olfactory Temporal Encoder (`src/scentlm/models/odor_encoder.py`)
1. **Multi-Scale 1D-CNN Stem:** Parallel temporal convolutions (`k = 3, 5, 7`) + `GELU` + `LayerNorm` over `[B, 32, 64]` $\rightarrow$ `[B, 32, 256]`.
2. **2-Layer Bidirectional GRU:** Models full vapor adsorption/saturation/recovery dynamics $\rightarrow$ temporal memory $H \in \mathbb{R}^{B \times 32 \times 256}$.
3. **Stage 1 Pretraining Heads:** Attention-pooled representation feeds multi-task linear heads for `scene` (8), `material` (51), and `object` (49) with label smoothing + Gaussian noise & sensor-channel dropout.

### Stage 2: Cross-Attention Perceiver Projector (`src/scentlm/models/projector.py`)
1. **$K = 16$ Learnable Olfactory Queries:** $Q_{\text{odor}} \in \mathbb{R}^{16 \times 512}$.
2. **2× Cross-Attention + FFN Blocks:** Queries attend over the temporal memory $H \in \mathbb{R}^{B \times 32 \times 256}$ to distill 16 specialized olfactory concept vectors.
3. **Projection + Layer-$L$ RMS Alignment:** Linear projection `512 → 2048` followed by `RMSNorm` scaled by a learned positive gate initialized to the measured empirical RMS norm of LFM3's residual stream at Layer $L$. This prevents activation-magnitude shock when entering a frozen mid-layer residual stream.

## Mid-Layer Injection Mechanics (`src/scentlm/models/scent_lfm3.py`)

- Every prompt embeds $K = 16$ contiguous placeholder tokens (`<|odor_pad|>`) at known span `[start : start + 16]`.
- **When `L == 0` (Soft-Prompt Baseline):** Replace placeholder embeddings directly in `inputs_embeds` before Layer 0.
- **When `L > 0` (Scent Transfer):** Attach a PyTorch `register_forward_pre_hook` to `model.model.layers[L]`:
  - During **prefill / training** (`hidden_states.shape[1] > 1`), clone `hidden_states` and replace `hidden_states[b, start_b : start_b + K, :] = z_odor[b]`.
  - During **autoregressive decoding** (`hidden_states.shape[1] == 1`), the hook is a no-op because downstream `full_attention` and `sliding_attention` layers already hold the injected olfactory representations in their KV cache.
- Gradients from standard causal LM cross-entropy loss (computed strictly on assistant response tokens) flow cleanly backward through frozen Layers `23 → L` into `z_odor` $\rightarrow$ Projector $\rightarrow$ Encoder.
