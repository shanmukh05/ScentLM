# 01. Overview & Research Hypothesis

## Motivation: From *Thought Transfer* to *Scent Transfer*

In [Thought Transfer](https://ruxytrace.com/research/thought-transfer/), a lightweight adapter (~1% of the LLM's parameter count) maps continuous multi-channel neural recordings directly into an intermediate hidden layer (Layer 18/28) of a **completely frozen** LLM (`Qwen2.5-7B-Instruct`), bypassing discrete text decoding so the model can reason directly from raw biological signals.

**ScentLM** adapts this paradigm to **machine olfaction**:

- **Raw Sensory Stream:** 32-channel conducting-polymer electronic-nose time-series (`Cyranose 320`) from [`cvlab/new-york-smells`](https://huggingface.co/datasets/cvlab/new-york-smells).
- **Frozen Edge LLM:** [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) — a compact 1.73B **tri-hybrid** model combining gated short convolutions, sliding-window attention, and global full attention.
- **Injection Mechanism:** A ~8M-parameter olfactory adapter (temporal encoder + cross-attention Perceiver projector) injects $K=16$ continuous olfactory hidden states into an intermediate layer $L$ of frozen `LFM3-1.7B` via a PyTorch forward pre-hook.

## Core Research Hypotheses

1. **H1 — Mid-Layer Injection Outperforms Layer-0 Soft-Prompting in Tri-Hybrid LLMs:**
   In `LFM3-1.7B`, 13 of 24 layers are short convolutions (`conv_L_cache = 7`) that cannot propagate olfactory signals across long token spans. Injecting directly before mid-to-late `full_attention` layers (`L ∈ {10, 14, 18}`) should outperform both Layer-0 embedding injection and isolated `conv` injection.
2. **H2 — Competitive Supervised Recognition Without Fine-Tuning the LLM:**
   With 100% of `LFM3-1.7B` weights frozen, mid-layer olfactory injection matches or approaches dedicated end-to-end raw classifiers on `scene` (8-way), `material` (51-way), and `object` (49-way) recognition while outperforming hand-crafted `smellprint_vector` baselines.
3. **H3 — Zero-Shot Semantic Transfer Beyond Training Labels:**
   Because the adapter lands inside `LFM3-1.7B`'s semantic residual stream, the frozen LLM can answer **strictly held-out attribute questions** (`indoor`, `material_state`, `material_composition`, `material_form`) that were **never seen during Stage 1 or Stage 2 training**—something closed-set classifiers fundamentally cannot do.

## Blog Diagrams

Editable Draw.io diagrams + rendered PNG/SVG previews live in [`docs/diagrams/`](diagrams/README.md):
- [`01_end_to_end_pipeline.drawio`](diagrams/01_end_to_end_pipeline.drawio) — Full 4-step pipeline from raw e-nose data to interactive demo.
- [`02_lfm3_adapter_injection.drawio`](diagrams/02_lfm3_adapter_injection.drawio) — Surgical view of the LFM3-1.7B 24-layer tri-hybrid stack and forward pre-hook.
- [`03_training_and_benchmark_flow.drawio`](diagrams/03_training_and_benchmark_flow.drawio) — Official NY Smells benchmarks, sanity controls, and zero-shot firewall.

![End-to-End Scent Transfer Pipeline](diagrams/01_end_to_end_pipeline.png)
