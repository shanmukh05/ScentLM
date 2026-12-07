# ScentLM 2.0 Architecture & Evaluation Diagrams

All diagrams are generated cleanly as crisp minimal SVGs and rendered to 2× retina PNGs via headless Chrome using [`scripts/generate_clean_diagrams.py`](../../scripts/generate_clean_diagrams.py):

1. **[`01_end_to_end_pipeline.png`](01_end_to_end_pipeline.png)** ([SVG](01_end_to_end_pipeline.svg)) — End-to-end ScentLM 2.0 workflow: 4-channel MOX window (`64 × 12`) → 0.25M GC-MS Encoder + 1.65M Compact Perceiver (`1.90M` total = `0.11%` of LFM3) → Pre-Hook @ Frozen `LFM3-1.7B` Layer $L$ → Zero-Shot Allergen, Category & JSON Tool Outputs.
2. **[`02_lfm3_adapter_injection.png`](02_lfm3_adapter_injection.png)** ([SVG](02_lfm3_adapter_injection.svg)) — Stage 2 Zero-Template Teacher–Student KL Distillation (frozen LFM3 teaches itself with soft logit KL + GC-MS anchor) and the 24-layer `LFM3-1.7B` tri-hybrid map highlighting injection hooks at `L02` and `L12`.
3. **[`03_training_and_benchmark_flow.png`](03_training_and_benchmark_flow.png)** ([SVG](03_training_and_benchmark_flow.svg)) — 4-way showdown evaluation protocol comparing `ScentLM 2.0`, `Stage 1 Predictor → Text`, `Raw MOX Numbers → Text`, and `Shuffled-Smell Control` across unseen mixtures, 5 held-out foods, edge JSON tool calling, and Logit Lens.

Regenerate anytime:
```bash
uv run python scripts/generate_clean_diagrams.py
```
