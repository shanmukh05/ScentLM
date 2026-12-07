# 04 · Showdown Benchmark & Zero-Shot Evaluation Protocol

![Showdown Evaluation Protocol](diagrams/03_training_and_benchmark_flow.png)

## The 4 Competing Pipelines

Every benchmark evaluates **4 pipelines** on the **exact same blind test windows** using the **exact same frozen `LiquidAI/LFM3-1.7B` backbone**:

1. **`ScentLM 2.0 (Mid-Layer Continuous Injection)`:** Raw MOX → `1.90M` GC-MS Encoder + Perceiver → `8` odor hidden states injected at Layer `L02` / `L12`.
2. **`Stage 1 Predictor → Text Label → Frozen LFM3` (Hardest Practical Baseline):** Runs Stage 1's encoder on the exact same MOX window, decodes its discrete predicted food / top-2 mixture ratio into English text (e.g., `"Predicted mixture composition: 78% coriander and 22% almond."`), and prompts frozen `LFM3-1.7B` with that text.
3. **`Raw MOX Stats → Text → Frozen LFM3`:** Serializes mean, min, max, and $\Delta$ of the 4 raw MOX channels (`NO2, C2H5OH, VOC, CO`) directly into the text prompt.
4. **`Shuffled-Smell Causal Control` & `Text-Only Prior`:** Injects a mismatched food/mixture sensor window (or skips injection altogether) to verify genuine causal reliance on the injected odor vectors.

## Blind & Zero-Shot Task Suite

None of the zero-shot reasoning prompts below are EVER shown during Stage 2 training:

| Benchmark | Split | What It Tests |
|---|---|---|
| **45-Way Food ID & 5-Way Category** | `base_test` (seen 45) | Exact single-food recall + zero-shot category classification (`nut / spice / herb / fruit / vegetable`) |
| **5 Held-Out Zero-Shot Foods** | `base_test` (`cashew`, `allspice`, `dill`, `lemon`, `broccoli`) | Foods **never seen in Stage 1 or Stage 2** — tests zero-shot 5-way category & `cashew` tree-nut allergen safety via GC-MS chemistry |
| **30 Unseen Mixtures** | `mix_test_unseen` | Never-trained combinations (e.g. `almond20_coriander80`, `almond33_peach33_coriander33`): active ingredient recall + zero-shot tree-nut allergen F1 |
| **Edge JSON Tool Calling** | 40 balanced unseen mixes + held-out foods | Zero-shot structured JSON emission: `{"tool": "allergen_alert", "nut_detected": true/false, "suspected_source": "..."}` — verifies mid-layer scent injection preserves LFM3's native tool-calling syntax |
| **24-Layer LFM3 Logit Lens** | Showcase unseen mixes & held-out foods | Projects residual hidden states `L00..L24` through frozen `embedding_norm → lm_head` to pinpoint exact token emergence |

## Scientific Honesty Commitment

- All free-form generations and JSON tool calls are saved **byte-for-byte verbatim** (zero post-editing or cherry-picking) in `outputs/smellnet/tables/raw_transcripts.md` and rendered inside `<pre>` blocks in the interactive Web Viewer.
- We report every split honestly—including where `Stage 1 Predictor → Text` ties or beats continuous injection and where MOX sensor session drift limits generalization.
