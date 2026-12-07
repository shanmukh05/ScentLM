# 01 · Overview & Research Hypothesis (ScentLM 2.0)

![ScentLM 2.0 End-to-End Pipeline](diagrams/01_end_to_end_pipeline.png)

## Core Question

Can we give a **100% frozen** edge language model (`LiquidAI/LFM3-1.7B`) a genuine, chemistry-grounded sense of smell—without converting sensor readings into discrete text labels and without writing human sensory templates—using an adapter that is only **1.90M parameters (`0.11%` of the LLM)**?

Adapting the mid-layer injection principle from *Thought Transfer*, **ScentLM 2.0** bypasses the text tokenizer and injects **8 RMS-matched olfactory hidden states** directly into an intermediate residual layer (`L=02` or `L=12`) of frozen `LFM3-1.7B`.

## Why We Pivoted from NYC Smells (V1) to SmellNet (V2)

Our Phase 1 pilot on `cvlab/new-york-smells` (archived under `outputs/v1/` and `tensorfiend/ScentLM-LFM3-1.7B`) proved the mid-layer hook mechanism works (`94.3%` Scene Top-1, causal collapse under Shuffled-Smell, and botanical hierarchy in LFM3's Logit Lens). However, two scientific limitations surfaced:

1. **Ambient-environment dominance:** Many NYC Smells samples were low-odor urban objects where ambient temperature, humidity, and PID alone already achieved `83.0%` Scene accuracy.
2. **Template echo & adapter size:** Our V1 adapter was `~13M` params (`0.75%` of LFM3), and V2 descriptive prompts partially echoed hand-written sensory templates.

**ScentLM 2.0** resolves all three limitations on **`DeweiFeng/SmellNet`**:

| Dimension | ScentLM 1.0 (NYC Smells Archive) | ScentLM 2.0 (`smellnet_testing`) |
|---|---|---|
| **Dataset** | `cvlab/new-york-smells` (urban ambient objects) | **`DeweiFeng/SmellNet`** (50 real foods, 53 seen + 30 unseen mixtures, GC-MS mass-spectrometry) |
| **Stage 1 Objective** | Supervised scene/material classification | **MOX → GC-MS Molecular Chemical Alignment** (single foods + ratio-weighted mixtures) |
| **Stage 2 Objective** | Supervised CE on human-written descriptions | **Zero-Template Teacher–Student KL Distillation** (frozen LFM3 teaches itself!) |
| **Trainable Adapter** | `~13.0M` params (`0.75%` of LFM3) | **`1.90M` params (`0.11%` of LFM3, ~6.8× smaller)** |
| **Zero-Shot Tests** | Coarse ambient attributes | **30 Unseen Mixtures, 5 Never-Seen Foods (`cashew`, `allspice`, `dill`, `lemon`, `broccoli`), Tree-Nut Allergen Safety, Edge JSON Tool Calling** |

## Central Hypotheses Tested

1. **H1 — Chemistry-Grounded Continuous Generalization:** Aligning 4-channel MOX temporal waveforms to centered, L2-normalized GC-MS chemical space (`48-d` PCA basis) preserves continuous molecular similarity—so never-before-seen `cashew` lands near `brazil_nut`/`pecans`/`almond` (tree-nut cluster with `+0.62` mean intra-category GC-MS cosine), and unseen mixtures lie along ratio-weighted linear combinations.
2. **H2 — Zero-Template KL Transfer into Frozen LFM3:** Distilling frozen LFM3's own soft logit distribution (Teacher reads ground-truth composition text; Student sees only raw MOX injected at Layer $L$) aligns raw physics with LFM3's pretrained food-science, allergen, and tool-calling knowledge without a single hand-written description template.
3. **H3 — Honest Showdown vs. Text Bridges:** We test `ScentLM 2.0` directly against the strongest practical alternative—**`Stage 1 Predictor → Text Label → Frozen LFM3`**—plus `Raw MOX Stats → Text`, `Shuffled-Smell Control`, and `Text-Only Prior`, reporting both wins and failure modes transparently.
