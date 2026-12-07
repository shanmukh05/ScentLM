# 07 · Interactive Web Viewer Guide (ScentLM 2.0)

The interactive Web Viewer (`viewer/`) is a Vite + React + TypeScript + Tailwind application that visualizes the blind `DeweiFeng/SmellNet` evaluation bundle (`viewer/public/data/smellnet_bundle.json`) with **zero synthetic or post-edited text**.

## Launching Locally

```bash
# Ensure viewer/public/data/smellnet_bundle.json is freshly exported
uv run python scripts/analysis/smellnet_02_report.py

# Start Vite dev server
cd viewer
npm install
npm run dev
# Open http://localhost:5173
```

## Tabs & Interactive Features

1. **Live Blind Lab (`60 Maximally Diverse Blind Test Windows`)**
   - **Category & Split Filters:** Filter instantly across `All (60)`, `Unseen Mix (20)`, `Held-Out 5 (10)`, `Nut Allergens`, `Seen Mix (10)`, and `Base Foods (20)` plus live search.
   - **Layer Toggle (`L02` vs `L12`):** Switch injection depths live without reloading.
   - **Animated 4-Channel MOX Sniff-oscope:** Real-time waveform cursor over `NO₂`, `C₂H₅OH`, `VOC`, and `CO` plus ground-truth mixture ingredient ratios.
   - **GC-MS Chemical Space Match:** Displays cosine similarity to the ground-truth GC-MS vector, top-5 nearest foods in SmellNet's 48-d mass-spectrometry space, and zero-shot 5-way category probabilities.
   - **Side-by-Side Verbatim Raw Outputs (`<pre>`):** Compares **ScentLM 2.0**, **Stage 1 Predictor → Text → LFM3**, and **Shuffled-Smell Causal Control** byte-for-byte as emitted by frozen `LFM3-1.7B`.
   - **Zero-Shot Edge JSON Tool Calling:** Displays the verbatim raw `allergen_alert` JSON output, schema validity badge, and allergen decision accuracy.

2. **Showdown (`ShowdownBenchmarks`)**
   - Interactive bar charts and comparison tables contrasting `ScentLM 2.0`, `Stage 1 Predictor → Text`, `Raw MOX Stats → Text`, `Shuffled Control`, `Text-Only Prior`, `Raw MLP`, and `ScentFormer` paper reference metrics.
   - Includes a per-food breakdown for all 5 strictly held-out zero-shot foods (`cashew`, `allspice`, `dill`, `lemon`, `broccoli`).

3. **LFM3 Brain & Lens (`SmellNetBrainLens`)**
   - Visualizes all 24 tri-hybrid layers of frozen `LiquidAI/LFM3-1.7B` (`13 ShortConv`, `5 Sliding-Attn`, `6 Full-Attn`) highlighting the active pre-hook layer.
   - Interactive 24-layer **Logit Lens** inspector tracing token emergence from `L00` through `L24` on unseen mixtures and held-out foods.

4. **Latent Space (`SmellNetLatentMap`)**
   - Interactive 2D scatter plot of all 60 blind samples in the Layer-$L$ injected hidden space; clicking any point jumps directly to that sample in the Live Blind Lab.
