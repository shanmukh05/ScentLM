# 07. Interactive Web Viewer Guide (`viewer/`)

**ScentLM: The Digital Nose Lab** is an interactive React + Vite visualization built for both live exploration and crisp 30-second screen-recorded demos on X.

## Interactive Modules

1. **Animated 32-Channel Sniff-oscope & Chemical Radar:** Real-time playback of Cyranose 320 `baseline_raw` $\rightarrow$ `sample_raw` trajectories plus a 32-spoke radial polymer fingerprint.
2. **LFM3-1.7B 24-Layer Brain Slice:** Color-coded tri-hybrid layer stack (`ShortConv` / `Sliding Attn` / `Full Attn`) with an interactive **Injection Layer Slider** showing how LFM3's token probabilities and generated response transform across injection depths.
3. **Smell Alchemy (Latent Scent Mixer):** Blend any two real NYC test smells (`0% → 100%`) in LFM3's Layer-$L$ hidden space and watch frozen LFM3's probability distribution and generated scent description morph continuously.
4. **Blind Zero-Shot Probe & Scramble Kill-Switch:** Query the frozen model on strictly held-out semantic attributes (`indoor`, `biotic/abiotic`, `composition`) and toggle **"Scramble Smell"** to watch confidence collapse in real time.
5. **NYC Smell Latent UMAP:** Click any sample dot in 2D latent space to immediately load and sniff its raw sensor trace.

## Running Locally

```bash
# Export real evaluation data bundle from Modal outputs into viewer/public/data/
uv run python scripts/analysis/04_export_viewer_bundle.py

# Start interactive dev server
cd viewer
npm install
npm run dev
```

## Recording Tips for X

- Toggle **Cinema / X-Demo Mode** in the top bar for high-contrast framing optimized for 16:9 screen capture.
- Recommended 25-second demo flow: Pick *Mudd Pizza Shop* $\rightarrow$ play Sniff-oscope $\rightarrow$ scrub Injection Layer `0 → 14` $\rightarrow$ hit **Scramble Smell** to prove zero leakage $\rightarrow$ switch to **Smell Alchemy** and blend *Coffee/Tea* $\leftrightarrow$ *Pine/Shrub*.
