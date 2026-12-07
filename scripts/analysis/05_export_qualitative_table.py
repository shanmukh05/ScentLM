#!/usr/bin/env python3
"""Export all 24 curated test samples and 4 latent interpolations with exact inputs & outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scentlm.data.prompts import TRAIN_TASK_QUESTIONS, ZERO_SHOT_PROMPTS
from scentlm.env import find_project_root


def _clean_md(text: str) -> str:
    return str(text).replace("\r", "").replace("\n", " <br> ").replace("|", "\\|").strip()


def _summarize_waveform(wf: list[list[float]]) -> str:
    arr = np.asarray(wf, dtype=np.float32)  # [32, 32] normalized ΔR/R0
    active = arr[8:, :]
    ch_mag = np.abs(active).mean(axis=0)
    top3 = np.argsort(ch_mag)[-3:][::-1]
    peak = float(np.abs(active).max())
    top_str = ", ".join(f"S{int(c)+1}({active[:, int(c)].mean():+.2f})" for c in top3)
    return f"32×96 raw trace · peak={peak:.2f}σ · top ch: {top_str}"


def main():
    root = find_project_root()
    post_path = root / "outputs" / "modal_results" / "post_eval.json"
    out_path = root / "outputs" / "tables" / "03_qualitative_examples.md"

    post = json.loads(post_path.read_text())
    best_layer = int(post["best_layer"])
    samples = post["curated_samples"]
    interps = post["interpolations"]

    lines: list[str] = [
        f"# Qualitative Inputs & Outputs — ScentLM (`LiquidAI/LFM3-1.7B`, Layer `L={best_layer}`)",
        "",
        "Every output below was generated **greedily (`do_sample=False`, `use_cache=False`)** from a **100% frozen `LiquidAI/LFM3-1.7B`**.",
        "",
        "## Exact Inputs Given to the Model",
        "",
        "The model **never** receives location names, object labels, material names, images, or environmental telemetry (`temp/humidity/pid`). Its **only** inputs are:",
        "",
        "1. **Olfactory Tensor Input:** Raw 32-channel Cyranose 320 sequence (`[1, 32 steps, 96 channels]` = 32 raw absolute + 32 $\\Delta R / R_0$ + 32 $\\Delta_t$ kinetics) $\\rightarrow$ Stage 1 Encoder + Stage 2 Perceiver Projector $\\rightarrow$ **`16 × 2048` latent vectors injected via forward pre-hook at `model.model.layers[12]`**.",
        "2. **Exact Text Prompts Wrapped Around `<odor>[16 placeholder slots]</odor>`:**",
        f"   - **System prompt:** `You are ScentLM, an olfactory AI that directly perceives electronic-nose chemical traces and answers accurately and concisely.`",
        f"   - **Joint ID (trained):** `{TRAIN_TASK_QUESTIONS['joint'][0]}`",
        f"   - **Zero-Shot `indoor` (NEVER trained):** `{ZERO_SHOT_PROMPTS['indoor']}`",
        f"   - **Zero-Shot `material_state` (NEVER trained):** `{ZERO_SHOT_PROMPTS['material_state']}`",
        f"   - **Zero-Shot `material_composition` (NEVER trained):** `{ZERO_SHOT_PROMPTS['material_composition']}`",
        f"   - **Zero-Shot `open_description` (NEVER trained):** `{ZERO_SHOT_PROMPTS['open_description']}`",
        "",
        "---",
        "",
        f"## Table 1: All {len(samples)} Curated NYC Test Samples (Real Smell vs. Shuffled Control & Zero-Shot Outputs)",
        "",
        "| # | Test Sample Ground Truth (Hidden from Model) | Exact E-Nose Input Summary | LFM3 Joint Output (`L=12`) | Shuffled-Smell Control Output | Zero-Shot `indoor` / `state` / `comp` | Zero-Shot Open Description (Verbatim) |",
        "| :---: | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for i, s in enumerate(samples, start=1):
        gt = s["ground_truth"]
        gt_cell = (
            f"**{gt['object']}** (`{gt['object_label']}`)<br>"
            f"Mat: `{gt['material']}` · Scene: `{gt['scene']}`<br>"
            f"Loc: {s['location']}<br>"
            f"Held-out: `{gt['indoor']}` / `{gt['material_state']}` / `{gt['material_composition']}`"
        )
        in_cell = f"`id={s['test_idx']}`<br>{_summarize_waveform(s['waveform'])}"
        layer_pred = s["by_layer"].get(str(best_layer), next(iter(s["by_layer"].values())))
        joint_out = _clean_md(layer_pred["joint_generation"])
        shuf_out = _clean_md(s["shuffled"]["joint_generation"])
        zs = s["zero_shot_answers"]
        zs_short = (
            f"indoor: `{_clean_md(zs['indoor'])}`<br>"
            f"state: `{_clean_md(zs['material_state'])}`<br>"
            f"comp: `{_clean_md(zs['material_composition'])}`"
        )
        open_out = _clean_md(zs["open_description"])
        lines.append(
            f"| {i} | {gt_cell} | {in_cell} | {joint_out} | {shuf_out} | {zs_short} | {open_out} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Table 2: Smell Alchemy — Latent Scent Interpolation (`z = (1 - α)·z_A + α·z_B` at Layer 12)",
        "",
        "At each step $\\alpha \\in [0, 1]$, we blend the two `16 × 2048` projected olfactory latents directly inside Layer 12 of frozen `LFM3-1.7B` and decode both the **Joint ID** and **Zero-Shot Open Description** prompts.",
        "",
    ]

    for p_idx, pair in enumerate(interps, start=1):
        sa = pair["sample_a"]
        sb = pair["sample_b"]
        lines += [
            f"### Pair {p_idx}: `{sa['object']}` ({sa['material']}, {sa['location']}) $\\longleftrightarrow$ `{sb['object']}` ({sb['material']}, {sb['location']})",
            "",
            "| Blend $\\alpha$ (Input) | Top-3 Material Probabilities | LFM3 Joint ID Output | Zero-Shot Open Description (Verbatim) |",
            "| :---: | :--- | :--- | :--- |",
        ]
        for st in pair["steps"]:
            a_pct = int(round((1.0 - st["alpha"]) * 100))
            b_pct = int(round(st["alpha"] * 100))
            top3 = ", ".join(
                f"{m['label']} ({m['prob']*100:.1f}%)" for m in st["top5_materials"][:3]
            )
            lines.append(
                f"| $\\alpha={st['alpha']:.1f}$ ({a_pct}% A / {b_pct}% B) | {top3} | "
                f"{_clean_md(st['joint_generation'])} | {_clean_md(st['open_description'])} |"
            )
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path} ({len(samples)} curated samples + {len(interps)} interpolation pairs)")

    # Also write a verbatim raw-transcript file with zero <br> rewriting or table compression
    raw_lines: list[str] = [
        f"# Raw Verbatim Model Inputs & Outputs (Frozen `LiquidAI/LFM3-1.7B`, Layer `L={best_layer}`)",
        "",
        "Every string below is printed **byte-for-byte as decoded by `tokenizer.decode(gen[0, prompt_len:], skip_special_tokens=True)`** with zero reformatting, truncation, or paraphrasing.",
        "",
        "> Note: `LiquidAI/LFM3-1.7B` uses a thinking-mode chat template, so when the model opens a thinking trace from the prompt, the decoded completion begins directly with its thought text followed by `</think>` and the final answer.",
        "",
    ]
    for i, s in enumerate(samples, start=1):
        gt = s["ground_truth"]
        lp = s["by_layer"].get(str(best_layer), next(iter(s["by_layer"].values())))
        zs = s["zero_shot_answers"]
        sh = s["shuffled"]
        raw_lines += [
            f"## Sample #{i} — `test_idx={s['test_idx']}` (`{s['global_id']}`)",
            f"- **Ground Truth (NOT shown to model):** object=`{gt['object']}` (`{gt['object_label']}`), material=`{gt['material']}`, scene=`{gt['scene']}`, location=`{s['location']}`, indoor=`{gt['indoor']}`, state=`{gt['material_state']}`, composition=`{gt['material_composition']}`",
            f"- **Raw E-Nose Tensor Input:** `[1, 32, 96]` ({_summarize_waveform(s['waveform'])}) -> 16×2048 vectors injected at `model.model.layers[{best_layer}]`",
            "",
            "### 1. Joint Identification (Trained Prompt)",
            f"- **Prompt:** `<odor>[16 injected L={best_layer} vectors]</odor>\\n{TRAIN_TASK_QUESTIONS['joint'][0]}`",
            "- **Raw Output (Real Smell):**",
            "```text",
            lp["joint_generation"],
            "```",
            "- **Raw Output (Shuffled Control):**",
            "```text",
            sh["joint_generation"],
            "```",
            "",
            "### 2. Zero-Shot Open Description (Never Trained On)",
            f"- **Prompt:** `<odor>[16 injected L={best_layer} vectors]</odor>\\n{ZERO_SHOT_PROMPTS['open_description']}`",
            "- **Raw Output (As-Is):**",
            "```text",
            zs["open_description"],
            "```",
            "",
            "### 3. Zero-Shot Attribute Probes (Never Trained On)",
            f"- **`indoor` prompt:** `{ZERO_SHOT_PROMPTS['indoor']}`",
            f"  - Real: `{zs['indoor']}` | Shuffled: `{sh['indoor']}`",
            f"- **`material_state` prompt:** `{ZERO_SHOT_PROMPTS['material_state']}`",
            f"  - Real: `{zs['material_state']}` | Shuffled: `{sh['material_state']}`",
            f"- **`material_composition` prompt:** `{ZERO_SHOT_PROMPTS['material_composition']}`",
            f"  - Real: `{zs['material_composition']}`",
            "",
            "---",
            "",
        ]
    raw_path = root / "outputs" / "tables" / "03_raw_model_transcripts.md"
    raw_path.write_text("\n".join(raw_lines) + "\n")
    print(f"Wrote {raw_path}")


if __name__ == "__main__":
    main()
