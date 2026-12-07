#!/usr/bin/env python3
"""Compare ScentLM V1 (label-only) vs. V2 (instruction-diverse + rich sensory) and update viewer."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from umap import UMAP

from scentlm.data.dataset import clean_label_text, prepare_split
from scentlm.data.prompts import TRAIN_TASK_QUESTIONS
from scentlm.data.prompts_v2 import V2_EVAL_ZERO_SHOT_PROMPTS
from scentlm.env import find_project_root, load_project_env


LFM3_LAYER_TYPES = [
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
]


def setup_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 240,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def main():
    load_project_env()
    setup_style()
    root = find_project_root()

    v1_post = json.loads((root / "outputs" / "v1" / "modal_results" / "post_eval.json").read_text())
    v2_post = json.loads((root / "outputs" / "modal_results" / "v2_eval.json").read_text())
    bench = json.loads((root / "outputs" / "modal_results" / "benchmarks.json").read_text())
    sweep = json.loads((root / "outputs" / "modal_results" / "layer_sweep.json").read_text())

    fig_dir = root / "outputs" / "figures"
    tbl_dir = root / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    v1_l = int(v1_post["best_layer"])
    v2_l = int(v2_post["best_layer"])

    # --- 1. V1 vs V2 Quantitative Plot (Supervised + Zero-Shot + Fluency) ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel A: Supervised benchmarks (V1 vs V2 vs Shuffled)
    sup_rows = []
    for metric_lbl, task, key in [
        ("Scene Top-1", "scene", "top1"),
        ("Material Top-1", "material", "top1"),
        ("Material Bal.", "material", "bal_acc"),
        ("Object Top-1", "object", "top1"),
        ("Object Bal.", "object", "bal_acc"),
    ]:
        sup_rows.append({"Metric": metric_lbl, "Version": f"V1 Label-Only (L{v1_l})", "Score (%)": v1_post["full_eval"]["scentlm_real"][task][key]})
        sup_rows.append({"Metric": metric_lbl, "Version": f"V2 Rich-Instruct (L{v2_l})", "Score (%)": v2_post["full_eval"]["scentlm_real"][task][key]})
        sup_rows.append({"Metric": metric_lbl, "Version": "V2 Shuffled Control", "Score (%)": v2_post["full_eval"]["scentlm_shuffled"][task][key]})

    sdf = pd.DataFrame(sup_rows)
    sns.barplot(data=sdf, x="Metric", y="Score (%)", hue="Version", palette=["#64748B", "#10B981", "#EF4444"], edgecolor="#0F172A", lw=0.5, ax=axes[0])
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.1f%%", fontsize=7.8, padding=2)
    axes[0].set_title("Supervised Recognition (Full N=1,036 Test Split)")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0, 108)
    axes[0].legend(title="", loc="upper right", fontsize=8.5)

    # Panel B: Zero-Shot Semantic Transfer (V1 vs V2 vs Shuffled)
    zs_rows = []
    nice = {
        "indoor": "Indoor/Outdoor",
        "material_state": "Biotic/Abiotic",
        "material_composition": "Composition (6)",
        "material_form": "Physical Form (12)",
    }
    for attr in ("indoor", "material_state", "material_composition", "material_form"):
        if attr not in v2_post["zero_shot_transfer"]:
            continue
        zs_rows.append({"Attribute": nice[attr], "Version": f"V1 Label-Only (L{v1_l})", "Balanced Acc (%)": v1_post["zero_shot_transfer"][attr]["modes"]["real"]["bal_acc"]})
        zs_rows.append({"Attribute": nice[attr], "Version": f"V2 Rich-Instruct (L{v2_l})", "Balanced Acc (%)": v2_post["zero_shot_transfer"][attr]["modes"]["real"]["bal_acc"]})
        zs_rows.append({"Attribute": nice[attr], "Version": "V2 Shuffled Control", "Balanced Acc (%)": v2_post["zero_shot_transfer"][attr]["modes"]["shuffled"]["bal_acc"]})

    zdf = pd.DataFrame(zs_rows)
    sns.barplot(data=zdf, x="Attribute", y="Balanced Acc (%)", hue="Version", palette=["#64748B", "#10B981", "#EF4444"], edgecolor="#0F172A", lw=0.5, ax=axes[1])
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.1f%%", fontsize=7.8, padding=2)
    axes[1].set_title("Zero-Shot Semantic Transfer (Strictly Held-Out Labels)")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, min(108, zdf["Balanced Acc (%)"].max() * 1.22 + 8))
    axes[1].legend(title="", loc="upper right", fontsize=8.5)

    fig.suptitle("ScentLM Ablation: V1 (Terse Label Templates) vs. V2 (Instruction-Diverse + Rich Sensory)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "04_v1_vs_v2_comparison.png", bbox_inches="tight")
    fig.savefig(fig_dir / "04_v1_vs_v2_comparison.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_dir / '04_v1_vs_v2_comparison.png'} & .svg")

    # --- 2. Full Raw Verbatim V2 Transcripts (Side-by-Side with V1!) ---
    v1_by_idx = {int(s["test_idx"]): s for s in v1_post["curated_samples"]}
    t_lines = [
        f"# V2 Raw Verbatim Model Inputs & Outputs (Frozen `LiquidAI/LFM3-1.7B`, Layer `L={v2_l}`, `enable_thinking=False`)",
        "",
        "All outputs printed **verbatim as decoded** (`do_sample=False`, `use_cache=False`, `repetition_penalty=1.06`, `max_new_tokens=140–160`).",
        "",
        "## V1 vs. V2 Headline Metrics (`split_objectlevel`, N=1,036)",
        "",
        "| Metric | V1 (Terse Labels) | **V2 (Instruction-Diverse)** | V2 Shuffled Control |",
        "| :--- | :---: | :---: | :---: |",
        f"| Scene (8) Top-1 | {v1_post['full_eval']['scentlm_real']['scene']['top1']:.1f}% | **{v2_post['full_eval']['scentlm_real']['scene']['top1']:.1f}%** | {v2_post['full_eval']['scentlm_shuffled']['scene']['top1']:.1f}% |",
        f"| Material (51) Top-1 / Bal. | {v1_post['full_eval']['scentlm_real']['material']['top1']:.1f}% / {v1_post['full_eval']['scentlm_real']['material']['bal_acc']:.1f}% | **{v2_post['full_eval']['scentlm_real']['material']['top1']:.1f}% / {v2_post['full_eval']['scentlm_real']['material']['bal_acc']:.1f}%** | {v2_post['full_eval']['scentlm_shuffled']['material']['top1']:.1f}% / {v2_post['full_eval']['scentlm_shuffled']['material']['bal_acc']:.1f}% |",
        f"| Object (49) Top-1 / Bal. | {v1_post['full_eval']['scentlm_real']['object']['top1']:.1f}% / {v1_post['full_eval']['scentlm_real']['object']['bal_acc']:.1f}% | **{v2_post['full_eval']['scentlm_real']['object']['top1']:.1f}% / {v2_post['full_eval']['scentlm_real']['object']['bal_acc']:.1f}%** | {v2_post['full_eval']['scentlm_shuffled']['object']['top1']:.1f}% / {v2_post['full_eval']['scentlm_shuffled']['object']['bal_acc']:.1f}% |",
    ]
    for attr in ("indoor", "material_state", "material_composition", "material_form"):
        if attr in v2_post["zero_shot_transfer"]:
            v1_b = v1_post["zero_shot_transfer"][attr]["modes"]["real"]["bal_acc"]
            v2_b = v2_post["zero_shot_transfer"][attr]["modes"]["real"]["bal_acc"]
            v2_s = v2_post["zero_shot_transfer"][attr]["modes"]["shuffled"]["bal_acc"]
            t_lines.append(f"| Zero-Shot `{attr}` Bal. Acc | {v1_b:.1f}% | **{v2_b:.1f}%** | {v2_s:.1f}% |")

    t_lines += ["", "---", ""]
    for i, s in enumerate(v2_post["curated_samples"], start=1):
        gt = s["ground_truth"]
        zs = s["zero_shot_answers"]
        sh = s["shuffled"]
        lp = s["by_layer"][str(v2_l)]
        v1_open = v1_by_idx.get(int(s["test_idx"]), {}).get("zero_shot_answers", {}).get("open_description", "")
        t_lines += [
            f"## Sample #{i} — `test_idx={s['test_idx']}` (`{gt['object']}` / `{gt['material']}` / `{gt['scene']}` @ {s['location']})",
            f"- **Held-out Ground Truth (never trained on):** `indoor={gt['indoor']}`, `state={gt['material_state']}`, `composition={gt['material_composition']}`",
            "",
            f"**Joint ID Output (`L={v2_l}`):**",
            "```text",
            lp["joint_generation"],
            "```",
            f"**V2 Open Scent Description (Prompt: `{V2_EVAL_ZERO_SHOT_PROMPTS['open_description']}`):**",
            "```text",
            zs["open_description"],
            "```",
            f"**V2 Rich Assistant Nose Analysis (Prompt: `{V2_EVAL_ZERO_SHOT_PROMPTS['rich_assistant_analysis']}`):**",
            "```text",
            zs["rich_assistant_analysis"],
            "```",
            "**V2 Shuffled-Smell Control (Open Description):**",
            "```text",
            sh.get("open_description", sh["joint_generation"]),
            "```",
            "**V1 Open Description (Before Fix, for comparison):**",
            "```text",
            v1_open,
            "```",
            f"**V2 Zero-Shot Short Probes:** `indoor` → `{zs['indoor']}` (truth: `{gt['indoor']}`) | `state` → `{zs['material_state']}` (truth: `{gt['material_state']}`) | `comp` → `{zs['material_composition']}` (truth: `{gt['material_composition']}`)",
            "",
            "---",
            "",
        ]

    raw_v2_path = tbl_dir / "04_v2_raw_transcripts.md"
    raw_v2_path.write_text("\n".join(t_lines) + "\n")
    print(f"Wrote {raw_v2_path}")

    # --- 3. Export Upgraded V2 Interactive Web Viewer Bundle ---
    sp = prepare_split(split_col="split_objectlevel")
    lat = np.load(root / "outputs" / "modal_results" / "v2_test_latents.npz")
    z_mat = lat["stage2_layerL_mean"]
    xp = PCA(n_components=min(30, z_mat.shape[1]), random_state=42).fit_transform(z_mat)
    coords = UMAP(n_neighbors=18, min_dist=0.18, random_state=42).fit_transform(xp)
    coords = (coords - coords.mean(axis=0)) / (np.abs(coords - coords.mean(axis=0)).max(axis=0) + 1e-6)

    # Merge V1 sweep by_layer predictions for other layers so Brain Slice slider keeps all 8 layers
    merged_curated = []
    for s in v2_post["curated_samples"]:
        s_copy = json.loads(json.dumps(s))
        v1_match = v1_by_idx.get(int(s["test_idx"]))
        if v1_match:
            for lk, lv in v1_match["by_layer"].items():
                if lk not in s_copy["by_layer"]:
                    s_copy["by_layer"][lk] = lv
        merged_curated.append(s_copy)

    curated_ids = {s["test_idx"] for s in merged_curated}
    umap_points = []
    for i in range(len(sp.test_raw)):
        s_i = int(sp.test_labels["scene"][i])
        m_i = int(sp.test_labels["material"][i])
        o_i = int(sp.test_labels["object"][i])
        umap_points.append(
            {
                "test_idx": i,
                "x": round(float(coords[i, 0]), 4),
                "y": round(float(coords[i, 1]), 4),
                "scene": sp.class_names["scene"][s_i] if s_i >= 0 else "unknown",
                "material": clean_label_text(sp.class_names["material"][m_i]) if m_i >= 0 else "unknown",
                "object": clean_label_text(sp.class_names["object"][o_i]) if o_i >= 0 else "unknown",
                "location": sp.test_meta[i]["location"],
                "indoor": sp.test_meta[i]["indoor"],
                "material_state": sp.test_meta[i]["material_state"],
                "is_curated": i in curated_ids,
            }
        )

    viewer_layers = sorted(int(k) for k in merged_curated[0]["by_layer"].keys())
    bundle = {
        "meta": {
            "version": "v2",
            "model_id": "LiquidAI/LFM3-1.7B",
            "dataset_id": "cvlab/new-york-smells",
            "best_layer": v2_l,
            "viewer_layers": viewer_layers,
            "layer_types": LFM3_LAYER_TYPES,
            "num_test_samples": len(sp.test_raw),
        },
        "benchmarks": {
            "official_paper_reference": bench["official_paper_reference"],
            "split_objectlevel": bench["splits"]["split_objectlevel"],
            "split_session": bench["splits"].get("split_session", {}),
            "full_eval": {
                **v1_post["full_eval"],
                "scentlm_real": v2_post["full_eval"]["scentlm_real"],
                "scentlm_real_composite": v2_post["full_eval"]["scentlm_real_composite"],
                "scentlm_shuffled": v2_post["full_eval"]["scentlm_shuffled"],
                "scentlm_shuffled_composite": v2_post["full_eval"]["scentlm_shuffled_composite"],
                "scentlm_v1_real": v1_post["full_eval"]["scentlm_real"],
            },
        },
        "layer_sweep": [
            {
                "layer": e["layer"],
                "layer_type": e["layer_type"],
                "best_val_loss": e["best_val_loss"],
                "scene_top1": e["real_tasks"]["scene"]["top1"],
                "material_bal": e["real_tasks"]["material"]["bal_acc"],
                "object_bal": e["real_tasks"]["object"]["bal_acc"],
                "composite": e["real_composite"],
                "shuffled_composite": e["shuffled_composite"],
            }
            for e in sorted(sweep["layers"], key=lambda x: x["layer"])
        ],
        "zero_shot_transfer": v2_post["zero_shot_transfer"],
        "logit_lens": v2_post["logit_lens"],
        "interpolations": v2_post["interpolations"],
        "curated_samples": merged_curated,
        "umap_points": umap_points,
    }
    out_bundle = root / "viewer" / "public" / "data" / "demo_bundle.json"
    out_bundle.write_text(json.dumps(bundle))
    print(f"Updated V2 interactive viewer bundle at {out_bundle} ({out_bundle.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
