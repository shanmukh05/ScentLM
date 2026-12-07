#!/usr/bin/env python3
"""After-Training Evaluation, Interpretability & Blog Report Generator.

Produces publication-grade post-training figures and Markdown tables:
  - outputs/figures/03_benchmark_comparison.{png,svg}
  - outputs/figures/03_zero_shot_semantic_transfer.{png,svg}
  - outputs/figures/03_logit_lens_emergence.{png,svg}
  - outputs/figures/03_latent_space_umap.{png,svg}
  - outputs/figures/03_scene_confusion_matrix.{png,svg}
  - outputs/tables/03_full_benchmark_table.md
  - outputs/tables/03_zero_shot_table.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from umap import UMAP

from scentlm.data.dataset import load_full_olfaction_dataset
from scentlm.env import find_project_root, load_project_env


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


def save_fig(fig: plt.Figure, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / (stem + '.png')} & .svg")


def main():
    load_project_env()
    setup_style()

    root = find_project_root()
    res_dir = root / "outputs" / "modal_results"
    fig_dir = root / "outputs" / "figures"
    tbl_dir = root / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    bench = json.loads((res_dir / "benchmarks.json").read_text())
    sweep = json.loads((res_dir / "layer_sweep.json").read_text())
    post = json.loads((res_dir / "post_eval.json").read_text())
    best_layer = int(post["best_layer"])

    # --- 1. Master Benchmark Comparison Table & Grouped Bar Chart (`split_objectlevel`) ---
    obj_b = bench["splits"]["split_objectlevel"]
    l0_entry = next((e for e in sweep["layers"] if e["layer"] == 0), None)
    fe = post["full_eval"]

    rows = [
        {"Model": "Chance (Official)", "Group": "Reference", "Scene T1": 12.5, "Material Bal": 2.0, "Object Bal": 2.0},
        {"Model": "COIP Smellprint (Paper)", "Group": "Official Paper", "Scene T1": 32.7, "Material Bal": 5.0, "Object Bal": 4.8},
        {"Model": "COIP CNN Raw (Paper)", "Group": "Official Paper", "Scene T1": 93.2, "Material Bal": 10.1, "Object Bal": 18.4},
        {"Model": "COIP Transformer Raw (Paper)", "Group": "Official Paper", "Scene T1": 87.4, "Material Bal": 14.5, "Object Bal": 16.1},
        {
            "Model": "Smellprint MLP (Ours)",
            "Group": "Classical/Raw",
            "Scene T1": obj_b["smellprint_mlp"]["scene"]["top1"],
            "Material Bal": obj_b["smellprint_mlp"]["material"]["bal_acc"],
            "Object Bal": obj_b["smellprint_mlp"]["object"]["bal_acc"],
        },
        {
            "Model": "Env-Only MLP (Confounder)",
            "Group": "Sanity Control",
            "Scene T1": obj_b["env_only_mlp"]["scene"]["top1"],
            "Material Bal": obj_b["env_only_mlp"]["material"]["bal_acc"],
            "Object Bal": obj_b["env_only_mlp"]["object"]["bal_acc"],
        },
        {
            "Model": "Raw 1D-CNN (Ours)",
            "Group": "Classical/Raw",
            "Scene T1": obj_b["raw_cnn"]["scene"]["top1"],
            "Material Bal": obj_b["raw_cnn"]["material"]["bal_acc"],
            "Object Bal": obj_b["raw_cnn"]["object"]["bal_acc"],
        },
        {
            "Model": "Raw Transformer (Ours)",
            "Group": "Classical/Raw",
            "Scene T1": obj_b["raw_transformer"]["scene"]["top1"],
            "Material Bal": obj_b["raw_transformer"]["material"]["bal_acc"],
            "Object Bal": obj_b["raw_transformer"]["object"]["bal_acc"],
        },
    ]
    if "coip_transformer_probe" in obj_b and "error" not in obj_b["coip_transformer_probe"]:
        cp = obj_b["coip_transformer_probe"]
        rows.append(
            {
                "Model": "COIP Transformer Probe (Repro)",
                "Group": "Official Paper",
                "Scene T1": cp["scene"]["top1"],
                "Material Bal": cp["material"]["bal_acc"],
                "Object Bal": cp["object"]["bal_acc"],
            }
        )

    rows += [
        {
            "Model": "Frozen LFM3 Text-Only",
            "Group": "Sanity Control",
            "Scene T1": fe["lfm3_text_only"]["scene"]["top1"],
            "Material Bal": fe["lfm3_text_only"]["material"]["bal_acc"],
            "Object Bal": fe["lfm3_text_only"]["object"]["bal_acc"],
        },
        {
            "Model": "ScentLM Shuffled-Smell",
            "Group": "Sanity Control",
            "Scene T1": fe["scentlm_shuffled"]["scene"]["top1"],
            "Material Bal": fe["scentlm_shuffled"]["material"]["bal_acc"],
            "Object Bal": fe["scentlm_shuffled"]["object"]["bal_acc"],
        },
        {
            "Model": "LFM3 Serialized-Stats Text",
            "Group": "Sanity Control",
            "Scene T1": fe["lfm3_serialized_stats"]["scene"]["top1"],
            "Material Bal": fe["lfm3_serialized_stats"]["material"]["bal_acc"],
            "Object Bal": fe["lfm3_serialized_stats"]["object"]["bal_acc"],
        },
    ]
    if l0_entry is not None:
        rows.append(
            {
                "Model": "ScentLM L0 (Soft-Prompt)",
                "Group": "Scent Transfer",
                "Scene T1": l0_entry["real_tasks"]["scene"]["top1"],
                "Material Bal": l0_entry["real_tasks"]["material"]["bal_acc"],
                "Object Bal": l0_entry["real_tasks"]["object"]["bal_acc"],
            }
        )
    rows.append(
        {
            "Model": f"ScentLM L{best_layer} (Ours, Frozen LFM3)",
            "Group": "Scent Transfer",
            "Scene T1": fe["scentlm_real"]["scene"]["top1"],
            "Material Bal": fe["scentlm_real"]["material"]["bal_acc"],
            "Object Bal": fe["scentlm_real"]["object"]["bal_acc"],
        }
    )

    df = pd.DataFrame(rows)
    df["Composite"] = ((df["Scene T1"] + df["Material Bal"] + df["Object Bal"]) / 3.0).round(2)

    # Write clean Markdown benchmark table
    md = [
        "# Master Benchmark Comparison (`cvlab/new-york-smells`, `split_objectlevel`)",
        "",
        "Official NY Smells metrics: **Scene (8)** = Top-1 Accuracy, **Material (51)** & **Object (49)** = Balanced Accuracy.",
        "",
        "| Model | Group | Scene Top-1 (%) | Material Bal. Acc (%) | Object Bal. Acc (%) | Composite (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        bold = "**" if f"ScentLM L{best_layer}" in r["Model"] else ""
        md.append(
            f"| {bold}{r['Model']}{bold} | {r['Group']} | {bold}{r['Scene T1']:.1f}{bold} | "
            f"{bold}{r['Material Bal']:.1f}{bold} | {bold}{r['Object Bal']:.1f}{bold} | {bold}{r['Composite']:.1f}{bold} |"
        )

    # Append hard `split_session` drift table
    if "split_session" in bench["splits"] and "split_session_best" in sweep:
        sb = bench["splits"]["split_session"]
        ss = sweep["split_session_best"]
        md += [
            "",
            "## Hard Sensor-Drift Generalization (`split_session` — Unseen Days)",
            "",
            "| Model | Scene Top-1 (%) | Material Bal. Acc (%) | Object Bal. Acc (%) | Composite (%) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        ses_rows = [
            ("Smellprint MLP", sb["smellprint_mlp"]),
            ("Env-Only MLP (Confounder)", sb["env_only_mlp"]),
            ("Raw 1D-CNN", sb["raw_cnn"]),
            ("Raw Transformer", sb["raw_transformer"]),
            (f"**ScentLM L{best_layer} (Ours, Frozen LFM3)**", ss["real_tasks"]),
            ("ScentLM Shuffled-Smell", ss["shuffled_tasks"]),
        ]
        for name, m in ses_rows:
            comp = (m["scene"]["top1"] + m["material"]["bal_acc"] + m["object"]["bal_acc"]) / 3.0
            md.append(
                f"| {name} | {m['scene']['top1']:.1f} | {m['material']['bal_acc']:.1f} | {m['object']['bal_acc']:.1f} | {comp:.1f} |"
            )

    (tbl_dir / "03_full_benchmark_table.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {tbl_dir / '03_full_benchmark_table.md'}")

    # Plot 1: Benchmark Comparison Chart (3 subplots: Scene, Material, Object)
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), sharey=True)
    group_colors = {
        "Reference": "#94A3B8",
        "Official Paper": "#3B82F6",
        "Classical/Raw": "#6366F1",
        "Sanity Control": "#EF4444",
        "Scent Transfer": "#10B981",
    }
    bar_colors = [group_colors[g] for g in df["Group"]]
    y_pos = np.arange(len(df))

    for ax, col_name, title in zip(
        axes,
        ["Scene T1", "Material Bal", "Object Bal"],
        ["Scene (8) — Top-1 Acc (%)", "Material (51) — Balanced Acc (%)", "Object (49) — Balanced Acc (%)"],
    ):
        bars = ax.barh(y_pos, df[col_name], color=bar_colors, edgecolor="#0F172A", linewidth=0.5, alpha=0.92)
        for bar, val in zip(bars, df[col_name]):
            ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)
        ax.set_title(title)
        ax.set_xlim(0, max(df[col_name]) * 1.18 + 3)
        ax.invert_yaxis()
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df["Model"], fontsize=9.5)
    fig.suptitle(
        f"Benchmark Comparison on cvlab/new-york-smells (split_objectlevel): Official Paper vs. Controls vs. ScentLM (L{best_layer})",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_fig(fig, fig_dir, "03_benchmark_comparison")

    # --- 2. Quantitative Zero-Shot Semantic Transfer Plot & Table ---
    zs = post["zero_shot_transfer"]
    zs_rows = []
    zs_md = [
        f"# Quantitative Zero-Shot Semantic Transfer (Best Layer L={best_layer})",
        "",
        "Attributes below were **strictly held out** from both Stage 1 and Stage 2 training.",
        "",
        "| Held-Out Attribute | # Classes | Chance Bal. (%) | Text-Only Bal. (%) | Shuffled-Smell Bal. (%) | **ScentLM Real Bal. (%)** | Gain vs. Shuffled |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    nice_names = {
        "indoor": "Indoor vs. Outdoor",
        "material_state": "Biotic vs. Abiotic",
        "material_composition": "Material Composition",
        "material_form": "Material Physical Form",
    }
    for attr, ad in zs.items():
        r_bal = ad["modes"]["real"]["bal_acc"]
        s_bal = ad["modes"]["shuffled"]["bal_acc"]
        t_bal = ad["modes"]["text_only"]["bal_acc"]
        ch = ad["chance_bal_acc"]
        gain = r_bal - s_bal
        zs_md.append(
            f"| `{attr}` ({nice_names.get(attr, attr)}) | {len(ad['classes'])} | {ch:.1f} | {t_bal:.1f} | {s_bal:.1f} | **{r_bal:.1f}** | **+{gain:.1f} pp** |"
        )
        for cond, val in [
            ("Chance", ch),
            ("Text-Only LFM3", t_bal),
            ("Shuffled-Smell Control", s_bal),
            (f"ScentLM L{best_layer} (Real)", r_bal),
        ]:
            zs_rows.append({"Attribute": nice_names.get(attr, attr), "Condition": cond, "Balanced Acc (%)": val})

    (tbl_dir / "03_zero_shot_table.md").write_text("\n".join(zs_md) + "\n")
    print(f"Wrote {tbl_dir / '03_zero_shot_table.md'}")

    if zs_rows:
        zdf = pd.DataFrame(zs_rows)
        fig, ax = plt.subplots(figsize=(12.5, 5.2))
        sns.barplot(
            data=zdf,
            x="Attribute",
            y="Balanced Acc (%)",
            hue="Condition",
            palette=["#94A3B8", "#64748B", "#EF4444", "#10B981"],
            edgecolor="#0F172A",
            linewidth=0.6,
            ax=ax,
        )
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f%%", fontsize=8.5, padding=2)
        ax.set_title(
            f"Zero-Shot Semantic Transfer on Strictly Held-Out Attributes (Frozen LFM3-1.7B, Layer L={best_layer})"
        )
        ax.set_xlabel("")
        ax.set_ylim(0, min(108, zdf["Balanced Acc (%)"].max() * 1.2 + 8))
        ax.legend(title="", loc="upper right", frameon=True)
        plt.tight_layout()
        save_fig(fig, fig_dir, "03_zero_shot_semantic_transfer")

    # --- 3. Logit Lens Emergence Plot (Layers 0..23) ---
    ll_samples = post.get("logit_lens", [])[:4]
    if ll_samples:
        fig, axes = plt.subplots(2, 2, figsize=(16, 9.2), sharex=True)
        axes = axes.ravel()
        for ax, sample in zip(axes, ll_samples):
            layers = [x["layer"] for x in sample["real"]]
            real_top1 = [x["top_tokens"][0]["prob"] * 100 for x in sample["real"]]
            shuf_top1 = [x["top_tokens"][0]["prob"] * 100 for x in sample["shuffled"]]
            ax.plot(layers, real_top1, "-o", color="#059669", lw=2.2, ms=5, label="Real Smell Top-1 Token Prob")
            ax.plot(layers, shuf_top1, "--x", color="#DC2626", lw=1.6, ms=4.5, label="Shuffled Smell Top-1 Prob")
            ax.axvline(best_layer, color="#CA8A04", linestyle=":", lw=2.0, label=f"Injection L={best_layer}")
            # Annotate emergent tokens at key layers after injection
            for l_mark in sorted({best_layer, min(23, best_layer + 4), 22, 23}):
                tok = sample["real"][l_mark]["top_tokens"][0]["token"].strip().replace("\n", "\\n")
                prob = sample["real"][l_mark]["top_tokens"][0]["prob"] * 100
                ax.annotate(
                    f"'{tok}'",
                    xy=(l_mark, prob),
                    xytext=(l_mark - 0.8, min(96, prob + 10)),
                    fontsize=8,
                    fontweight="bold",
                    color="#064E3B",
                )
            ax.set_title(f"{sample['object'].title()} — True Material: {sample['material']} ({sample['location'][:22]})", fontsize=10.5)
            ax.set_ylabel("Top-1 Token Probability (%)")
            ax.set_ylim(0, 105)
            ax.legend(fontsize=7.5, loc="upper left")
        axes[2].set_xlabel("LFM3-1.7B Layer Index (0..23)")
        axes[3].set_xlabel("LFM3-1.7B Layer Index (0..23)")
        fig.suptitle(
            f"Logit Lens Across Frozen LFM3-1.7B: Watching Raw Chemical Latents Crystallize into Words After L={best_layer}",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        plt.tight_layout()
        save_fig(fig, fig_dir, "03_logit_lens_emergence")

    # --- 4. Latent Space UMAP (Raw -> Stage 1 -> Stage 2 Layer L) ---
    lat_p = res_dir / "test_latents.npz"
    if lat_p.exists():
        lat = np.load(lat_p)
        _, class_names = load_full_olfaction_dataset()
        scenes = [class_names["scene"][int(i)] for i in lat["scene"]]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
        specs = [
            (r"Raw $\Delta R / R_0$ Mean (32-d)", lat["raw_mean"]),
            ("Stage 1 Raw Olfactory Encoder (256-d)", lat["stage1_pooled"]),
            (f"Stage 2 Layer-L{best_layer} Injected LLM Space (2048-d)", lat["stage2_layerL_mean"]),
        ]
        for ax, (title, mat) in zip(axes, specs):
            n_pca = min(30, mat.shape[1], mat.shape[0] - 1)
            xp = PCA(n_components=n_pca, random_state=42).fit_transform(mat)
            u = UMAP(n_neighbors=18, min_dist=0.15, random_state=42).fit_transform(xp)
            sns.scatterplot(x=u[:, 0], y=u[:, 1], hue=scenes, s=16, alpha=0.82, linewidth=0, palette="tab10", ax=ax)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
            ax.legend(markerscale=1.6, fontsize=7.5, loc="best", frameon=True)
        fig.suptitle(
            "Representation Geometry Across the Scent Transfer Pipeline (Test Set, Colored by Scene)",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        save_fig(fig, fig_dir, "03_latent_space_umap")

    # --- 5. Scene Confusion Matrix ---
    pred_scene = post["predictions_real"]["scene"]
    _, class_names = load_full_olfaction_dataset()
    cm = confusion_matrix(pred_scene["y_true"], pred_scene["y_pred"], labels=list(range(len(class_names["scene"]))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=class_names["scene"],
        yticklabels=class_names["scene"],
        cbar_kws={"label": "Row-Normalized Recall (%)"},
        ax=ax,
    )
    ax.set_title(f"ScentLM (Frozen LFM3-1.7B, Layer L={best_layer}) — Scene Confusion Matrix (Test Set)")
    ax.set_xlabel("Predicted Scene")
    ax.set_ylabel("True Scene")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    save_fig(fig, fig_dir, "03_scene_confusion_matrix")


if __name__ == "__main__":
    main()
