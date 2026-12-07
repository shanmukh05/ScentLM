#!/usr/bin/env python3
"""During-Training Analysis & Blog Figure Generator (W&B + Modal Results).

Generates publication-ready plots of training dynamics and the LFM3 tri-hybrid sweep:
  - outputs/figures/02_stage1_training_curves.{png,svg}
  - outputs/figures/02_stage2_training_dynamics.{png,svg}
  - outputs/figures/02_lfm3_trihybrid_layer_sweep.{png,svg}
  - outputs/tables/02_epoch_evolution_examples.md
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns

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


def save_fig(fig: plt.Figure, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / (stem + '.png')} & .svg")


def log_wandb_summary(root: Path):
    """Optionally query W&B API to record live run URLs for blog provenance."""
    api_key = os.environ.get("WANDB_API_KEY")
    project = os.environ.get("WANDB_PROJECT", "scentlm")
    if not api_key:
        return
    try:
        import wandb

        api = wandb.Api()
        entity = api.default_entity
        runs = list(api.runs(f"{entity}/{project}"))
        lines = ["# Weights & Biases Run Registry", "", f"Project: `{entity}/{project}`", ""]
        lines += ["| Run Name | Group | State | URL |", "| :--- | :--- | :---: | :--- |"]
        for r in runs[:20]:
            lines.append(f"| `{r.name}` | `{r.group or '-'}` | `{r.state}` | {r.url} |")
        (root / "outputs" / "tables" / "02_wandb_runs.md").write_text("\n".join(lines) + "\n")
        print(f"Synced {len(runs)} W&B runs into outputs/tables/02_wandb_runs.md")
    except Exception as exc:
        print(f"[Info] W&B API sync skipped: {exc}")


def main():
    load_project_env()
    setup_style()

    root = find_project_root()
    res_dir = root / "outputs" / "modal_results"
    fig_dir = root / "outputs" / "figures"
    tbl_dir = root / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    log_wandb_summary(root)

    # --- 1. Stage 1 Encoder Training Curves ---
    s1_obj_p = res_dir / "stage1_split_objectlevel.json"
    s1_ses_p = res_dir / "stage1_split_session.json"
    if s1_obj_p.exists():
        s1_obj = json.loads(s1_obj_p.read_text())
        s1_ses = json.loads(s1_ses_p.read_text()) if s1_ses_p.exists() else None

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
        for label, data, ls in [("Object-Level Split", s1_obj, "-"), ("Session-Drift Split", s1_ses, "--")]:
            if data is None:
                continue
            hist = data["history"]
            ep = [h["epoch"] for h in hist]
            axes[0].plot(ep, [h["train_loss"] for h in hist], linestyle=ls, marker="o", ms=3.5, label=label)
            axes[1].plot(ep, [h["scene"]["top1"] for h in hist], linestyle=ls, marker="o", ms=3.5, label=f"Scene T1 ({label})")
            axes[1].plot(ep, [h["material"]["bal_acc"] for h in hist], linestyle=ls, marker="s", ms=3.5, label=f"Mat Bal ({label})")
            axes[1].plot(ep, [h["object"]["bal_acc"] for h in hist], linestyle=ls, marker="^", ms=3.5, label=f"Obj Bal ({label})")

        axes[0].set_title("Stage 1 Raw Olfactory Encoder — Multi-Task Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Training Loss")
        axes[0].legend()

        axes[1].set_title("Stage 1 Test Generalization (Unseen Objects vs. Unseen Sessions)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].legend(fontsize=8, ncol=2)

        plt.tight_layout()
        save_fig(fig, fig_dir, "02_stage1_training_curves")

    # --- 2. Stage 2 Training Dynamics & Tri-Hybrid Layer Sweep ---
    sweep_p = res_dir / "layer_sweep.json"
    if not sweep_p.exists():
        print(f"Missing {sweep_p}; run Modal sweep first.")
        return

    sweep = json.loads(sweep_p.read_text())
    layers_data = sorted(sweep["layers"], key=lambda x: x["layer"])
    best_layer = int(sweep["best_layer"])

    # Hero Plot: LFM3-1.7B Tri-Hybrid Layer-Injection Sweep
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    # Shaded architectural bands for all 24 layers of LFM3-1.7B
    type_colors = {
        "conv": ("#CBD5E1", 0.28),
        "sliding_attention": ("#C4B5FD", 0.30),
        "full_attention": ("#93C5FD", 0.38),
    }
    for i, ltype in enumerate(LFM3_LAYER_TYPES):
        c, a = type_colors[ltype]
        ax1.axvspan(i - 0.45, i + 0.45, color=c, alpha=a, zorder=0)
        ax2.axvspan(i - 0.45, i + 0.45, color=c, alpha=a, zorder=0)

    xs = [d["layer"] for d in layers_data]
    scene_y = [d["real_tasks"]["scene"]["top1"] for d in layers_data]
    mat_y = [d["real_tasks"]["material"]["bal_acc"] for d in layers_data]
    obj_y = [d["real_tasks"]["object"]["bal_acc"] for d in layers_data]
    comp_y = [d["real_composite"] for d in layers_data]
    shuf_y = [d["shuffled_composite"] for d in layers_data]
    vloss_y = [d["best_val_loss"] for d in layers_data]

    ax1.plot(xs, scene_y, "-o", color="#0284C7", lw=2.3, ms=7, label="Scene (8) Top-1 Acc")
    ax1.plot(xs, comp_y, "-D", color="#059669", lw=2.8, ms=7.5, label="Composite Score (Paper Primary Avg)")
    ax1.plot(xs, obj_y, "-^", color="#7C3AED", lw=2.1, ms=6.5, label="Object (49) Balanced Acc")
    ax1.plot(xs, mat_y, "-s", color="#EA580C", lw=2.1, ms=6.5, label="Material (51) Balanced Acc")
    ax1.plot(xs, shuf_y, "--x", color="#DC2626", lw=1.8, ms=6, label="Shuffled-Smell Control (Composite)")

    best_entry = next(d for d in layers_data if d["layer"] == best_layer)
    ax1.annotate(
        f"Best: L{best_layer} ({best_entry['layer_type']})\nComp={best_entry['real_composite']:.1f}%",
        xy=(best_layer, best_entry["real_composite"]),
        xytext=(max(1, best_layer - 4.5), min(98, best_entry["real_composite"] + 16)),
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.8},
        fontsize=9.5,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#ECFDF5", "ec": "#059669"},
    )

    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Scent Transfer Across LiquidAI/LFM3-1.7B's 24-Layer Tri-Hybrid Stack (100% Frozen LLM)")
    p_conv = mpatches.Patch(color="#CBD5E1", alpha=0.55, label="ShortConv (k=7)")
    p_slid = mpatches.Patch(color="#C4B5FD", alpha=0.55, label="Sliding Attn (W=256)")
    p_full = mpatches.Patch(color="#93C5FD", alpha=0.65, label="Full Attention")
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles=handles + [p_conv, p_slid, p_full], loc="upper right", ncol=2, fontsize=8.5, frameon=True)

    ax2.plot(xs, vloss_y, "-o", color="#0F172A", lw=2.2, ms=6.5, label="Best Validation Causal LM Loss")
    ax2.set_ylabel("Val LM Loss")
    ax2.set_xlabel("Injection Layer Index L (0 = Embedding Soft-Prompt, 1..23 = Pre-Hook on model.model.layers[L])")
    ax2.set_xticks(range(24))
    ax2.set_xlim(-0.7, 23.7)
    ax2.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    save_fig(fig, fig_dir, "02_lfm3_trihybrid_layer_sweep")

    # Stage 2 Training Dynamics (comparing Layer 0 vs Best Layer vs a Conv Layer vs Late Layer)
    pick_layers = sorted({0, best_layer, 13, 18, 22} & {d["layer"] for d in layers_data})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    palette = sns.color_palette("Set2", n_colors=len(pick_layers))
    for col, l_idx in zip(palette, pick_layers):
        d = next(x for x in layers_data if x["layer"] == l_idx)
        ep = [h["epoch"] for h in d["history"]]
        lbl = f"L{l_idx:02d} ({d['layer_type']})"
        axes[0].plot(ep, [h["train_loss"] for h in d["history"]], "-", color=col, lw=2, label=lbl)
        axes[0].plot(ep, [h["val_loss"] for h in d["history"]], "--", color=col, lw=1.6)
        axes[1].plot(ep, [h["proj_grad_norm"] for h in d["history"]], "-o", color=col, ms=3.5, lw=1.8, label=lbl)
        axes[2].plot(ep, [h["learned_rms_scale"] for h in d["history"]], "-s", color=col, ms=3.5, lw=1.8, label=lbl)

    axes[0].set_title("Stage 2 Causal LM Loss (Solid=Train, Dashed=Val)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Projector Gradient Norm Through Frozen LFM3")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Grad Norm (clipped)")
    axes[1].legend(fontsize=8)

    axes[2].set_title("Learned Residual-Stream RMS Alignment Scale")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learned RMS Scale")
    axes[2].legend(fontsize=8)

    fig.suptitle("During-Training Dynamics Across Injection Depths in Frozen LFM3-1.7B", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, fig_dir, "02_stage2_training_dynamics")

    # Epoch-by-epoch qualitative evolution table for Best Layer
    snaps = best_entry.get("evolution_snapshots", [])
    if snaps:
        lines = [
            f"# During-Training Qualitative Evolution (Best Layer L={best_layer}, `{best_entry['layer_type']}`)",
            "",
            "How frozen `LiquidAI/LFM3-1.7B` learns to decode the exact same 5 raw test smells over Stage 2 training:",
            "",
        ]
        epochs_list = [s["epoch"] for s in snaps]
        header = "| Sample Location | Ground Truth | " + " | ".join(f"Epoch {e}" for e in epochs_list) + " |"
        sep = "| :--- | :--- | " + " | ".join(":---" for _ in epochs_list) + " |"
        lines += [header, sep]
        n_samples = len(snaps[0]["samples"])
        for i in range(n_samples):
            loc = snaps[0]["samples"][i]["location"]
            gt = snaps[0]["samples"][i]["ground_truth"]
            preds = [
                snaps[e_i]["samples"][i]["prediction"].replace("\n", " ").replace("|", "/")[:95]
                for e_i in range(len(snaps))
            ]
            lines.append(f"| {loc} | {gt} | " + " | ".join(preds) + " |")
        (tbl_dir / "02_epoch_evolution_examples.md").write_text("\n".join(lines) + "\n")
        print(f"Wrote {tbl_dir / '02_epoch_evolution_examples.md'}")


if __name__ == "__main__":
    main()
