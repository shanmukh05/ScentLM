#!/usr/bin/env python3
"""Before-Training EDA & Publication-Grade Blog Figure Generator.

Inspects cvlab/new-york-smells (olfaction config) and produces:
  - outputs/figures/01_split_and_class_distributions.{png,svg}
  - outputs/figures/01_raw_enose_waveforms.{png,svg}
  - outputs/figures/01_material_chemical_fingerprints.{png,svg}
  - outputs/figures/01_session_drift_umap.{png,svg}
  - outputs/tables/01_dataset_summary.md
  - outputs/tables/01_eda_stats.json
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from umap import UMAP

from scentlm.data.dataset import (
    SUPERVISED_TASKS,
    ZERO_SHOT_ATTRIBUTES,
    clean_label_text,
    load_full_olfaction_dataset,
)
from scentlm.data.preprocessing import compute_raw_kinetics
from scentlm.env import find_project_root, load_project_env


def setup_blog_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 240,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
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
    setup_blog_style()

    root = find_project_root()
    fig_dir = root / "outputs" / "figures"
    tbl_dir = root / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cvlab/new-york-smells (olfaction)...")
    full_ds, class_names = load_full_olfaction_dataset()
    n_total = len(full_ds)
    print(f"Loaded {n_total} total olfactory samples.")

    # Gather summary statistics
    split_stats = {}
    for col in ("split_objectlevel", "split_session", "split_uniform"):
        counts = Counter(full_ds[col])
        split_stats[col] = dict(counts)

    zs_stats = {}
    for attr in ZERO_SHOT_ATTRIBUTES:
        vals = [str(v or "").strip().lower() for v in full_ds[attr]]
        non_empty = [v for v in vals if v and v != "none" and v != "nan"]
        zs_stats[attr] = {
            "non_empty": len(non_empty),
            "unique_classes": len(set(non_empty)),
            "top_values": Counter(non_empty).most_common(12),
        }

    # --- Figure 1: Split & Class Distributions ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Scene distribution
    scene_counts = Counter(class_names["scene"][i] for i in full_ds["scene"])
    s_df = pd.DataFrame(scene_counts.most_common(), columns=["Scene", "Count"])
    sns.barplot(data=s_df, y="Scene", x="Count", hue="Scene", legend=False, palette="crest", ax=axes[0])
    axes[0].set_title("Scene Classes (8 total)")
    axes[0].set_xlabel("Samples")
    axes[0].set_ylabel("")

    # Top 15 Material classes
    mat_counts = Counter(clean_label_text(class_names["material"][i]) for i in full_ds["material"])
    m_df = pd.DataFrame(mat_counts.most_common(15), columns=["Material", "Count"])
    sns.barplot(data=m_df, y="Material", x="Count", hue="Material", legend=False, palette="viridis", ax=axes[1])
    axes[1].set_title("Top 15 Materials (of 51 classes)")
    axes[1].set_xlabel("Samples")
    axes[1].set_ylabel("")

    # Held-out Zero-Shot Attributes (indoor + material_state + top composition)
    zs_rows = []
    for attr_name, nice in [
        ("indoor", "Indoor/Outdoor"),
        ("material_state", "Biotic/Abiotic"),
    ]:
        for k, v in zs_stats[attr_name]["top_values"][:4]:
            zs_rows.append({"Attribute": f"{nice}: {k}", "Count": v, "Group": nice})
    for k, v in zs_stats["material_composition"]["top_values"][:6]:
        zs_rows.append({"Attribute": f"Comp: {k}", "Count": v, "Group": "Composition"})
    z_df = pd.DataFrame(zs_rows)
    sns.barplot(data=z_df, y="Attribute", x="Count", hue="Group", palette="magma", ax=axes[2])
    axes[2].set_title("Strictly Held-Out Zero-Shot Labels")
    axes[2].set_xlabel("Samples")
    axes[2].set_ylabel("")
    axes[2].legend(title="", loc="lower right")

    fig.suptitle(
        f"New York Smells (Olfaction): {n_total:,} Raw E-Nose Recordings — Supervised vs. Held-Out Zero-Shot Targets",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_fig(fig, fig_dir, "01_split_and_class_distributions")

    # --- Figure 2: Raw 32-Channel Cyranose Waveforms for Contrasting NYC Smells ---
    target_objects = ["coffee_tea", "pizza", "plants_shrub", "book", "fixtures_metal", "soil_rock"]
    obj_to_idx = {name: i for i, name in enumerate(class_names["object"])}

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), sharex=True, sharey=False)
    axes = axes.ravel()
    t_axis = np.arange(32)
    colors = plt.cm.turbo(np.linspace(0.05, 0.95, 32))

    obj_ids = full_ds["object"]
    for ax_i, obj_name in enumerate(target_objects):
        ax = axes[ax_i]
        cls_id = obj_to_idx.get(obj_name)
        match_indices = [i for i, o in enumerate(obj_ids) if o == cls_id]
        # Pick a representative sample with strong peak response
        best_idx = match_indices[0]
        best_peak = -1.0
        for idx in match_indices[:40]:
            kin = compute_raw_kinetics(
                full_ds[idx]["baseline_raw"], full_ds[idx]["sample_raw"], seq_len=32, use_derivative=False
            )
            peak = float(np.abs(kin[8:]).max())
            if peak > best_peak and peak < 5.0:
                best_peak = peak
                best_idx = idx
        row = full_ds[best_idx]
        kin = compute_raw_kinetics(row["baseline_raw"], row["sample_raw"], seq_len=32, use_derivative=False)
        for ch in range(32):
            ax.plot(t_axis, kin[:, ch], color=colors[ch], alpha=0.62, linewidth=1.0)
        ax.axvline(7.5, color="#0F172A", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.text(3.5, ax.get_ylim()[1] * 0.85, "Baseline", fontsize=8, ha="center", color="#475569")
        ax.text(19.5, ax.get_ylim()[1] * 0.85, "Active Sniff", fontsize=8, ha="center", color="#0F172A", fontweight="bold")
        loc = str(row["location"] or "")[:24]
        ax.set_title(f"{clean_label_text(obj_name).title()} ({row['material_label']})\n{loc}", fontsize=10.5)
        if ax_i >= 3:
            ax.set_xlabel("Resampled Time Step (T=32)")
        if ax_i % 3 == 0:
            ax.set_ylabel(r"$\Delta R / R_0$ Response")

    fig.suptitle(
        "Raw 32-Channel Conducting-Polymer Waveforms (Cyranose 320) Across Contrasting NYC Objects",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_fig(fig, fig_dir, "01_raw_enose_waveforms")

    # --- Figure 3: 32-Sensor Mean ΔR/R0 Chemical Fingerprints by Top Materials ---
    top_mats = [m for m, _ in Counter(full_ds["material"]).most_common(14)]
    mat_profiles = {}
    all_raw_means = np.empty((n_total, 32), dtype=np.float32)
    all_sp = np.empty((n_total, 32), dtype=np.float32)
    for i in range(n_total):
        r = full_ds[i]
        kin = compute_raw_kinetics(r["baseline_raw"], r["sample_raw"], seq_len=32, use_derivative=False)
        all_raw_means[i] = kin[8:].mean(axis=0)
        all_sp[i] = np.nan_to_num(np.asarray(r["smellprint_vector"], dtype=np.float32), nan=0.0)[:32]

    # Z-score across dataset for visual clarity
    z_raw_means = (all_raw_means - all_raw_means.mean(axis=0)) / (all_raw_means.std(axis=0) + 1e-6)
    z_raw_means = np.clip(z_raw_means, -3.0, 3.0)

    mat_ids = np.asarray(full_ds["material"])
    heat_rows = []
    heat_labels = []
    for m_id in top_mats:
        mask = mat_ids == m_id
        heat_rows.append(z_raw_means[mask].mean(axis=0))
        heat_labels.append(f"{clean_label_text(class_names['material'][m_id])} (n={mask.sum()})")
    heat_mat = np.stack(heat_rows, axis=0)

    fig, ax = plt.subplots(figsize=(14, 6.2))
    sns.heatmap(
        heat_mat,
        cmap="RdBu_r",
        center=0.0,
        xticklabels=[f"S{i+1}" for i in range(32)],
        yticklabels=heat_labels,
        cbar_kws={"label": r"Z-Scored Mean $\Delta R / R_0$ Response"},
        ax=ax,
    )
    ax.set_title(r"32-Sensor Chemical Fingerprint Matrix Across Top 14 Materials (Raw $\Delta R / R_0$)")
    ax.set_xlabel("Cyranose 320 Conducting-Polymer Sensor Channel")
    ax.set_ylabel("Material Category")
    plt.tight_layout()
    save_fig(fig, fig_dir, "01_material_chemical_fingerprints")

    # --- Figure 4: Raw UMAP — Semantic Structure vs. Session Sensor Drift ---
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(n_total, size=min(2500, n_total), replace=False)
    X_sub = PCA(n_components=20, random_state=42).fit_transform(z_raw_means[sub_idx])
    emb = UMAP(n_neighbors=20, min_dist=0.15, random_state=42).fit_transform(X_sub)

    scenes_sub = [class_names["scene"][full_ds[int(i)]["scene"]] for i in sub_idx]
    sessions_sub = [full_ds[int(i)]["session"] for i in sub_idx]
    top_sessions = {s for s, _ in Counter(sessions_sub).most_common(10)}
    sessions_lbl = [s if s in top_sessions else "other sessions" for s in sessions_sub]
    indoor_sub = [str(full_ds[int(i)]["indoor"] or "unknown").lower() for i in sub_idx]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=scenes_sub, s=11, alpha=0.72, linewidth=0, palette="tab10", ax=axes[0])
    axes[0].set_title(r"Raw $\Delta R / R_0$ UMAP — Colored by Scene (8)")
    axes[0].legend(markerscale=1.8, fontsize=7.5, loc="best", frameon=True)

    sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=indoor_sub, s=11, alpha=0.72, linewidth=0, palette="Set1", ax=axes[1])
    axes[1].set_title(r"Raw $\Delta R / R_0$ UMAP — Held-Out Indoor vs. Outdoor")
    axes[1].legend(markerscale=1.8, fontsize=8, loc="best", frameon=True)

    sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=sessions_lbl, s=11, alpha=0.72, linewidth=0, palette="Spectral", ax=axes[2])
    axes[2].set_title("Session Drift Diagnostic — Colored by Capture Session")
    axes[2].legend(markerscale=1.6, fontsize=6.5, loc="best", frameon=True, ncol=2)

    for ax in axes:
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    fig.suptitle(
        "Before Training: Raw Polymer Signal Geometry Reveals Both Scene Semantics and Session Drift",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, fig_dir, "01_session_drift_umap")

    # Save structured summary table + JSON
    summary = {
        "n_total": n_total,
        "splits": split_stats,
        "num_classes": {t: len(class_names[t]) for t in SUPERVISED_TASKS},
        "zero_shot_attributes": zs_stats,
        "num_sessions": len(set(full_ds["session"])),
        "num_locations": len(set(full_ds["location"])),
    }
    (tbl_dir / "01_eda_stats.json").write_text(json.dumps(summary, indent=2))

    md_lines = [
        "# Before-Training Dataset Summary (`cvlab/new-york-smells`)",
        "",
        f"- **Total raw e-nose recordings:** {n_total:,}",
        f"- **Distinct capture sessions:** {summary['num_sessions']}",
        f"- **Distinct NYC locations:** {summary['num_locations']}",
        "",
        "## Official Split Counts",
        "",
        "| Split Column | Train | Test | Other |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for col, cdict in split_stats.items():
        tr = cdict.get("train", 0)
        te = cdict.get("test", 0)
        oth = n_total - tr - te
        md_lines.append(f"| `{col}` | {tr:,} | {te:,} | {oth:,} |")

    md_lines += [
        "",
        "## Strictly Held-Out Zero-Shot Attributes (Ground Truth Available)",
        "",
        "| Attribute | Non-Empty Samples | Unique Values | Top Values |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for attr, st in zs_stats.items():
        top_str = ", ".join(f"`{k}` ({v})" for k, v in st["top_values"][:6])
        md_lines.append(f"| `{attr}` | {st['non_empty']:,} | {st['unique_classes']} | {top_str} |")

    (tbl_dir / "01_dataset_summary.md").write_text("\n".join(md_lines) + "\n")
    print(f"Wrote {tbl_dir / '01_dataset_summary.md'} and 01_eda_stats.json")


if __name__ == "__main__":
    main()
