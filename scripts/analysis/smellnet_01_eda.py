"""Before-Training EDA & Visualizations for ScentLM 2.0 on DeweiFeng/SmellNet.

Generates clean publication-grade PNG+SVG figures under `outputs/smellnet/figures/`:
  1. `01_eda_mox_waveforms` — 4-ch raw MOX waveforms comparing contrasting foods & unseen mixtures
  2. `02_eda_gcms_space`    — 50-food GC-MS UMAP + category cosine similarity matrix highlighting 5 held-out foods
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap

from scentlm.smellnet.dataset import (
    FOOD_CATEGORIES,
    FOOD_TO_CATEGORY,
    HELD_OUT_BASE_FOODS,
    MIXTURE_ODORANTS,
    prepare_smellnet,
)

PALETTE = {
    "nut": "#D97706",
    "spice": "#DC2626",
    "herb": "#059669",
    "fruit": "#2563EB",
    "vegetable": "#7C3AED",
}


def main() -> None:
    out_fig = Path("outputs/smellnet/figures")
    out_tab = Path("outputs/smellnet/tables")
    out_fig.mkdir(parents=True, exist_ok=True)
    out_tab.mkdir(parents=True, exist_ok=True)

    data = prepare_smellnet()
    std_mean = data.standardizer.mean[:4]
    std_sd = data.standardizer.std[:4]

    def to_raw4(x_std: np.ndarray) -> np.ndarray:
        return x_std[:, :4] * std_sd + std_mean

    # ------------------------------------------------------------------
    # Figure 1: Contrasting 4-channel MOX Waveforms (Single vs Unseen Mixtures)
    # ------------------------------------------------------------------
    picks = [
        ("Single Nut (Held-Out): Cashew", data.base_test, lambda m: m["food"] == "cashew"),
        ("Single Spice: Cinnamon", data.base_test, lambda m: m["food"] == "cinnamon"),
        ("Single Fruit (Held-Out): Lemon", data.base_test, lambda m: m["food"] == "lemon"),
        ("Unseen Mix: 20% Almond + 80% Coriander", data.mix_test_unseen, lambda m: m.get("mix_name") == "almond20_coriander80"),
        ("Unseen Mix: 33% Almond + 33% Peach + 33% Coriander", data.mix_test_unseen, lambda m: m.get("mix_name") == "almond33_peach33_coriander33"),
        ("Unseen Mix: 80% Cumin + 20% Almond", data.mix_test_unseen, lambda m: m.get("mix_name") == "almond20_cumin80" or m.get("mix_name") == "cumin80_almond20"),
    ]
    ch_names = ["NO2", "C2H5OH", "VOC", "CO"]
    ch_colors = ["#2563EB", "#D97706", "#059669", "#DC2626"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), dpi=200)
    for ax, (title, split, pred) in zip(axes.flat, picks):
        idx = next((i for i, m in enumerate(split.meta) if pred(m)), 0)
        raw4 = to_raw4(split.x[idx])
        t = np.arange(len(raw4))
        for c in range(4):
            # Normalize per channel relative to t=0 for clean visual overlay
            v = raw4[:, c]
            v_norm = (v - v.mean()) / (v.std() + 1e-5)
            ax.plot(t, v_norm, label=ch_names[c], color=ch_colors[c], lw=1.8, alpha=0.9)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        ax.set_xlabel("Window step", fontsize=8.5, color="#475569")
        ax.set_ylabel("Normalized MOX z", fontsize=8.5, color="#475569")
        ax.grid(alpha=0.22, linestyle="--")
    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=True, ncol=2)
    fig.suptitle("SmellNet 4-Channel MOX Sensor Signatures: Single Foods vs. Unseen Mixtures", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "svg"):
        fig.savefig(out_fig / f"01_eda_mox_waveforms.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: GC-MS 50-Food Chemical Space (UMAP + Category Cosine Matrix)
    # ------------------------------------------------------------------
    emb = umap.UMAP(n_neighbors=8, min_dist=0.25, metric="cosine", random_state=42).fit_transform(data.gcms_matrix)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})

    for cat, foods in FOOD_CATEGORIES.items():
        idxs = [data.food_to_idx[f] for f in foods if f in data.food_to_idx]
        seen_i = [i for i in idxs if data.food_names[i] not in HELD_OUT_BASE_FOODS]
        held_i = [i for i in idxs if data.food_names[i] in HELD_OUT_BASE_FOODS]
        ax1.scatter(emb[seen_i, 0], emb[seen_i, 1], c=PALETTE[cat], s=58, alpha=0.88, label=cat.title(), edgecolors="white", lw=0.6)
        if held_i:
            ax1.scatter(emb[held_i, 0], emb[held_i, 1], c=PALETTE[cat], s=180, marker="*", edgecolors="#0F172A", lw=1.1, zorder=5)
            for i in held_i:
                ax1.annotate(
                    f"★ {data.food_names[i]}",
                    (emb[i, 0], emb[i, 1]),
                    xytext=(6, 4),
                    textcoords="offset points",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#0F172A",
                )
        # Annotate a few landmark foods
        for f in ("almond", "peanuts", "cinnamon", "cloves", "mint", "coriander", "mandarin_orange", "cabbage", "garlic"):
            if f in foods and f in data.food_to_idx:
                i = data.food_to_idx[f]
                ax1.annotate(f.replace("_", " "), (emb[i, 0], emb[i, 1]), xytext=(4, -9), textcoords="offset points", fontsize=7.5, color="#334155")

    ax1.set_title("GC-MS Chemical Space (50 Foods, ★ = 5 Held-Out Zero-Shot Foods)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("UMAP-1 (Cosine)", fontsize=9)
    ax1.set_ylabel("UMAP-2 (Cosine)", fontsize=9)
    ax1.legend(loc="best", fontsize=8.5, frameon=True)
    ax1.grid(alpha=0.2, linestyle="--")

    # Category-by-Category mean GC-MS cosine similarity
    cats = list(FOOD_CATEGORIES.keys())
    sim_mat = np.zeros((len(cats), len(cats)), dtype=np.float32)
    M = data.gcms_matrix
    full_sim = M @ M.T
    for r, c1 in enumerate(cats):
        i1 = [data.food_to_idx[f] for f in FOOD_CATEGORIES[c1] if f in data.food_to_idx]
        for c, c2 in enumerate(cats):
            i2 = [data.food_to_idx[f] for f in FOOD_CATEGORIES[c2] if f in data.food_to_idx]
            vals = [full_sim[a, b] for a in i1 for b in i2 if a != b]
            sim_mat[r, c] = float(np.mean(vals))

    im = ax2.imshow(sim_mat, cmap="RdYlBu_r", vmin=-0.35, vmax=0.55)
    ax2.set_xticks(range(len(cats)))
    ax2.set_yticks(range(len(cats)))
    ax2.set_xticklabels([c.title() for c in cats], fontsize=9)
    ax2.set_yticklabels([c.title() for c in cats], fontsize=9)
    for r in range(len(cats)):
        for c in range(len(cats)):
            ax2.text(c, r, f"{sim_mat[r, c]:+.2f}", ha="center", va="center", fontsize=9, fontweight="bold", color="#0F172A")
    ax2.set_title("Mean Pairwise GC-MS Cosine by Category", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_fig / f"02_eda_gcms_space.{ext}", bbox_inches="tight")
    plt.close(fig)

    # Save EDA dataset summary JSON
    summary = {
        "dataset": "DeweiFeng/SmellNet",
        "splits": {
            "base_train": int(len(data.base_train.x)),
            "base_test": int(len(data.base_test.x)),
            "mix_train_seen": int(len(data.mix_train_seen.x)),
            "mix_test_seen": int(len(data.mix_test_seen.x)),
            "mix_test_unseen": int(len(data.mix_test_unseen.x)),
        },
        "num_foods": len(data.food_names),
        "num_seen_mixtures": len(set(m["mix_name"] for m in data.mix_train_seen.meta)),
        "num_unseen_mixtures": len(set(m["mix_name"] for m in data.mix_test_unseen.meta)),
        "held_out_foods": sorted(HELD_OUT_BASE_FOODS),
        "mixture_odorants": MIXTURE_ODORANTS,
    }
    (out_tab / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved SmellNet EDA figures & summary:", summary)


if __name__ == "__main__":
    main()
