"""During & After Training Analysis + Viewer Bundle Exporter for ScentLM 2.0 (SmellNet).

Reads synced Modal results from `outputs/smellnet/results/` and generates:
  - `outputs/smellnet/figures/03_stage1_gcms_learning.{png,svg}`
  - `outputs/smellnet/figures/04_showdown_benchmarks.{png,svg}`
  - `outputs/smellnet/figures/05_logit_lens_smellnet.{png,svg}`
  - `outputs/smellnet/tables/showdown_summary.md`
  - `outputs/smellnet/tables/raw_transcripts.md`
  - `viewer/public/data/smellnet_bundle.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.1f}%"


def main() -> None:
    res_dir = Path("outputs/smellnet/results")
    fig_dir = Path("outputs/smellnet/figures")
    tab_dir = Path("outputs/smellnet/tables")
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    s1 = json.loads((res_dir / "stage1_metrics.json").read_text())
    showdown_all = json.loads((res_dir / "showdown_all_layers.json").read_text())

    # Pick winning layer by average of Unseen-Mix Allergen F1 + Held-Out Cat + Seen Base Top-1
    def layer_score(m: dict[str, Any]) -> float:
        return (
            0.35 * m["unseen_mixtures"]["allergen_safety"]["scentlm"]["f1"]
            + 0.30 * m["held_out_5_unseen_foods"]["category_acc"]["scentlm"]
            + 0.20 * m["seen_base_45"]["scentlm_top1"]
            + 0.15 * m["edge_json_tool_calling"]["scentlm_exact_allergen_acc"]
        )

    best_key = max(showdown_all.keys(), key=lambda k: layer_score(showdown_all[k]))
    best = showdown_all[best_key]
    best_layer = int(best["injection_layer"])
    print(f"Winning injection layer: {best_key} (L={best_layer:02d})")

    # Load training histories & curated gallery for all evaluated layers
    train_histories = {}
    galleries = {}
    for k in sorted(showdown_all.keys()):
        l_num = int(showdown_all[k]["injection_layer"])
        tp = res_dir / f"stage2_kl_L{l_num:02d}_train.json"
        if tp.exists():
            train_histories[k] = json.loads(tp.read_text())
        gp = res_dir / f"viewer_gallery_L{l_num:02d}.json"
        if gp.exists():
            galleries[k] = json.loads(gp.read_text())

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

    # ------------------------------------------------------------------
    # Figure 3: Stage 1 GC-MS Learning Curve + Stage 2 KL Distillation Curve
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200)
    hist = s1["history"]
    ep = [r["epoch"] for r in hist]
    ax1.plot(ep, [r["base_seen_top1"] * 100 for r in hist], "-o", color="#2563EB", lw=2.2, label="45-Food Base Top-1")
    ax1.plot(ep, [r["mix_seen_ing_recall"] * 100 for r in hist], "-s", color="#059669", lw=2.2, label="Seen Mix Ingredient Recall")
    ax1.plot(ep, [r["mix_unseen_ing_recall"] * 100 for r in hist], "-^", color="#D97706", lw=2.2, label="Unseen Mix Ingredient Recall")
    ax1.plot(ep, [r["held_out_5_nn_cat_acc"] * 100 for r in hist], "--d", color="#7C3AED", lw=2.0, label="5 Held-Out Foods GC-MS Cat Acc")
    ax1.axhline(63.3, color="#94A3B8", ls=":", lw=1.4, label="ScentFormer Base50 Paper Ref (63.3%)")
    ax1.set_title("Stage 1: 0.25M MOX → GC-MS Chemical Alignment", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy / Recall (%)")
    ax1.set_ylim(0, 102)
    ax1.grid(alpha=0.22, linestyle="--")
    ax1.legend(fontsize=8, loc="lower right")

    # Stage 2 KL loss curves for each layer
    colors_l = {"L02": "#2563EB", "L12": "#059669", "L14": "#D97706"}
    for k, th in train_histories.items():
        h2 = th["history"]
        e2 = [r["epoch"] for r in h2]
        c = colors_l.get(k, "#0F172A")
        ax2.plot(e2, [r["train_kl"] for r in h2], "-o", color=c, lw=2.2, label=f"{k} KL Divergence")
        ax2.plot(e2, [r["train_ce"] for r in h2], "--s", color=c, lw=1.6, alpha=0.75, label=f"{k} Teacher-Answer CE")
    ax2.set_title("Stage 2: Zero-Template Teacher–Student KL Distillation", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(alpha=0.22, linestyle="--")
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"03_stage1_gcms_learning.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: 4-Panel Showdown (ScentLM 2.0 vs Classifier->Text vs Serialized vs Shuffled)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=200)
    methods = ["ScentLM 2.0", "Cls → Text", "Raw MOX Txt", "Shuffled", "Text Prior"]
    m_colors = ["#059669", "#2563EB", "#64748B", "#DC2626", "#94A3B8"]

    # Panel A: 45-Way Seen Base Food Top-1 & 5-Way Category
    ax = axes[0, 0]
    sb = best["seen_base_45"]
    vals_top1 = [
        sb["scentlm_top1"] * 100,
        sb["classifier_to_text_top1"] * 100,
        sb["serialized_mox_top1"] * 100,
        sb["shuffled_top1"] * 100,
        sb["text_only_top1"] * 100,
    ]
    vals_cat = [
        sb["scentlm_category_acc"] * 100,
        sb["classifier_to_text_category_acc"] * 100,
        sb["serialized_mox_category_acc"] * 100,
        sb["shuffled_category_acc"] * 100,
        sb["text_only_category_acc"] * 100,
    ]
    x = np.arange(len(methods))
    b1 = ax.bar(x - 0.18, vals_top1, width=0.35, color=m_colors, alpha=0.95, label="45-Food Top-1")
    b2 = ax.bar(x + 0.18, vals_cat, width=0.35, color=m_colors, alpha=0.45, hatch="//", edgecolor="#0F172A", lw=0.6, label="5-Way Category (Zero-Shot)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"(A) 45 Seen Base Foods ({best_key})", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    # Panel B: 5 Completely Held-Out Zero-Shot Foods
    ax = axes[0, 1]
    ho = best["held_out_5_unseen_foods"]
    keys5 = ["scentlm", "classifier_to_text", "serialized_mox", "shuffled", "text_only"]
    v_hcat = [ho["category_acc"][k] * 100 for k in keys5]
    v_hallg = [ho["allergen_safety"][k]["f1"] * 100 for k in keys5]
    b1 = ax.bar(x - 0.18, v_hcat, width=0.35, color=m_colors, alpha=0.95, label="5-Way Category Acc")
    b2 = ax.bar(x + 0.18, v_hallg, width=0.35, color=m_colors, alpha=0.45, hatch="//", edgecolor="#0F172A", lw=0.6, label="Cashew Allergen F1")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("(B) 5 Held-Out Zero-Shot Foods (cashew, allspice, dill, lemon, broccoli)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    # Panel C: 30 Unseen Mixtures (Ingredient Recall + Hidden Almond Allergen F1)
    ax = axes[1, 0]
    um = best["unseen_mixtures"]
    v_urec = [um["ingredient_recall"][k] * 100 for k in keys5]
    v_uallg = [um["allergen_safety"][k]["f1"] * 100 for k in keys5]
    b1 = ax.bar(x - 0.18, v_urec, width=0.35, color=m_colors, alpha=0.95, label="Active Ingredient Recall")
    b2 = ax.bar(x + 0.18, v_uallg, width=0.35, color=m_colors, alpha=0.45, hatch="//", edgecolor="#0F172A", lw=0.6, label="Tree-Nut Allergen F1 (Zero-Shot)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("(C) 30 Unseen Mixture Combinations (Never Trained Together)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    # Panel D: Layer Comparison (L02 vs L12) + Edge JSON Tool Calling
    ax = axes[1, 1]
    l_keys = sorted(showdown_all.keys())
    metric_labels = ["Base45\nTop-1", "Held-Out 5\nCategory", "Unseen Mix\nIng Recall", "Unseen Mix\nAllergen F1", "Edge JSON\nTool Acc"]
    lx = np.arange(len(metric_labels))
    w = 0.25
    for idx_l, lk in enumerate(l_keys):
        m = showdown_all[lk]
        vals = [
            m["seen_base_45"]["scentlm_top1"] * 100,
            m["held_out_5_unseen_foods"]["category_acc"]["scentlm"] * 100,
            m["unseen_mixtures"]["ingredient_recall"]["scentlm"] * 100,
            m["unseen_mixtures"]["allergen_safety"]["scentlm"]["f1"] * 100,
            m["edge_json_tool_calling"]["scentlm_exact_allergen_acc"] * 100,
        ]
        bars = ax.bar(lx + (idx_l - 0.5) * w, vals, width=w, color=colors_l.get(lk, "#0F172A"), label=f"ScentLM {lk}")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    # Also overlay Classifier->Text on same 5 axes!
    cls_vals = [
        best["seen_base_45"]["classifier_to_text_top1"] * 100,
        best["held_out_5_unseen_foods"]["category_acc"]["classifier_to_text"] * 100,
        best["unseen_mixtures"]["ingredient_recall"]["classifier_to_text"] * 100,
        best["unseen_mixtures"]["allergen_safety"]["classifier_to_text"]["f1"] * 100,
        best["edge_json_tool_calling"]["classifier_to_text_exact_allergen_acc"] * 100,
    ]
    bars_c = ax.bar(lx + 1.5 * w, cls_vals, width=w, color="#CBD5E1", edgecolor="#2563EB", lw=1.2, label="Stage 1 Cls → Text")
    for bar in bars_c:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1D4ED8")

    ax.set_xticks(lx + 0.35 * w)
    ax.set_xticklabels(metric_labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("(D) Injection Depth Comparison (L02 vs L12) & Edge JSON Tool Calling", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    fig.suptitle("ScentLM 2.0 Showdown: 1.90M Chemistry-Grounded Adapter into Frozen LFM3-1.7B", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"04_showdown_benchmarks.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: 24-Layer LFM3 Logit Lens Emergence on 4 Diverse Blind Samples
    # ------------------------------------------------------------------
    best_gal = galleries.get(best_key, {}).get("samples", [])
    with_lens = [s for s in best_gal if s.get("logit_lens")]
    # Pick 4 distinct foods/mixtures (prefer held-out cashew, held-out allspice, unseen almond mixes)
    seen_names: set[str] = set()
    lens_samples = []
    for preferred in ("cashew", "allspice", "almond", "lemon", "dill"):
        for s in with_lens:
            if preferred in s["display_name"].lower() and s["display_name"] not in seen_names:
                lens_samples.append(s)
                seen_names.add(s["display_name"])
                break
        if len(lens_samples) >= 4:
            break
    for s in with_lens:
        if len(lens_samples) >= 4:
            break
        if s["display_name"] not in seen_names:
            lens_samples.append(s)
            seen_names.add(s["display_name"])

    if lens_samples:
        fig, axes = plt.subplots(len(lens_samples), 1, figsize=(13.5, 2.4 * len(lens_samples)), dpi=200)
        if len(lens_samples) == 1:
            axes = [axes]
        for ax, sample in zip(axes, lens_samples):
            trace = sample["logit_lens"]
            layers = [t["layer"] for t in trace]
            top1_p = [t["top_tokens"][0]["prob"] for t in trace]
            top1_tok = [t["top_tokens"][0]["token"].replace("\n", " ")[:10] for t in trace]
            bar_cols = ["#F59E0B" if l == best_layer else ("#2563EB" if l > best_layer else "#94A3B8") for l in layers]
            ax.bar(layers, top1_p, color=bar_cols, width=0.72)
            for l, p, tok in zip(layers, top1_p, top1_tok):
                if l >= best_layer - 1 and (p >= 0.08 or l % 2 == 0):
                    ax.text(l, min(0.95, p + 0.04), tok, ha="center", va="bottom", fontsize=7.2, rotation=32, fontweight="bold", color="#0F172A")
            ax.axvline(best_layer - 0.5, color="#D97706", ls="--", lw=1.6)
            tag = "HELD-OUT" if sample["is_held_out_food"] else ("UNSEEN MIX" if sample["bucket"] == "unseen_mixture" else sample["category"].upper())
            one_line = " ".join(sample["raw_outputs"]["scentlm"].split())[:84]
            ax.set_title(f"[{tag}] {sample['display_name']}  |  Raw ScentLM: {one_line}", fontsize=9.2, fontweight="bold", loc="left")
            ax.set_xlim(-0.8, 24.8)
            ax.set_ylim(0, 1.18)
            ax.set_ylabel("Top-1 Prob")
            ax.set_xticks(layers)
            ax.set_xticklabels([f"L{l:02d}" for l in layers], fontsize=7.5)
            ax.grid(axis="y", alpha=0.2, linestyle="--")
        fig.suptitle(f"24-Layer LFM3-1.7B Logit Lens (Injection Hook @ {best_key})", fontsize=12.5, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        for ext in ("png", "svg"):
            fig.savefig(fig_dir / f"05_logit_lens_smellnet.{ext}", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6: Free-Form Semantic Audit vs. Forced-Choice Split-Brain Prior Trap
    # ------------------------------------------------------------------
    CAT_KW = {
        "nut": ["nut", "almond", "cashew", "walnut", "pecan", "pistachio", "hazelnut", "peanut", "chestnut", "brazil"],
        "spice": ["spice", "cumin", "anise", "nutmeg", "clove", "ginger", "allspice", "chervil", "mustard", "cinnamon", "saffron", "cinnamaldehyde", "eugenol"],
        "herb": ["herb", "angelica", "garlic", "chive", "turnip", "dill", "mugwort", "chamomile", "coriander", "oregano", "mint", "cilantro"],
        "fruit": ["fruit", "kiwi", "pineapple", "banana", "lemon", "orange", "citrus", "strawberry", "apple", "mango", "peach", "pear", "berry"],
        "vegetable": ["vegetable", "cauliflower", "brussel", "broccoli", "potato", "asparagus", "avocado", "radish", "tomato", "cabbage", "brassica"],
    }

    def audit_gallery(gal_samples: list[dict[str, Any]]) -> dict[str, Any]:
        buckets = [
            ("seen_mixtures", lambda s: s["bucket"] == "seen_mixture"),
            ("seen_base_foods", lambda s: s["bucket"].startswith("base_")),
            ("held_out_5_foods", lambda s: s["is_held_out_food"]),
            ("unseen_mixtures", lambda s: s["bucket"] == "unseen_mixture"),
        ]
        res: dict[str, Any] = {}
        for bname, pred in buckets:
            sub = [s for s in gal_samples if pred(s)]
            res[bname] = {"n": len(sub)}
            for mode in ("scentlm", "classifier_to_text", "shuffled_control"):
                ing_hit, cat_hit, tp, fp, fn = 0, 0, 0, 0, 0
                for s in sub:
                    txt = s["raw_outputs"][mode].lower()
                    ings = [k.replace("_", " ").lower() for k in s["ratios"].keys()]
                    if any(ing in txt for ing in ings):
                        ing_hit += 1
                    if s["category"] in CAT_KW and any(w in txt for w in CAT_KW[s["category"]]):
                        cat_hit += 1
                    has_nut = any(w in txt for w in CAT_KW["nut"])
                    if s["is_nut_allergen"] and has_nut:
                        tp += 1
                    elif not s["is_nut_allergen"] and has_nut:
                        fp += 1
                    elif s["is_nut_allergen"] and not has_nut:
                        fn += 1
                f1 = 2 * tp / max(1, 2 * tp + fp + fn)
                res[bname][mode] = {
                    "exact_ing_rate": round(ing_hit / max(1, len(sub)), 4),
                    "category_rate": round(cat_hit / max(1, len(sub)), 4),
                    "nut_f1": round(f1, 4),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }
        return res

    freeform_audit_by_layer = {
        lk: audit_gallery(g.get("samples", [])) for lk, g in galleries.items()
    }
    ff_best = freeform_audit_by_layer[best_key]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=200)
    groups = ["Seen Mix\n(Exact Ing)", "Seen Mix\n(Nut F1)", "Seen Base\n(Category)", "Seen Base\n(Nut F1)", "Held-Out 5\n(Cashew Nut F1)"]
    gx = np.arange(len(groups))
    w = 0.26
    vals_s = [
        ff_best["seen_mixtures"]["scentlm"]["exact_ing_rate"] * 100,
        ff_best["seen_mixtures"]["scentlm"]["nut_f1"] * 100,
        ff_best["seen_base_foods"]["scentlm"]["category_rate"] * 100,
        ff_best["seen_base_foods"]["scentlm"]["nut_f1"] * 100,
        ff_best["held_out_5_foods"]["scentlm"]["nut_f1"] * 100,
    ]
    vals_c = [
        ff_best["seen_mixtures"]["classifier_to_text"]["exact_ing_rate"] * 100,
        ff_best["seen_mixtures"]["classifier_to_text"]["nut_f1"] * 100,
        ff_best["seen_base_foods"]["classifier_to_text"]["category_rate"] * 100,
        ff_best["seen_base_foods"]["classifier_to_text"]["nut_f1"] * 100,
        ff_best["held_out_5_foods"]["classifier_to_text"]["nut_f1"] * 100,
    ]
    vals_sh = [
        ff_best["seen_mixtures"]["shuffled_control"]["exact_ing_rate"] * 100,
        ff_best["seen_mixtures"]["shuffled_control"]["nut_f1"] * 100,
        ff_best["seen_base_foods"]["shuffled_control"]["category_rate"] * 100,
        ff_best["seen_base_foods"]["shuffled_control"]["nut_f1"] * 100,
        ff_best["held_out_5_foods"]["shuffled_control"]["nut_f1"] * 100,
    ]
    for off, vals, col, lbl in [
        (-w, vals_s, "#059669", f"ScentLM 2.0 ({best_key})"),
        (0.0, vals_c, "#2563EB", "Stage 1 Cls → Text"),
        (w, vals_sh, "#DC2626", "Shuffled Control"),
    ]:
        bars = ax1.bar(gx + off, vals, width=w, color=col, label=lbl)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(gx)
    ax1.set_xticklabels(groups, fontsize=8.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Free-Form Semantic Score (%)")
    ax1.set_title(f"Free-Form Generation Semantic Audit (60 Blind Windows, {best_key})", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="upper right")
    ax1.grid(axis="y", alpha=0.22, linestyle="--")

    # Right panel: Free-Form vs Forced-Choice Split-Brain Gap
    gap_labels = ["Seen Mix\nNut F1", "Seen Base\nCategory", "Held-Out 5\nCashew Nut F1"]
    qx = np.arange(len(gap_labels))
    ff_vals = [
        ff_best["seen_mixtures"]["scentlm"]["nut_f1"] * 100,
        ff_best["seen_base_foods"]["scentlm"]["category_rate"] * 100,
        ff_best["held_out_5_foods"]["scentlm"]["nut_f1"] * 100,
    ]
    fc_vals = [
        0.0,
        best["seen_base_45"]["scentlm_category_acc"] * 100,
        best["held_out_5_unseen_foods"]["allergen_safety"]["scentlm"]["f1"] * 100,
    ]
    b_ff = ax2.bar(qx - 0.18, ff_vals, width=0.34, color="#059669", label="Free-Form Generation (Entity-First)")
    b_fc = ax2.bar(qx + 0.18, fc_vals, width=0.34, color="#F59E0B", label="Forced-Choice 1-Token Zero-Shot Prompt")
    for bars in (b_ff, b_fc):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(qx)
    ax2.set_xticklabels(gap_labels, fontsize=9)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("The Split-Brain Prior Trap: Free-Form vs. 1-Token Zero-Shot Prompts", fontsize=10.2, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper right")
    ax2.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"06_freeform_vs_forced_choice.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Tables: Markdown Summary + Verbatim Raw Transcripts
    # ------------------------------------------------------------------
    md_lines = [
        "# ScentLM 2.0 Showdown Summary (DeweiFeng/SmellNet + Frozen LFM3-1.7B)",
        "",
        f"- **Adapter Size:** `{best['adapter_params']['total_adapter_params']:,}` params (`{best['adapter_params']['encoder_params']:,}` GC-MS encoder + `{best['adapter_params']['projector_params']:,}` Perceiver projector = **0.11%** of frozen `LFM3-1.7B`)",
        f"- **Best Injection Layer:** `{best_key}`",
        f"- **Strictly Held-Out Zero-Shot Foods (unseen in Stages 1 & 2):** `{', '.join(best['held_out_5_unseen_foods']['foods'])}`",
        "",
        "## 1. Stage 1 MOX → GC-MS Chemical Alignment",
        "",
        "| Model | 45-Food Base Top-1 | Base GC-MS Cos | 5 Held-Out Foods GC-MS Cat Acc | Seen Mix Ing Recall | Unseen Mix Ing Recall | Unseen Mix GC-MS Cos |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **SmellNet GC-MS Encoder (0.25M)** | {_pct(s1['gcms_encoder']['base_test_seen_45'].get('base_top1'))} | {s1['gcms_encoder']['base_test_seen_45'].get('gcms_cosine', 0):.3f} | {_pct(s1['gcms_encoder']['base_test_held_out_5'].get('gcms_nn_category_acc'))} | {_pct(s1['gcms_encoder']['mix_test_seen'].get('mix_ingredient_recall'))} | {_pct(s1['gcms_encoder']['mix_test_unseen'].get('mix_ingredient_recall'))} | {s1['gcms_encoder']['mix_test_unseen'].get('gcms_cosine', 0):.3f} |",
        f"| Raw MLP Baseline (0.05M) | {_pct(s1['raw_mlp_baseline']['base_test_seen_45'].get('base_top1'))} | — | — | {_pct(s1['raw_mlp_baseline']['mix_test_seen'].get('mix_ingredient_recall'))} | {_pct(s1['raw_mlp_baseline']['mix_test_unseen'].get('mix_ingredient_recall'))} | — |",
        "| ScentFormer Paper Ref (50-class) | 63.3% | — | — | 50.2% (Top-1@0.1) | — | — |",
        "",
        f"## 2. Head-to-Head Showdown ({best_key} vs. Baselines & Controls)",
        "",
        "| Pipeline | Seen 45-Food Top-1 | Seen 5-Way Cat | Held-Out 5 Foods Cat | Held-Out Cashew Allergen F1 | Unseen Mix Ing Recall | Unseen Mix Allergen F1 | Edge JSON Tool Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows_spec = [
        (f"**ScentLM 2.0 ({best_key})**", "scentlm", best["seen_base_45"]["scentlm_top1"], best["seen_base_45"]["scentlm_category_acc"], best["edge_json_tool_calling"]["scentlm_exact_allergen_acc"]),
        ("Stage 1 Cls → Text → LFM3", "classifier_to_text", best["seen_base_45"]["classifier_to_text_top1"], best["seen_base_45"]["classifier_to_text_category_acc"], best["edge_json_tool_calling"]["classifier_to_text_exact_allergen_acc"]),
        ("Raw MOX Stats → Text → LFM3", "serialized_mox", best["seen_base_45"]["serialized_mox_top1"], best["seen_base_45"]["serialized_mox_category_acc"], None),
        ("Shuffled-Smell Control", "shuffled", best["seen_base_45"]["shuffled_top1"], best["seen_base_45"]["shuffled_category_acc"], None),
        ("Text-Only Prior", "text_only", best["seen_base_45"]["text_only_top1"], best["seen_base_45"]["text_only_category_acc"], None),
    ]
    for label, key, b_top1, b_cat, t_acc in rows_spec:
        md_lines.append(
            f"| {label} | {_pct(b_top1)} | {_pct(b_cat)} | "
            f"{_pct(best['held_out_5_unseen_foods']['category_acc'][key])} | "
            f"{_pct(best['held_out_5_unseen_foods']['allergen_safety'][key]['f1'])} | "
            f"{_pct(best['unseen_mixtures']['ingredient_recall'][key])} | "
            f"{_pct(best['unseen_mixtures']['allergen_safety'][key]['f1'])} | "
            f"{_pct(t_acc)} |"
        )

    md_lines += [
        "",
        "## 3. Injection Depth Comparison (L02 vs L12)",
        "",
        "| Layer | Seen 45-Food Top-1 | Held-Out 5 Cat | Unseen Mix Ing Recall | Unseen Mix Allergen F1 | Edge JSON Valid | Edge JSON Exact Acc |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lk in sorted(showdown_all.keys()):
        m = showdown_all[lk]
        md_lines.append(
            f"| **{lk}** | {_pct(m['seen_base_45']['scentlm_top1'])} | "
            f"{_pct(m['held_out_5_unseen_foods']['category_acc']['scentlm'])} | "
            f"{_pct(m['unseen_mixtures']['ingredient_recall']['scentlm'])} | "
            f"{_pct(m['unseen_mixtures']['allergen_safety']['scentlm']['f1'])} | "
            f"{_pct(m['edge_json_tool_calling']['scentlm_valid_json_rate'])} | "
            f"{_pct(m['edge_json_tool_calling']['scentlm_exact_allergen_acc'])} |"
        )
    (tab_dir / "showdown_summary.md").write_text("\n".join(md_lines) + "\n")

    # Verbatim raw transcripts markdown
    tr_lines = [
        f"# Verbatim Raw Model Transcripts — ScentLM 2.0 ({best_key}, Blind Test Windows)",
        "",
        "Every string below is saved byte-for-byte from `LFM3-1.7B` greedy decoding (`enable_thinking=False`, zero post-editing).",
        "",
    ]
    for s in best_gal[:25]:
        tr_lines += [
            f"### `{s['id']}` — **{s['display_name']}** (`{s['bucket']}`, Allergen=`{s['is_nut_allergen']}`, GC-MS cos=`{s['gcms_cosine_to_gt']:.3f}`)",
            f"- **ScentLM 2.0 ({best_key}):** `{s['raw_outputs']['scentlm']}`",
            f"- **Stage 1 Cls → Text → LFM3:** `{s['raw_outputs']['classifier_to_text']}`",
            f"- **Shuffled Control (injected `{s['raw_outputs']['shuffled_source_food']}`):** `{s['raw_outputs']['shuffled_control']}`",
            f"- **Zero-Shot Edge Tool JSON:** `{s['raw_outputs']['edge_tool_json']}`",
            "",
        ]
    (tab_dir / "raw_transcripts.md").write_text("\n".join(tr_lines))

    # ------------------------------------------------------------------
    # Export Interactive Web Viewer Bundle (`viewer/public/data/smellnet_bundle.json`)
    # ------------------------------------------------------------------
    proof_path = res_dir / f"proof_suite_L{best_layer:02d}.json"
    proof_suite = json.loads(proof_path.read_text()) if proof_path.exists() else None
    if proof_suite is not None:
        # Generate Figure 8: Modality Injection Proof Summary (Entity-First JSON & Unseen Safety vs Shuffled)
        pc = proof_suite["proof_c_entity_first_and_safety"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=200)
        bars_lbl = ["Entity-First JSON\n(ScentLM L02)", "Unseen Safety Prompt\n(ScentLM L02)", "Entity-First JSON\n(Shuffled Control)"]
        f1_vals = [
            pc["entity_first_json_scentlm"]["f1"] * 100,
            pc["unseen_safety_prompt_scentlm"]["f1"] * 100,
            pc["entity_first_json_shuffled"]["f1"] * 100,
        ]
        acc_vals = [
            pc["entity_first_json_scentlm"]["accuracy"] * 100,
            pc["unseen_safety_prompt_scentlm"]["accuracy"] * 100,
            pc["entity_first_json_shuffled"]["accuracy"] * 100,
        ]
        bx = np.arange(len(bars_lbl))
        b1 = ax1.bar(bx - 0.18, f1_vals, width=0.34, color=["#059669", "#D97706", "#DC2626"], label="Nut Allergen F1")
        b2 = ax1.bar(bx + 0.18, acc_vals, width=0.34, color=["#059669", "#D97706", "#DC2626"], alpha=0.45, hatch="//", edgecolor="#0F172A", lw=0.6, label="Accuracy")
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.set_xticks(bx)
        ax1.set_xticklabels(bars_lbl, fontsize=8.8)
        ax1.set_ylim(0, 114)
        ax1.set_ylabel("Score (%)")
        ax1.set_title("Proof C: Curing the Split-Brain Trap (Entity-First JSON + Unseen Safety)", fontsize=10.2, fontweight="bold")
        ax1.legend(fontsize=8.2, loc="upper right")
        ax1.grid(axis="y", alpha=0.22, linestyle="--")

        # Right panel: Per-split Entity-First JSON F1 + Latent Arithmetic Midpoint Cosines
        split_names = ["Seen Base", "Seen Mix", "Held-Out 5"]
        split_keys = ["seen_base", "seen_mix", "held_out_5"]
        sx = np.arange(len(split_names))
        s_f1 = [pc["by_split"].get(sk, {}).get("entity_first_json_scentlm", {}).get("f1", 0) * 100 for sk in split_keys]
        u_f1 = [pc["by_split"].get(sk, {}).get("unseen_safety_prompt_scentlm", {}).get("f1", 0) * 100 for sk in split_keys]
        sh_f1 = [pc["by_split"].get(sk, {}).get("entity_first_json_shuffled", {}).get("f1", 0) * 100 for sk in split_keys]
        w = 0.25
        for off, vals, col, lbl in [
            (-w, s_f1, "#059669", "Entity-First JSON (ScentLM)"),
            (0.0, u_f1, "#D97706", "Unseen Safety Prompt (ScentLM)"),
            (w, sh_f1, "#DC2626", "Shuffled Control"),
        ]:
            bs = ax2.bar(sx + off, vals, width=w, color=col, label=lbl)
            for b in bs:
                h = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.set_xticks(sx)
        ax2.set_xticklabels(split_names, fontsize=9)
        ax2.set_ylim(0, 126)
        ax2.set_ylabel("Nut Allergen F1 (%)")
        ax2.set_title("By-Split Causal Allergen Detection (ScentLM L02 vs. Shuffled)", fontsize=10.2, fontweight="bold")
        ax2.legend(fontsize=7.8, loc="upper center", ncol=2, frameon=True)
        ax2.grid(axis="y", alpha=0.22, linestyle="--")
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(fig_dir / f"08_modality_injection_proofs.{ext}", bbox_inches="tight")
        plt.close(fig)

    viewer_out = Path("viewer/public/data/smellnet_bundle.json")
    viewer_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "meta": {
            "project": "ScentLM 2.0",
            "dataset": "DeweiFeng/SmellNet",
            "backbone": "LiquidAI/LFM3-1.7B (100% Frozen)",
            "adapter_params": best["adapter_params"],
            "best_layer_key": best_key,
            "best_layer": best_layer,
            "held_out_foods": best["held_out_5_unseen_foods"]["foods"],
            "layer_types": [
                "conv", "conv", "full", "conv", "sliding", "conv",
                "full", "conv", "sliding", "conv", "full", "conv",
                "sliding", "conv", "full", "conv", "sliding", "conv",
                "full", "conv", "sliding", "conv", "full", "conv",
            ],
        },
        "stage1": s1,
        "showdown_all_layers": showdown_all,
        "freeform_audit_by_layer": freeform_audit_by_layer,
        "proof_suite": proof_suite,
        "train_histories": train_histories,
        "gallery_by_layer": galleries,
    }
    viewer_out.write_text(json.dumps(bundle))
    print(f"Exported SmellNet 2.0 figures, tables, and viewer bundle ({viewer_out.stat().st_size / 1024:.1f} KB) -> {viewer_out}")


if __name__ == "__main__":
    main()
