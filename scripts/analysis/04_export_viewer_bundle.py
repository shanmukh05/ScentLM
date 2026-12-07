#!/usr/bin/env python3
"""Export all real Modal test-set results into a compact JSON bundle for the Interactive Web Viewer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from umap import UMAP

from scentlm.data.dataset import clean_label_text, prepare_split
from scentlm.env import find_project_root, load_project_env


LFM3_LAYER_TYPES = [
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
]


def main():
    load_project_env()
    root = find_project_root()
    res_dir = root / "outputs" / "modal_results"
    out_file = root / "viewer" / "public" / "data" / "demo_bundle.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    bench = json.loads((res_dir / "benchmarks.json").read_text())
    sweep = json.loads((res_dir / "layer_sweep.json").read_text())
    post = json.loads((res_dir / "post_eval.json").read_text())
    lat = np.load(res_dir / "test_latents.npz")

    sp = prepare_split(split_col="split_objectlevel")
    best_layer = int(post["best_layer"])

    # Compute 2D UMAP coordinates for all 1,036 test smells in Stage 2 Layer-L space
    z_mat = lat["stage2_layerL_mean"]
    xp = PCA(n_components=min(30, z_mat.shape[1]), random_state=42).fit_transform(z_mat)
    coords = UMAP(n_neighbors=18, min_dist=0.18, random_state=42).fit_transform(xp)
    # Normalize to [-1, 1] for crisp responsive canvas rendering
    coords = (coords - coords.mean(axis=0)) / (np.abs(coords - coords.mean(axis=0)).max(axis=0) + 1e-6)

    curated_ids = {s["test_idx"] for s in post["curated_samples"]}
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

    bundle = {
        "meta": {
            "model_id": "LiquidAI/LFM3-1.7B",
            "dataset_id": "cvlab/new-york-smells",
            "best_layer": best_layer,
            "viewer_layers": post["viewer_layers"],
            "layer_types": LFM3_LAYER_TYPES,
            "num_test_samples": len(sp.test_raw),
        },
        "benchmarks": {
            "official_paper_reference": bench["official_paper_reference"],
            "split_objectlevel": bench["splits"]["split_objectlevel"],
            "split_session": bench["splits"].get("split_session", {}),
            "full_eval": post["full_eval"],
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
        "zero_shot_transfer": post["zero_shot_transfer"],
        "logit_lens": post["logit_lens"],
        "interpolations": post["interpolations"],
        "curated_samples": post["curated_samples"],
        "umap_points": umap_points,
    }

    out_file.write_text(json.dumps(bundle))
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"Exported interactive web viewer bundle to {out_file} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
