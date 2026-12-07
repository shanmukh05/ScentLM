#!/usr/bin/env python3
"""Push ScentLM checkpoints, docs, figures, tables, and model card to a private Hugging Face repo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

from scentlm.env import find_project_root, load_project_env


def build_model_card(root: Path, repo_id: str) -> str:
    tables_dir = root / "outputs" / "tables"
    bench_md = (tables_dir / "03_full_benchmark_table.md").read_text() if (tables_dir / "03_full_benchmark_table.md").exists() else ""
    zs_md = (tables_dir / "03_zero_shot_table.md").read_text() if (tables_dir / "03_zero_shot_table.md").exists() else ""
    eda_md = (tables_dir / "01_dataset_summary.md").read_text() if (tables_dir / "01_dataset_summary.md").exists() else ""

    return f"""---
license: mit
base_model: LiquidAI/LFM3-1.7B
datasets:
  - cvlab/new-york-smells
tags:
  - olfaction
  - electronic-nose
  - thought-transfer
  - scent-transfer
  - lfm3
  - multimodal
  - mid-layer-injection
---

# ScentLM — *Scent Transfer* into Frozen `LiquidAI/LFM3-1.7B`

Private research artifact repository (`{repo_id}`) containing trained Stage 1 raw olfactory encoder checkpoints, Stage 2 mid-layer olfactory adapters across LFM3-1.7B's 24-layer tri-hybrid stack, full evaluation dumps, blog figures, Draw.io architecture diagrams, and documentation.

## Repository Contents

- `checkpoints/` — Stage 1 raw olfactory encoders (`stage1_*.pt`) & Stage 2 LFM3 mid-layer olfactory adapters (`stage2_obj_L*.pt`, `stage2_session_L*.pt`). Note: `LiquidAI/LFM3-1.7B` remains 100% frozen; only the lightweight ~13M-param adapter weights are stored here.
- `results/` — Complete JSON & NPZ evaluation outputs (`benchmarks.json`, `layer_sweep.json`, `post_eval.json`, `test_latents.npz`).
- `figures/` — Publication-ready PNG/SVG figures (before, during, and after training).
- `tables/` — Markdown & JSON summary tables.
- `docs/` — Project documentation and editable `.drawio` architecture diagrams + previews.
- `configs/` — Exact YAML hyperparameter configurations.

---

{bench_md}

---

{zs_md}

---

{eda_md}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="", help="Target private HF repo (default: <whoami>/ScentLM-LFM3-1.7B)")
    parser.add_argument("--include-local-checkpoints", action="store_true")
    args = parser.parse_args()

    load_project_env()
    root = find_project_root()
    api = HfApi()
    username = api.whoami()["name"]
    repo_id = args.repo_id or f"{username}/ScentLM-LFM3-1.7B"

    print(f"Ensuring private Hugging Face model repo exists: {repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

    # Write & upload Model Card README.md
    card_path = root / "outputs" / "HF_MODEL_CARD.md"
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(build_model_card(root, repo_id))
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update ScentLM model card with benchmarks & zero-shot results",
    )

    uploads = [
        (root / "docs", "docs"),
        (root / "configs", "configs"),
        (root / "outputs" / "figures", "figures"),
        (root / "outputs" / "tables", "tables"),
        (root / "outputs" / "modal_results", "results"),
    ]
    if args.include_local_checkpoints and (root / "outputs" / "checkpoints").exists():
        uploads.append((root / "outputs" / "checkpoints", "checkpoints"))

    for local_dir, repo_dir in uploads:
        if local_dir.exists() and any(local_dir.iterdir()):
            print(f"Uploading {local_dir} -> {repo_id}/{repo_dir} ...")
            api.upload_folder(
                folder_path=str(local_dir),
                path_in_repo=repo_dir,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {repo_dir} artifacts",
            )

    print(f"Done! Private HF repo ready at: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
