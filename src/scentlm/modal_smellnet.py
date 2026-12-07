"""Modal GPU Orchestrator for ScentLM 2.0 (DeweiFeng/SmellNet + Frozen LFM3-1.7B).

Runs on NVIDIA L4 (~$0.80/hr) using persistent Volume `scentlm-vol` (`/vol/scentlm`):
- Reuses cached `LiquidAI/LFM3-1.7B` weights at `/vol/scentlm/hf_cache`
- Stores all SmellNet 2.0 checkpoints & results cleanly under `/vol/scentlm/smellnet/`
- Logs all training & showdown metrics to Weights & Biases (`shanmukh/scentlm`)
- Pushes checkpoints + results to private HF repo `tensorfiend/ScentLM-LFM3-1.7B`

Usage:
  scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action full
  scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action stage1
  scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action stage2 --layers 2,12
  scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action eval --layers 2,12
  scripts/modal_run.sh run src/scentlm/modal_smellnet.py --action push_hf
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

APP_NAME = "scentlm-smellnet-lfm3"
VOL_NAME = "scentlm-vol"
VOL_MOUNT = "/vol/scentlm"
SMELLNET_OUT = "/vol/scentlm/smellnet"
HF_REPO_ID = "tensorfiend/ScentLM-LFM3-1.7B"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "transformers>=5.0.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.30.0",
        "datasets>=3.0.0",
        "scikit-learn>=1.5.0",
        "numpy>=1.26.0",
        "scipy>=1.14.0",
        "pyyaml>=6.0",
        "python-dotenv>=1.0.0",
        "wandb>=0.19.0",
    )
    .add_local_dir("src/scentlm", remote_path="/root/src/scentlm")
    .add_local_dir("configs", remote_path="/root/configs")
)


def _setup_env() -> dict[str, str]:
    import sys

    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")
    hf_cache = f"{VOL_MOUNT}/hf_cache"
    Path(hf_cache).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = hf_cache
    os.environ["HF_HUB_CACHE"] = hf_cache
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return {"hf_cache": hf_cache}


def _secret_env() -> modal.Secret:
    from dotenv import dotenv_values

    vals = dotenv_values(".env.local")
    keep = {}
    for k in ("HF_TOKEN", "WANDB_API_KEY", "WANDB_PROJECT", "WANDB_ENTITY"):
        if vals.get(k):
            keep[k] = str(vals[k])
    keep.setdefault("WANDB_PROJECT", "scentlm")
    return modal.Secret.from_dict(keep)


@app.function(
    image=image,
    gpu="L4",
    timeout=1800,
    volumes={VOL_MOUNT: vol},
    secrets=[_secret_env()],
)
def run_stage1_remote(epochs: int = 50) -> dict:
    paths = _setup_env()
    from scentlm.smellnet.train_stage1 import train_stage1

    res = train_stage1(
        output_dir=SMELLNET_OUT,
        cache_dir=paths["hf_cache"],
        epochs=epochs,
        use_wandb=bool(os.environ.get("WANDB_API_KEY")),
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L4",
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[_secret_env()],
)
def run_stage2_kl_remote(injection_layer: int = 12, epochs: int = 8) -> dict:
    paths = _setup_env()
    vol.reload()
    from scentlm.smellnet.train_stage2_kl import train_stage2_kl

    res = train_stage2_kl(
        injection_layer=injection_layer,
        output_dir=SMELLNET_OUT,
        cache_dir=paths["hf_cache"],
        epochs=epochs,
        use_wandb=bool(os.environ.get("WANDB_API_KEY")),
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L4",
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[_secret_env()],
)
def run_showdown_eval_remote(layers: list[int]) -> dict:
    paths = _setup_env()
    vol.reload()
    import torch
    from scentlm.smellnet.dataset import prepare_smellnet
    from scentlm.smellnet.eval_showdown import evaluate_layer_showdown
    from scentlm.smellnet.lfm3_wrapper import load_frozen_lfm3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_smellnet(cache_dir=paths["hf_cache"])
    llm, tokenizer = load_frozen_lfm3(device=device)

    all_res = {}
    for layer in layers:
        all_res[f"L{layer:02d}"] = evaluate_layer_showdown(
            injection_layer=layer,
            output_dir=SMELLNET_OUT,
            cache_dir=paths["hf_cache"],
            llm=llm,
            tokenizer=tokenizer,
            prepared=data,
            include_viewer_bundle=True,
        )

    # Also log consolidated showdown metrics to W&B
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb

            run = wandb.init(project="scentlm", name="smellnet-showdown-eval", reinit=True)
            for k, m in all_res.items():
                run.summary.update(
                    {
                        f"{k}_seen_base_top1": m["seen_base_45"]["scentlm_top1"],
                        f"{k}_held5_cat_acc": m["held_out_5_unseen_foods"]["category_acc"]["scentlm"],
                        f"{k}_held5_allergen_f1": m["held_out_5_unseen_foods"]["allergen_safety"]["scentlm"]["f1"],
                        f"{k}_unseen_mix_allergen_f1": m["unseen_mixtures"]["allergen_safety"]["scentlm"]["f1"],
                        f"{k}_unseen_mix_ing_recall": m["unseen_mixtures"]["ingredient_recall"]["scentlm"],
                        f"{k}_tool_json_acc": m["edge_json_tool_calling"]["scentlm_exact_allergen_acc"],
                    }
                )
            run.finish()
        except Exception as e:
            print(f"[Eval] W&B summary skipped: {e}")

    (Path(SMELLNET_OUT) / "results" / "showdown_all_layers.json").write_text(json.dumps(all_res, indent=2))
    vol.commit()
    return all_res


@app.function(
    image=image,
    gpu="L4",
    timeout=1800,
    volumes={VOL_MOUNT: vol},
    secrets=[_secret_env()],
)
def run_gallery_only_remote(injection_layer: int, max_new_tokens: int = 180) -> dict:
    paths = _setup_env()
    vol.reload()
    from scentlm.smellnet.eval_showdown import regenerate_gallery_only

    res = regenerate_gallery_only(
        injection_layer=injection_layer,
        output_dir=SMELLNET_OUT,
        cache_dir=paths["hf_cache"],
        max_new_tokens=max_new_tokens,
    )
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="L4",
    timeout=2400,
    volumes={VOL_MOUNT: vol},
    secrets=[_secret_env()],
)
def run_proof_suite_remote(injection_layer: int = 2, refresh_gallery: bool = True) -> dict:
    paths = _setup_env()
    vol.reload()
    from scentlm.smellnet.proof_suite import run_proof_suite

    res = run_proof_suite(
        injection_layer=injection_layer,
        output_dir=SMELLNET_OUT,
        cache_dir=paths["hf_cache"],
        refresh_gallery=refresh_gallery,
    )
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb

            run = wandb.init(project="scentlm", name=f"smellnet-proof-suite-L{injection_layer:02d}", reinit=True)
            pc = res["proof_c_entity_first_and_safety"]
            run.summary.update(
                {
                    "entity_first_json_valid": pc["entity_first_json_scentlm"]["valid_json_rate"],
                    "entity_first_json_f1": pc["entity_first_json_scentlm"]["f1"],
                    "entity_first_json_acc": pc["entity_first_json_scentlm"]["accuracy"],
                    "entity_first_json_shuffled_f1": pc["entity_first_json_shuffled"]["f1"],
                    "unseen_safety_f1": pc["unseen_safety_prompt_scentlm"]["f1"],
                    "unseen_safety_acc": pc["unseen_safety_prompt_scentlm"]["accuracy"],
                }
            )
            run.finish()
        except Exception as e:
            print(f"[Proof Suite] W&B skipped: {e}")
    vol.commit()
    return res


@app.function(
    image=image,
    timeout=1200,
    volumes={VOL_MOUNT: vol},
    secrets=[_secret_env()],
)
def push_smellnet_to_hf_remote() -> str:
    _setup_env()
    vol.reload()
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=SMELLNET_OUT,
        path_in_repo="smellnet_v2",
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message="Upload ScentLM 2.0 (SmellNet GC-MS + 1.90M KL-distilled LFM3-1.7B) checkpoints & results",
    )
    return f"https://huggingface.co/{HF_REPO_ID}/tree/main/smellnet_v2"


@app.function(image=image, timeout=600, volumes={VOL_MOUNT: vol})
def fetch_results_bundle_remote() -> dict[str, str]:
    vol.reload()
    res_dir = Path(SMELLNET_OUT) / "results"
    bundle = {}
    if res_dir.exists():
        for p in sorted(res_dir.glob("*.json")):
            bundle[p.name] = p.read_text()
    return bundle


@app.local_entrypoint()
def main(
    action: str = "full",
    layers: str = "2,12",
    stage1_epochs: int = 50,
    stage2_epochs: int = 8,
):
    layer_list = [int(x.strip()) for x in layers.split(",") if x.strip()]
    local_res_dir = Path("outputs/smellnet/results")
    local_res_dir.mkdir(parents=True, exist_ok=True)

    if action in ("stage1", "full"):
        print("=== [1/4] Launching Stage 1 GC-MS MOX Encoder on Modal L4 ===")
        s1 = run_stage1_remote.remote(epochs=stage1_epochs)
        print("Stage 1 complete! Base45 Top-1:", s1["gcms_encoder"]["base_test_seen_45"].get("base_top1"))

    if action in ("stage2", "full"):
        print(f"=== [2/4] Launching Stage 2 Zero-Template KL Distillation in parallel for layers {layer_list} ===")
        # First pre-generate teacher corpus cleanly OR let L=12/L=02 run in parallel (tiny 25s overlap is fine,
        # or run first layer's teacher gen cleanly: actually running both in parallel avoids waiting 6 min!)
        handles = [run_stage2_kl_remote.spawn(injection_layer=l, epochs=stage2_epochs) for l in layer_list]
        for l, h in zip(layer_list, handles):
            r = h.get()
            print(f"Stage 2 L={l:02d} complete! Final loss={r['history'][-1]['train_loss']}")

    if action in ("eval", "full"):
        print(f"=== [3/4] Launching Showdown Evaluation for layers {layer_list} ===")
        ev = run_showdown_eval_remote.remote(layers=layer_list)
        for k, m in ev.items():
            print(
                f"  {k} | Base45={m['seen_base_45']['scentlm_top1']*100:.1f}% "
                f"(Cls->Txt {m['seen_base_45']['classifier_to_text_top1']*100:.1f}%) | "
                f"Held5 Cat={m['held_out_5_unseen_foods']['category_acc']['scentlm']*100:.1f}% | "
                f"UnseenMix Allergen F1={m['unseen_mixtures']['allergen_safety']['scentlm']['f1']*100:.1f}% "
                f"(Cls->Txt {m['unseen_mixtures']['allergen_safety']['classifier_to_text']['f1']*100:.1f}%) | "
                f"Tool JSON Acc={m['edge_json_tool_calling']['scentlm_exact_allergen_acc']*100:.1f}%"
            )

    if action == "gallery":
        print(f"=== Regenerating full-sentence 60-sample galleries in parallel for layers {layer_list} ===")
        handles = [run_gallery_only_remote.spawn(injection_layer=l, max_new_tokens=180) for l in layer_list]
        for l, h in zip(layer_list, handles):
            r = h.get()
            print(f"Gallery L={l:02d} complete! Samples={r['num_samples']}")

    if action == "proof":
        print(f"=== Running 3 Modality-Injection Proofs + Gallery Refresh for L={layer_list[0]:02d} ===")
        pr = run_proof_suite_remote.remote(injection_layer=layer_list[0], refresh_gallery=True)
        pc = pr["proof_c_entity_first_and_safety"]
        print(
            f"Proof C | Entity-First JSON F1={pc['entity_first_json_scentlm']['f1']*100:.1f}% "
            f"(Acc={pc['entity_first_json_scentlm']['accuracy']*100:.1f}%, Valid={pc['entity_first_json_scentlm']['valid_json_rate']*100:.1f}%) "
            f"vs Shuffled F1={pc['entity_first_json_shuffled']['f1']*100:.1f}% | "
            f"Unseen Safety Prompt F1={pc['unseen_safety_prompt_scentlm']['f1']*100:.1f}%"
        )

    if action in ("sync", "eval", "gallery", "proof", "full"):
        print("=== Syncing results JSONs locally to outputs/smellnet/results/ ===")
        bundle = fetch_results_bundle_remote.remote()
        for fname, content in bundle.items():
            (local_res_dir / fname).write_text(content)
        print(f"Synced {len(bundle)} result files: {sorted(bundle.keys())}")

    if action in ("push_hf", "full"):
        print(f"=== [4/4] Uploading checkpoints & results to private HF repo {HF_REPO_ID} ===")
        url = push_smellnet_to_hf_remote.remote()
        print("Uploaded to:", url)
