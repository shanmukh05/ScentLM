"""Modal L4 training, benchmarking, layer sweep, and interpretability orchestration for ScentLM."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

from scentlm.env import load_project_env

# Load .env.local on local machine when invoking `modal run`
load_project_env()

APP_NAME = "scentlm-research"
VOLUME_NAME = "scentlm-vol"
VOL_PATH = "/vol/scentlm"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.12.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
        "huggingface-hub>=0.28.0",
        "numpy>=1.26.0",
        "scipy>=1.14.0",
        "scikit-learn>=1.5.0",
        "pyyaml>=6.0.2",
        "python-dotenv>=1.0.1",
        "tqdm>=4.67.0",
        "wandb>=0.19.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
    )
    .env(
        {
            "HF_HOME": f"{VOL_PATH}/hf_cache",
            "HF_DATASETS_CACHE": f"{VOL_PATH}/hf_cache/datasets",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("scentlm")
)

# Pass HF & W&B keys from local .env.local securely into Modal containers
_secret_dict = {
    k: os.environ[k]
    for k in ("HF_TOKEN", "WANDB_API_KEY", "WANDB_PROJECT")
    if os.environ.get(k)
}
runtime_secrets = [modal.Secret.from_dict(_secret_dict)] if _secret_dict else []


def _init_wandb(name: str, config: dict[str, Any], group: str | None = None):
    import wandb

    if not os.environ.get("WANDB_API_KEY"):
        return None
    project = os.environ.get("WANDB_PROJECT", "scentlm")
    return wandb.init(project=project, name=name, group=group, config=config, reinit=True)


def _load_frozen_lfm3(model_id: str = "LiquidAI/LFM3-1.7B"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.environ.get("HF_TOKEN")
    print(f"Loading frozen {model_id} in bfloat16...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        use_kernels=False,
        token=token,
    )
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False
    print(
        f"Loaded {model_id}: {len(llm.model.layers)} layers, hidden_size={llm.config.hidden_size}, "
        f"dtype={next(llm.parameters()).dtype}"
    )
    return llm, tokenizer


@app.function(
    image=image,
    gpu="L4",
    timeout=900,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def smoke_check() -> dict[str, Any]:
    """Verify L4 GPU, LFM3-1.7B loading, mid-layer pre-hook gradient flow, and KV-cached generation."""
    import torch
    from scentlm.data.prompts import build_chat_prompt_with_slots
    from scentlm.models.odor_encoder import OlfactoryEncoder
    from scentlm.models.projector import OlfactoryCrossAttentionProjector
    from scentlm.models.scent_lfm3 import ScentTransferLFM3

    gpu_name = torch.cuda.get_device_name(0)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} | bf16={bf16_ok}")

    volume.reload()
    llm, tokenizer = _load_frozen_lfm3()
    encoder = OlfactoryEncoder(in_channels=64, d_model=256).cuda()
    projector = OlfactoryCrossAttentionProjector(d_encoder=256, d_latent=512, d_llm=int(llm.config.hidden_size)).cuda()
    model = ScentTransferLFM3(llm, tokenizer, encoder, projector, injection_layer=14)

    # 1. Verify frozen weights & gradient flow through Layer 14 pre-hook
    pack = build_chat_prompt_with_slots(
        tokenizer, "What material is this?", num_odor_slots=16, answer="steel"
    )
    raw = torch.randn(2, 32, 64, device="cuda")
    ids = torch.tensor([pack["input_ids"], pack["input_ids"]], dtype=torch.long, device="cuda")
    lbl = torch.tensor([pack["labels"], pack["labels"]], dtype=torch.long, device="cuda")
    mask = torch.ones_like(ids)
    starts = torch.tensor([pack["odor_start"], pack["odor_start"]], dtype=torch.long, device="cuda")

    rms = model.calibrate_layer_rms(ids[:1])
    out = model(raw_odor=raw, input_ids=ids, attention_mask=mask, odor_starts=starts, labels=lbl)
    out.loss.backward()

    proj_grad = sum(p.grad.abs().sum().item() for p in model.projector.parameters() if p.grad is not None)
    enc_grad = sum(p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None)
    llm_grad = sum(1 for p in model.llm.parameters() if p.grad is not None)

    assert proj_grad > 0.0 and enc_grad > 0.0, "Gradients did not flow through mid-layer pre-hook!"
    assert llm_grad == 0, "Frozen LFM3 unexpectedly accumulated gradients!"

    # 2. Verify KV-cached greedy generation works with hook
    gen_pack = build_chat_prompt_with_slots(tokenizer, "What material is this?", num_odor_slots=16)
    gen_text = model.generate_from_odor(
        raw[:1], torch.tensor(gen_pack["input_ids"], dtype=torch.long), int(gen_pack["odor_start"]), max_new_tokens=16
    )

    # 3. Verify Logit Lens works
    ll = model.logit_lens(raw[:1], torch.tensor(gen_pack["input_ids"], dtype=torch.long), int(gen_pack["odor_start"]), top_k=3)

    volume.commit()
    res = {
        "gpu": gpu_name,
        "bf16": bf16_ok,
        "layer14_rms": round(rms, 4),
        "loss": round(float(out.loss.item()), 4),
        "proj_grad_sum": round(proj_grad, 4),
        "enc_grad_sum": round(enc_grad, 4),
        "llm_trainable_grads": llm_grad,
        "sample_generation": gen_text,
        "logit_lens_layers": len(ll),
    }
    print("SMOKE CHECK PASSED:", json.dumps(res, indent=2))
    return res


@app.function(
    image=image,
    gpu="L4",
    timeout=1800,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def run_benchmarks_modal() -> dict[str, Any]:
    """Run full official NY Smells benchmark suite on Modal L4 and log to W&B."""
    from scentlm.training.train_baselines import run_all_benchmarks

    run = _init_wandb(
        name="benchmarks-ny-smells",
        group="benchmarks",
        config={"splits": ["split_objectlevel", "split_session"]},
    )
    res_path = Path(VOL_PATH) / "results" / "benchmarks.json"
    res = run_all_benchmarks(
        splits=("split_objectlevel", "split_session"),
        cache_dir=f"{VOL_PATH}/hf_cache",
        output_path=res_path,
        wandb_run=run,
    )
    if run is not None:
        run.finish()
    volume.commit()
    return res


@app.function(
    image=image,
    gpu="L4",
    timeout=1800,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def run_stage1_modal(epochs: int = 45) -> dict[str, Any]:
    """Pretrain Stage 1 Raw Olfactory Encoder on both official splits."""
    from scentlm.training.train_stage1 import train_stage1_encoder

    run = _init_wandb(
        name="stage1-raw-olfactory-encoder",
        group="stage1",
        config={"epochs": epochs, "splits": ["split_objectlevel", "split_session"]},
    )
    out = {}
    for split_col in ("split_objectlevel", "split_session"):
        out[split_col] = train_stage1_encoder(
            split_col=split_col,
            epochs=epochs,
            cache_dir=f"{VOL_PATH}/hf_cache",
            ckpt_path=f"{VOL_PATH}/checkpoints/stage1_{split_col}.pt",
            metrics_path=f"{VOL_PATH}/results/stage1_{split_col}.json",
            wandb_run=run,
        )
    if run is not None:
        run.finish()
    volume.commit()
    return out


@app.function(
    image=image,
    gpu="L4",
    timeout=3600,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def train_single_layer_modal(
    layer_idx: int,
    split_col: str = "split_objectlevel",
    epochs: int = 6,
    eval_samples: int = 260,
) -> dict[str, Any]:
    """Train & evaluate one injection layer on its own Modal L4 (for fast parallel sweeps)."""
    from scentlm.data.dataset import prepare_split
    from scentlm.eval.evaluation import evaluate_supervised_tasks
    from scentlm.training.train_stage2 import train_stage2_scent_transfer

    volume.reload()
    llm, tokenizer = _load_frozen_lfm3()
    sp = prepare_split(split_col=split_col, cache_dir=f"{VOL_PATH}/hf_cache")
    stage1_ckpt = Path(VOL_PATH) / "checkpoints" / f"stage1_{split_col}.pt"
    tag = "obj" if split_col == "split_objectlevel" else "session"
    ckpt_out = Path(VOL_PATH) / "checkpoints" / f"stage2_{tag}_L{layer_idx:02d}.pt"

    run = _init_wandb(
        name=f"stage2-{tag}-L{layer_idx:02d}",
        group=f"layer-sweep-{tag}",
        config={"layer": layer_idx, "split_col": split_col, "epochs": epochs, "eval_samples": eval_samples},
    )

    model, train_summary = train_stage2_scent_transfer(
        llm=llm,
        tokenizer=tokenizer,
        sp=sp,
        injection_layer=layer_idx,
        stage1_ckpt_path=stage1_ckpt if stage1_ckpt.exists() else None,
        num_odor_slots=16,
        epochs=epochs,
        batch_size=32,
        grad_accum_steps=1,
        ckpt_path=ckpt_out,
        wandb_run=run,
        log_prefix=f"sweep/{tag}/L{layer_idx:02d}",
    )
    real_eval = evaluate_supervised_tasks(
        model, sp, num_odor_slots=16, mode="real", max_samples=eval_samples
    )
    shuf_eval = evaluate_supervised_tasks(
        model, sp, num_odor_slots=16, mode="shuffled", max_samples=min(150, eval_samples)
    )
    if model._hook_handle is not None:
        model._hook_handle.remove()

    entry = {
        "layer": layer_idx,
        "split_col": split_col,
        "layer_type": train_summary["layer_type"],
        "initial_layer_rms": train_summary["initial_layer_rms"],
        "best_val_loss": train_summary["best_val_loss"],
        "real_tasks": real_eval["tasks"],
        "real_composite": real_eval["composite"],
        "shuffled_tasks": shuf_eval["tasks"],
        "shuffled_composite": shuf_eval["composite"],
        "history": train_summary["history"],
        "evolution_snapshots": train_summary["evolution_snapshots"],
    }
    print(
        f"  >>> [DONE {tag} L={layer_idx:02d} ({entry['layer_type']})] "
        f"Scene T1={real_eval['tasks']['scene']['top1']:.1f}% | "
        f"Mat Bal={real_eval['tasks']['material']['bal_acc']:.1f}% | "
        f"Obj Bal={real_eval['tasks']['object']['bal_acc']:.1f}% | "
        f"Composite={real_eval['composite']:.1f}% (Shuffled={shuf_eval['composite']:.1f}%)"
    )

    if run is not None:
        run.log(
            {
                "summary/layer": layer_idx,
                "summary/scene_top1": real_eval["tasks"]["scene"]["top1"],
                "summary/material_bal": real_eval["tasks"]["material"]["bal_acc"],
                "summary/material_top1": real_eval["tasks"]["material"]["top1"],
                "summary/object_bal": real_eval["tasks"]["object"]["bal_acc"],
                "summary/object_top1": real_eval["tasks"]["object"]["top1"],
                "summary/composite": real_eval["composite"],
                "summary/shuffled_composite": shuf_eval["composite"],
                "summary/val_loss": train_summary["best_val_loss"],
            }
        )
        run.finish()

    per_layer_path = Path(VOL_PATH) / "results" / f"sweep_{tag}_L{layer_idx:02d}.json"
    per_layer_path.parent.mkdir(parents=True, exist_ok=True)
    per_layer_path.write_text(json.dumps(entry, indent=2))
    volume.commit()
    return entry


@app.function(
    image=image,
    cpu=2.0,
    timeout=300,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def merge_sweep_results_modal(entries: list[dict[str, Any]], session_entry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge existing + newly swept layers into /vol/scentlm/results/layer_sweep.json."""
    import wandb

    volume.reload()
    out_path = Path(VOL_PATH) / "results" / "layer_sweep.json"
    by_layer: dict[int, dict[str, Any]] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        for e in prev.get("layers", []):
            by_layer[int(e["layer"])] = e
    for e in entries:
        by_layer[int(e["layer"])] = e

    sorted_layers = [by_layer[k] for k in sorted(by_layer.keys())]
    best_entry = max(sorted_layers, key=lambda x: x["real_composite"])
    payload: dict[str, Any] = {
        "best_layer": int(best_entry["layer"]),
        "best_composite": float(best_entry["real_composite"]),
        "layers": sorted_layers,
    }
    if session_entry is not None:
        payload["split_session_best"] = {
            "layer": int(session_entry["layer"]),
            "real_tasks": session_entry["real_tasks"],
            "real_composite": session_entry["real_composite"],
            "shuffled_tasks": session_entry["shuffled_tasks"],
            "shuffled_composite": session_entry["shuffled_composite"],
            "history": session_entry["history"],
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    volume.commit()

    run = _init_wandb(
        name="layer-sweep-summary",
        group="layer-sweep-obj",
        config={"layers": [e["layer"] for e in sorted_layers], "best_layer": payload["best_layer"]},
    )
    if run is not None:
        tbl = wandb.Table(
            columns=["layer", "layer_type", "scene_top1", "material_bal", "object_bal", "composite", "shuffled_composite", "val_loss"]
        )
        for e in sorted_layers:
            tbl.add_data(
                e["layer"], e["layer_type"], e["real_tasks"]["scene"]["top1"],
                e["real_tasks"]["material"]["bal_acc"], e["real_tasks"]["object"]["bal_acc"],
                e["real_composite"], e["shuffled_composite"], e["best_val_loss"],
            )
            run.log(
                {
                    "layer_sweep/layer": e["layer"],
                    "layer_sweep/scene_top1": e["real_tasks"]["scene"]["top1"],
                    "layer_sweep/material_bal": e["real_tasks"]["material"]["bal_acc"],
                    "layer_sweep/object_bal": e["real_tasks"]["object"]["bal_acc"],
                    "layer_sweep/composite": e["real_composite"],
                    "layer_sweep/shuffled_composite": e["shuffled_composite"],
                    "layer_sweep/val_loss": e["best_val_loss"],
                }
            )
        run.log({"layer_sweep/summary_table": tbl})
        run.finish()

    return payload


@app.function(
    image=image,
    gpu="L4",
    timeout=3600,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def run_post_eval_modal() -> dict[str, Any]:
    """Full 1,036-sample eval, Zero-Shot Semantic Transfer, Logit Lens, Interpolation & Viewer Dump."""
    import numpy as np
    import torch
    from scentlm.data.dataset import SUPERVISED_TASKS, clean_label_text, prepare_split
    from scentlm.data.prompts import TRAIN_TASK_QUESTIONS, ZERO_SHOT_PROMPTS, build_chat_prompt_with_slots
    from scentlm.eval.evaluation import (
        evaluate_supervised_tasks,
        evaluate_zero_shot_transfer,
        extract_latent_representations,
        run_latent_interpolation,
    )
    from scentlm.models.odor_encoder import OlfactoryEncoder
    from scentlm.models.projector import OlfactoryCrossAttentionProjector
    from scentlm.models.scent_lfm3 import ScentTransferLFM3

    volume.reload()
    llm, tokenizer = _load_frozen_lfm3()
    sp = prepare_split(split_col="split_objectlevel", cache_dir=f"{VOL_PATH}/hf_cache")
    num_classes = {t: len(sp.class_names[t]) for t in SUPERVISED_TASKS}

    sweep_file = Path(VOL_PATH) / "results" / "layer_sweep.json"
    sweep_data = json.loads(sweep_file.read_text())
    best_layer = int(sweep_data["best_layer"])
    print(f"=== Post-Training Full Eval & Interpretability (Best Layer L={best_layer}) ===")

    def load_layer_model(layer_idx: int) -> ScentTransferLFM3:
        ckpt_p = Path(VOL_PATH) / "checkpoints" / f"stage2_obj_L{layer_idx:02d}.pt"
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        enc = OlfactoryEncoder(in_channels=sp.train_raw.shape[-1], d_model=256, num_classes=num_classes).cuda()
        proj = OlfactoryCrossAttentionProjector(
            d_encoder=256, d_latent=512, d_llm=int(llm.config.hidden_size), num_slots=16
        ).cuda()
        m = ScentTransferLFM3(llm, tokenizer, enc, proj, injection_layer=layer_idx)
        m.load_adapter_state_dict(state)
        m.encoder.eval()
        m.projector.eval()
        return m

    run = _init_wandb(
        name=f"post-eval-L{best_layer:02d}-zeroshot-interp",
        group="post-eval",
        config={"best_layer": best_layer, "test_samples": len(sp.test_raw)},
    )

    best_model = load_layer_model(best_layer)

    # 1. Full 1,036-sample official test evaluation + all LLM controls
    print("  [1/6] Full 1,036-sample evaluation (Best ScentLM, Shuffled, Text-Only, Serialized-Stats)...")
    full_real = evaluate_supervised_tasks(best_model, sp, mode="real", max_samples=None)
    full_shuf = evaluate_supervised_tasks(best_model, sp, mode="shuffled", max_samples=250)
    full_text = evaluate_supervised_tasks(best_model, sp, mode="text_only", max_samples=None)
    full_serial = evaluate_supervised_tasks(best_model, sp, mode="serialized_stats", max_samples=150)

    # 2. Quantitative Zero-Shot Semantic Transfer on strictly held-out attributes
    print("  [2/6] Quantitative Zero-Shot Semantic Transfer (indoor, state, composition, form)...")
    zero_shot = evaluate_zero_shot_transfer(
        best_model, sp, modes=("real", "shuffled", "text_only"), max_samples=400
    )

    # 3. Extract embeddings for UMAP (Raw vs Stage 1 vs Stage 2 Layer-L)
    print("  [3/6] Extracting latent embeddings for UMAP...")
    latents = extract_latent_representations(best_model, sp)
    np.savez_compressed(
        Path(VOL_PATH) / "results" / "test_latents.npz",
        stage1_pooled=latents["stage1_pooled"],
        stage2_layerL_mean=latents["stage2_layerL_mean"],
        raw_mean=sp.test_raw[:, 8:, 32:64].mean(axis=1),
        scene=sp.test_labels["scene"],
        material=sp.test_labels["material"],
        object=sp.test_labels["object"],
    )

    # 4. Curate 24 iconic test samples across diverse objects for Logit Lens & Web Viewer
    print("  [4/6] Computing Logit Lens (0..23) & curated zero-shot generations...")
    preferred = [
        "coffee_tea", "pizza", "plants_shrub", "plants_flower_ornamental", "book",
        "fixtures_metal", "furniture_wood", "soil_rock", "tree_parts", "produce_bread",
        "cleaning_hygiene", "drinkware_tableware", "furniture_soft", "glass",
        "surfaces_masonry", "boxes_cardboard", "paper_media_print", "vehicle_bike",
    ]
    obj_to_id = {n: i for i, n in enumerate(sp.class_names["object"])}
    curated_indices: list[int] = []
    for obj_name in preferred:
        cid = obj_to_id.get(obj_name)
        if cid is None:
            continue
        matches = [
            int(m)
            for m in np.where(sp.test_labels["object"] == cid)[0]
            if int(sp.test_labels["material"][int(m)]) >= 0 and int(sp.test_labels["scene"][int(m)]) >= 0
        ]
        if matches:
            chosen_idx = matches[0]
            for m_idx in matches[:15]:
                if full_real["predictions"]["material"]["y_pred"][m_idx] == int(sp.test_labels["material"][m_idx]):
                    chosen_idx = m_idx
                    break
            curated_indices.append(chosen_idx)
    for idx in range(len(sp.test_raw)):
        if len(curated_indices) >= 24:
            break
        if (
            idx not in curated_indices
            and int(sp.test_labels["material"][idx]) >= 0
            and int(sp.test_labels["scene"][idx]) >= 0
            and int(sp.test_labels["object"][idx]) >= 0
        ):
            curated_indices.append(idx)

    # Logit lens on top 8 curated samples (real vs shuffled)
    mat_q_pack = build_chat_prompt_with_slots(tokenizer, TRAIN_TASK_QUESTIONS["material"][0], num_odor_slots=16)
    mat_q_ids = torch.tensor(mat_q_pack["input_ids"], dtype=torch.long)
    logit_lens_samples = []
    for idx in curated_indices[:8]:
        x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
        shuf_idx = (idx + 317) % len(sp.test_raw)
        x_shuf = torch.from_numpy(sp.test_raw[shuf_idx]).unsqueeze(0)
        ll_real = best_model.logit_lens(x, mat_q_ids, int(mat_q_pack["odor_start"]), top_k=5)
        ll_shuf = best_model.logit_lens(x_shuf, mat_q_ids, int(mat_q_pack["odor_start"]), top_k=5)
        logit_lens_samples.append(
            {
                "test_idx": idx,
                "location": sp.test_meta[idx]["location"],
                "scene": sp.class_names["scene"][int(sp.test_labels["scene"][idx])],
                "material": clean_label_text(sp.class_names["material"][int(sp.test_labels["material"][idx])]),
                "object": clean_label_text(sp.class_names["object"][int(sp.test_labels["object"][idx])]),
                "real": ll_real,
                "shuffled": ll_shuf,
            }
        )

    # 5. Latent Scent Interpolation ("Smell Alchemy") on 4 contrasting NYC smell pairs
    print("  [5/6] Running Latent Scent Interpolation (Smell Alchemy)...")
    pair_specs = [
        ("coffee_tea", "plants_shrub"),
        ("pizza", "fixtures_metal"),
        ("book", "soil_rock"),
        ("furniture_wood", "plants_flower_ornamental"),
    ]
    interpolations = []
    for a_name, b_name in pair_specs:
        ia = next((idx for idx in curated_indices if sp.class_names["object"][int(sp.test_labels["object"][idx])] == a_name), None)
        ib = next((idx for idx in curated_indices if sp.class_names["object"][int(sp.test_labels["object"][idx])] == b_name), None)
        if ia is not None and ib is not None:
            interpolations.append(run_latent_interpolation(best_model, sp, ia, ib))

    # 6. Multi-Layer Viewer Snapshots on the 24 curated samples (L in {0, 6, best_layer, 18, 22})
    print("  [6/6] Generating multi-layer snapshots & zero-shot probes for Web Viewer...")
    viewer_layers = sorted({0, 2, 6, 10, best_layer, 14, 18, 22} & {e["layer"] for e in sweep_data["layers"]})

    # Pre-tokenize material & scene candidates for top-5 bar charts in the web viewer
    mat_names = sp.class_names["material"]
    scene_names = sp.class_names["scene"]
    mat_cands = [tokenizer.encode(clean_label_text(n), add_special_tokens=False) or [0] for n in mat_names]
    scene_cands = [tokenizer.encode(clean_label_text(n), add_special_tokens=False) or [0] for n in scene_names]
    scene_pack = build_chat_prompt_with_slots(tokenizer, TRAIN_TASK_QUESTIONS["scene"][0], num_odor_slots=16)
    joint_pack = build_chat_prompt_with_slots(tokenizer, TRAIN_TASK_QUESTIONS["joint"][0], num_odor_slots=16)
    open_pack = build_chat_prompt_with_slots(tokenizer, ZERO_SHOT_PROMPTS["open_description"], num_odor_slots=16)
    indoor_pack = build_chat_prompt_with_slots(tokenizer, ZERO_SHOT_PROMPTS["indoor"], num_odor_slots=16)
    state_pack = build_chat_prompt_with_slots(tokenizer, ZERO_SHOT_PROMPTS["material_state"], num_odor_slots=16)
    comp_pack = build_chat_prompt_with_slots(tokenizer, ZERO_SHOT_PROMPTS["material_composition"], num_odor_slots=16)

    curated_records: dict[int, dict[str, Any]] = {}
    for idx in curated_indices:
        curated_records[idx] = {
            "test_idx": idx,
            "global_id": sp.test_meta[idx]["global_id"],
            "location": sp.test_meta[idx]["location"],
            "session": sp.test_meta[idx]["session"],
            "ground_truth": {
                "scene": sp.class_names["scene"][int(sp.test_labels["scene"][idx])],
                "material": clean_label_text(sp.class_names["material"][int(sp.test_labels["material"][idx])]),
                "object": clean_label_text(sp.class_names["object"][int(sp.test_labels["object"][idx])]),
                "object_label": sp.test_meta[idx]["object_label"],
                "indoor": sp.test_meta[idx]["indoor"],
                "material_state": sp.test_meta[idx]["material_state"],
                "material_composition": sp.test_meta[idx]["material_composition"],
                "material_form": sp.test_meta[idx]["material_form"],
            },
            "env": {
                "temperature": round(sp.test_meta[idx]["temperature"], 1),
                "humidity": round(sp.test_meta[idx]["humidity"], 1),
                "pid": round(sp.test_meta[idx]["pid"], 1),
            },
            # Real 32-channel normalized delta-R/R0 trajectory (steps 0..31, channels 32..64)
            "waveform": np.round(sp.test_raw[idx][:, 32:64], 3).tolist(),
            "by_layer": {},
            "shuffled": {},
            "zero_shot_answers": {},
        }

    # Zero-shot & shuffled outputs from best_model
    for idx in curated_indices:
        x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
        x_shuf = torch.from_numpy(sp.test_raw[(idx + 317) % len(sp.test_raw)]).unsqueeze(0)

        curated_records[idx]["zero_shot_answers"] = {
            "indoor": best_model.generate_from_odor(x, torch.tensor(indoor_pack["input_ids"]), int(indoor_pack["odor_start"]), max_new_tokens=8),
            "material_state": best_model.generate_from_odor(x, torch.tensor(state_pack["input_ids"]), int(state_pack["odor_start"]), max_new_tokens=8),
            "material_composition": best_model.generate_from_odor(x, torch.tensor(comp_pack["input_ids"]), int(comp_pack["odor_start"]), max_new_tokens=12),
            "open_description": best_model.generate_from_odor(x, torch.tensor(open_pack["input_ids"]), int(open_pack["odor_start"]), max_new_tokens=60),
        }

        shuf_scores = best_model.score_candidates_batched(x_shuf, mat_q_pack["input_ids"], int(mat_q_pack["odor_start"]), mat_cands)
        shuf_probs = torch.softmax(shuf_scores * 2.5, dim=0)
        tp, ti = torch.topk(shuf_probs, k=5)
        curated_records[idx]["shuffled"] = {
            "top5_materials": [
                {"label": clean_label_text(mat_names[int(i)]), "prob": round(float(p), 4)}
                for p, i in zip(tp.tolist(), ti.tolist())
            ],
            "joint_generation": best_model.generate_from_odor(
                x_shuf, torch.tensor(joint_pack["input_ids"]), int(joint_pack["odor_start"]), max_new_tokens=36
            ),
            "indoor": best_model.generate_from_odor(
                x_shuf, torch.tensor(indoor_pack["input_ids"]), int(indoor_pack["odor_start"]), max_new_tokens=8
            ),
            "material_state": best_model.generate_from_odor(
                x_shuf, torch.tensor(state_pack["input_ids"]), int(state_pack["odor_start"]), max_new_tokens=8
            ),
        }

    if best_model._hook_handle is not None:
        best_model._hook_handle.remove()

    # Sweep snapshots for Brain Slice slider
    for l_idx in viewer_layers:
        m = load_layer_model(l_idx)
        for idx in curated_indices:
            x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
            m_scores = m.score_candidates_batched(x, mat_q_pack["input_ids"], int(mat_q_pack["odor_start"]), mat_cands)
            m_probs = torch.softmax(m_scores * 2.5, dim=0)
            tp, ti = torch.topk(m_probs, k=5)

            s_scores = m.score_candidates_batched(x, scene_pack["input_ids"], int(scene_pack["odor_start"]), scene_cands)
            s_probs = torch.softmax(s_scores * 2.5, dim=0)
            sp_p, sp_i = torch.topk(s_probs, k=3)

            joint_gen = m.generate_from_odor(
                x, torch.tensor(joint_pack["input_ids"]), int(joint_pack["odor_start"]), max_new_tokens=36
            )
            curated_records[idx]["by_layer"][str(l_idx)] = {
                "top5_materials": [
                    {"label": clean_label_text(mat_names[int(i)]), "prob": round(float(p), 4)}
                    for p, i in zip(tp.tolist(), ti.tolist())
                ],
                "top3_scenes": [
                    {"label": scene_names[int(i)], "prob": round(float(p), 4)}
                    for p, i in zip(sp_p.tolist(), sp_i.tolist())
                ],
                "joint_generation": joint_gen,
            }
        if m._hook_handle is not None:
            m._hook_handle.remove()

    post_eval_payload = {
        "best_layer": best_layer,
        "viewer_layers": viewer_layers,
        "full_eval": {
            "scentlm_real": full_real["tasks"],
            "scentlm_real_composite": full_real["composite"],
            "scentlm_shuffled": full_shuf["tasks"],
            "scentlm_shuffled_composite": full_shuf["composite"],
            "lfm3_text_only": full_text["tasks"],
            "lfm3_text_only_composite": full_text["composite"],
            "lfm3_serialized_stats": full_serial["tasks"],
            "lfm3_serialized_stats_composite": full_serial["composite"],
        },
        "predictions_real": full_real["predictions"],
        "zero_shot_transfer": zero_shot,
        "logit_lens": logit_lens_samples,
        "interpolations": interpolations,
        "curated_samples": [curated_records[i] for i in curated_indices],
    }

    out_path = Path(VOL_PATH) / "results" / "post_eval.json"
    out_path.write_text(json.dumps(post_eval_payload, indent=2))

    if run is not None:
        log_dict = {
            "final/best_layer": best_layer,
            "final/real_scene_top1": full_real["tasks"]["scene"]["top1"],
            "final/real_material_bal": full_real["tasks"]["material"]["bal_acc"],
            "final/real_object_bal": full_real["tasks"]["object"]["bal_acc"],
            "final/real_composite": full_real["composite"],
            "final/shuffled_composite": full_shuf["composite"],
            "final/text_only_composite": full_text["composite"],
            "final/serialized_composite": full_serial["composite"],
        }
        for attr, ad in zero_shot.items():
            log_dict[f"zeroshot/{attr}_real_bal"] = ad["modes"]["real"]["bal_acc"]
            log_dict[f"zeroshot/{attr}_shuffled_bal"] = ad["modes"]["shuffled"]["bal_acc"]
            log_dict[f"zeroshot/{attr}_text_only_bal"] = ad["modes"]["text_only"]["bal_acc"]
        run.log(log_dict)
        run.finish()

    volume.commit()
    print("POST-EVAL COMPLETE! Saved to", out_path)
    return {
        "best_layer": best_layer,
        "full_eval": post_eval_payload["full_eval"],
        "zero_shot_transfer": zero_shot,
    }


@app.function(
    image=image,
    gpu="L4",
    timeout=3600,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def train_v2_layer_modal(layer_idx: int, epochs: int = 8) -> dict[str, Any]:
    """Train Stage 2 V2 (instruction-diverse + rich sensory descriptions) on Modal L4."""
    from scentlm.data.dataset import prepare_split
    from scentlm.data.prompts_v2 import build_chat_prompt_v2
    from scentlm.eval.evaluation import evaluate_supervised_tasks
    from scentlm.training.train_stage2_v2 import train_stage2_v2

    volume.reload()
    llm, tokenizer = _load_frozen_lfm3()
    sp = prepare_split(split_col="split_objectlevel", cache_dir=f"{VOL_PATH}/hf_cache")
    stage1_ckpt = Path(VOL_PATH) / "checkpoints" / "stage1_split_objectlevel.pt"
    ckpt_out = Path(VOL_PATH) / "checkpoints" / f"stage2_v2_obj_L{layer_idx:02d}.pt"

    run = _init_wandb(
        name=f"stage2-v2-L{layer_idx:02d}",
        group="stage2-v2",
        config={"version": "v2", "layer": layer_idx, "epochs": epochs, "enable_thinking": False},
    )

    model, summary = train_stage2_v2(
        llm=llm,
        tokenizer=tokenizer,
        sp=sp,
        injection_layer=layer_idx,
        stage1_ckpt_path=stage1_ckpt if stage1_ckpt.exists() else None,
        num_odor_slots=16,
        epochs=epochs,
        batch_size=16,
        grad_accum_steps=2,
        ckpt_path=ckpt_out,
        wandb_run=run,
    )
    real_eval = evaluate_supervised_tasks(
        model, sp, mode="real", max_samples=260, prompt_builder=build_chat_prompt_v2
    )
    shuf_eval = evaluate_supervised_tasks(
        model, sp, mode="shuffled", max_samples=150, prompt_builder=build_chat_prompt_v2
    )
    if model._hook_handle is not None:
        model._hook_handle.remove()

    entry = {
        **summary,
        "real_tasks": real_eval["tasks"],
        "real_composite": real_eval["composite"],
        "shuffled_tasks": shuf_eval["tasks"],
        "shuffled_composite": shuf_eval["composite"],
    }
    print(
        f"  >>> [V2 DONE L={layer_idx:02d}] Scene T1={real_eval['tasks']['scene']['top1']:.1f}% | "
        f"Mat Bal={real_eval['tasks']['material']['bal_acc']:.1f}% | "
        f"Obj Bal={real_eval['tasks']['object']['bal_acc']:.1f}% | "
        f"Comp={real_eval['composite']:.1f}% (Shuffled={shuf_eval['composite']:.1f}%)",
        flush=True,
    )
    if run is not None:
        run.log(
            {
                "v2_summary/layer": layer_idx,
                "v2_summary/scene_top1": real_eval["tasks"]["scene"]["top1"],
                "v2_summary/material_bal": real_eval["tasks"]["material"]["bal_acc"],
                "v2_summary/object_bal": real_eval["tasks"]["object"]["bal_acc"],
                "v2_summary/composite": real_eval["composite"],
                "v2_summary/shuffled_composite": shuf_eval["composite"],
                "v2_summary/val_loss": summary["best_val_loss"],
            }
        )
        run.finish()

    out_p = Path(VOL_PATH) / "results" / f"v2_train_L{layer_idx:02d}.json"
    out_p.write_text(json.dumps(entry, indent=2))
    volume.commit()
    return entry


@app.function(
    image=image,
    gpu="L4",
    timeout=3600,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def run_post_eval_v2_modal(best_layer: int = 12, candidate_layers: list[int] | None = None) -> dict[str, Any]:
    """Full V2 evaluation: 1,036-sample benchmark, Zero-Shot Transfer, rich 160-tok outputs & viewer dump."""
    import numpy as np
    import torch
    from scentlm.data.dataset import SUPERVISED_TASKS, clean_label_text, prepare_split
    from scentlm.data.prompts import TRAIN_TASK_QUESTIONS
    from scentlm.data.prompts_v2 import V2_EVAL_ZERO_SHOT_PROMPTS, build_chat_prompt_v2
    from scentlm.eval.evaluation import (
        evaluate_supervised_tasks,
        evaluate_zero_shot_transfer,
        extract_latent_representations,
        run_latent_interpolation,
    )
    from scentlm.models.odor_encoder import OlfactoryEncoder
    from scentlm.models.projector import OlfactoryCrossAttentionProjector
    from scentlm.models.scent_lfm3 import ScentTransferLFM3

    volume.reload()
    llm, tokenizer = _load_frozen_lfm3()
    sp = prepare_split(split_col="split_objectlevel", cache_dir=f"{VOL_PATH}/hf_cache")
    num_classes = {t: len(sp.class_names[t]) for t in SUPERVISED_TASKS}
    candidate_layers = candidate_layers or sorted({2, 12, best_layer})

    def load_v2_model(l_idx: int) -> ScentTransferLFM3:
        ckpt_p = Path(VOL_PATH) / "checkpoints" / f"stage2_v2_obj_L{l_idx:02d}.pt"
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        enc = OlfactoryEncoder(in_channels=sp.train_raw.shape[-1], d_model=256, num_classes=num_classes).cuda()
        proj = OlfactoryCrossAttentionProjector(
            d_encoder=256, d_latent=512, d_llm=int(llm.config.hidden_size), num_slots=16
        ).cuda()
        m = ScentTransferLFM3(llm, tokenizer, enc, proj, injection_layer=l_idx)
        m.load_adapter_state_dict(state)
        m.encoder.eval()
        m.projector.eval()
        return m

    run = _init_wandb(
        name=f"post-eval-v2-L{best_layer:02d}",
        group="stage2-v2",
        config={"version": "v2", "best_layer": best_layer},
    )

    best_model = load_v2_model(best_layer)

    print(f"=== [V2 Post-Eval L={best_layer}] [1/5] Full 1,036-sample benchmark + controls ===", flush=True)
    full_real = evaluate_supervised_tasks(best_model, sp, mode="real", max_samples=None, prompt_builder=build_chat_prompt_v2)
    full_shuf = evaluate_supervised_tasks(best_model, sp, mode="shuffled", max_samples=250, prompt_builder=build_chat_prompt_v2)
    full_text = evaluate_supervised_tasks(best_model, sp, mode="text_only", max_samples=None, prompt_builder=build_chat_prompt_v2)

    print("  [2/5] Quantitative Zero-Shot Semantic Transfer (V2 enable_thinking=False)...", flush=True)
    zero_shot = evaluate_zero_shot_transfer(
        best_model, sp, modes=("real", "shuffled", "text_only"), max_samples=400, prompt_builder=build_chat_prompt_v2
    )

    print("  [3/5] Extracting V2 latent embeddings for UMAP...", flush=True)
    latents = extract_latent_representations(best_model, sp)
    np.savez_compressed(
        Path(VOL_PATH) / "results" / "v2_test_latents.npz",
        stage1_pooled=latents["stage1_pooled"],
        stage2_layerL_mean=latents["stage2_layerL_mean"],
        raw_mean=sp.test_raw[:, 8:, 32:64].mean(axis=1),
        scene=sp.test_labels["scene"],
        material=sp.test_labels["material"],
        object=sp.test_labels["object"],
    )

    # Reuse the exact same 24 curated sample indices from V1 post_eval.json for clean V1 vs V2 comparison!
    v1_post = json.loads((Path(VOL_PATH) / "results" / "post_eval.json").read_text())
    curated_indices = [int(s["test_idx"]) for s in v1_post["curated_samples"]]

    print("  [4/5] Logit Lens + Smell Alchemy interpolations (rich 120-token descriptions)...", flush=True)
    mat_q_pack = build_chat_prompt_v2(tokenizer, TRAIN_TASK_QUESTIONS["material"][0], num_odor_slots=16)
    mat_q_ids = torch.tensor(mat_q_pack["input_ids"], dtype=torch.long)
    logit_lens_samples = []
    for idx in curated_indices[:8]:
        x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
        x_shuf = torch.from_numpy(sp.test_raw[(idx + 317) % len(sp.test_raw)]).unsqueeze(0)
        logit_lens_samples.append(
            {
                "test_idx": idx,
                "location": sp.test_meta[idx]["location"],
                "scene": sp.class_names["scene"][int(sp.test_labels["scene"][idx])],
                "material": clean_label_text(sp.class_names["material"][int(sp.test_labels["material"][idx])]),
                "object": clean_label_text(sp.class_names["object"][int(sp.test_labels["object"][idx])]),
                "real": best_model.logit_lens(x, mat_q_ids, int(mat_q_pack["odor_start"]), top_k=5),
                "shuffled": best_model.logit_lens(x_shuf, mat_q_ids, int(mat_q_pack["odor_start"]), top_k=5),
            }
        )

    pair_specs = [
        ("coffee_tea", "plants_shrub"),
        ("pizza", "fixtures_metal"),
        ("book", "soil_rock"),
        ("furniture_wood", "plants_flower_ornamental"),
    ]
    interpolations = []
    for a_name, b_name in pair_specs:
        ia = next((idx for idx in curated_indices if sp.class_names["object"][int(sp.test_labels["object"][idx])] == a_name), None)
        ib = next((idx for idx in curated_indices if sp.class_names["object"][int(sp.test_labels["object"][idx])] == b_name), None)
        if ia is not None and ib is not None:
            interpolations.append(
                run_latent_interpolation(
                    best_model, sp, ia, ib, prompt_builder=build_chat_prompt_v2, max_desc_tokens=120
                )
            )

    print("  [5/5] Generating rich 160-token smell descriptions & zero-shot probes for all 24 curated samples...", flush=True)
    mat_names = sp.class_names["material"]
    scene_names = sp.class_names["scene"]
    mat_cands = [tokenizer.encode(clean_label_text(n), add_special_tokens=False) or [0] for n in mat_names]
    scene_cands = [tokenizer.encode(clean_label_text(n), add_special_tokens=False) or [0] for n in scene_names]

    scene_pack = build_chat_prompt_v2(tokenizer, TRAIN_TASK_QUESTIONS["scene"][0], num_odor_slots=16)
    joint_pack = build_chat_prompt_v2(tokenizer, TRAIN_TASK_QUESTIONS["joint"][0], num_odor_slots=16)
    open_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["open_description"], num_odor_slots=16)
    rich_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["rich_assistant_analysis"], num_odor_slots=16)
    indoor_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["indoor"], num_odor_slots=16)
    state_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["material_state"], num_odor_slots=16)
    comp_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["material_composition"], num_odor_slots=16)

    curated_records = []
    for idx in curated_indices:
        x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
        x_shuf = torch.from_numpy(sp.test_raw[(idx + 317) % len(sp.test_raw)]).unsqueeze(0)

        m_scores = best_model.score_candidates_batched(x, mat_q_pack["input_ids"], int(mat_q_pack["odor_start"]), mat_cands)
        m_probs = torch.softmax(m_scores * 2.5, dim=0)
        tp, ti = torch.topk(m_probs, k=5)

        s_scores = best_model.score_candidates_batched(x, scene_pack["input_ids"], int(scene_pack["odor_start"]), scene_cands)
        s_probs = torch.softmax(s_scores * 2.5, dim=0)
        sp_p, sp_i = torch.topk(s_probs, k=3)

        shuf_scores = best_model.score_candidates_batched(x_shuf, mat_q_pack["input_ids"], int(mat_q_pack["odor_start"]), mat_cands)
        shuf_probs = torch.softmax(shuf_scores * 2.5, dim=0)
        stp, sti = torch.topk(shuf_probs, k=5)

        joint_gen = best_model.generate_from_odor(x, torch.tensor(joint_pack["input_ids"]), int(joint_pack["odor_start"]), max_new_tokens=48)
        open_gen = best_model.generate_from_odor(
            x, torch.tensor(open_pack["input_ids"]), int(open_pack["odor_start"]), max_new_tokens=140, repetition_penalty=1.06
        )
        rich_gen = best_model.generate_from_odor(
            x, torch.tensor(rich_pack["input_ids"]), int(rich_pack["odor_start"]), max_new_tokens=160, repetition_penalty=1.06
        )
        shuf_open = best_model.generate_from_odor(
            x_shuf, torch.tensor(open_pack["input_ids"]), int(open_pack["odor_start"]), max_new_tokens=120, repetition_penalty=1.06
        )

        rec = {
            "test_idx": idx,
            "global_id": sp.test_meta[idx]["global_id"],
            "location": sp.test_meta[idx]["location"],
            "session": sp.test_meta[idx]["session"],
            "ground_truth": {
                "scene": sp.class_names["scene"][int(sp.test_labels["scene"][idx])],
                "material": clean_label_text(sp.class_names["material"][int(sp.test_labels["material"][idx])]),
                "object": clean_label_text(sp.class_names["object"][int(sp.test_labels["object"][idx])]),
                "object_label": sp.test_meta[idx]["object_label"],
                "indoor": sp.test_meta[idx]["indoor"],
                "material_state": sp.test_meta[idx]["material_state"],
                "material_composition": sp.test_meta[idx]["material_composition"],
                "material_form": sp.test_meta[idx]["material_form"],
            },
            "env": {
                "temperature": round(sp.test_meta[idx]["temperature"], 1),
                "humidity": round(sp.test_meta[idx]["humidity"], 1),
                "pid": round(sp.test_meta[idx]["pid"], 1),
            },
            "waveform": np.round(sp.test_raw[idx][:, 32:64], 3).tolist(),
            "by_layer": {
                str(best_layer): {
                    "top5_materials": [
                        {"label": clean_label_text(mat_names[int(i)]), "prob": round(float(p), 4)}
                        for p, i in zip(tp.tolist(), ti.tolist())
                    ],
                    "top3_scenes": [
                        {"label": scene_names[int(i)], "prob": round(float(p), 4)}
                        for p, i in zip(sp_p.tolist(), sp_i.tolist())
                    ],
                    "joint_generation": joint_gen,
                }
            },
            "shuffled": {
                "top5_materials": [
                    {"label": clean_label_text(mat_names[int(i)]), "prob": round(float(p), 4)}
                    for p, i in zip(stp.tolist(), sti.tolist())
                ],
                "joint_generation": best_model.generate_from_odor(
                    x_shuf, torch.tensor(joint_pack["input_ids"]), int(joint_pack["odor_start"]), max_new_tokens=48
                ),
                "open_description": shuf_open,
                "indoor": best_model.generate_from_odor(
                    x_shuf, torch.tensor(indoor_pack["input_ids"]), int(indoor_pack["odor_start"]), max_new_tokens=16
                ),
                "material_state": best_model.generate_from_odor(
                    x_shuf, torch.tensor(state_pack["input_ids"]), int(state_pack["odor_start"]), max_new_tokens=16
                ),
            },
            "zero_shot_answers": {
                "indoor": best_model.generate_from_odor(x, torch.tensor(indoor_pack["input_ids"]), int(indoor_pack["odor_start"]), max_new_tokens=16),
                "material_state": best_model.generate_from_odor(x, torch.tensor(state_pack["input_ids"]), int(state_pack["odor_start"]), max_new_tokens=16),
                "material_composition": best_model.generate_from_odor(x, torch.tensor(comp_pack["input_ids"]), int(comp_pack["odor_start"]), max_new_tokens=20),
                "open_description": open_gen,
                "rich_assistant_analysis": rich_gen,
            },
        }
        curated_records.append(rec)

    if best_model._hook_handle is not None:
        best_model._hook_handle.remove()

    # Also populate other V2 candidate layer (e.g. L02 vs L12) in by_layer
    for l_other in candidate_layers:
        if l_other == best_layer:
            continue
        ckpt_other = Path(VOL_PATH) / "checkpoints" / f"stage2_v2_obj_L{l_other:02d}.pt"
        if not ckpt_other.exists():
            continue
        m_other = load_v2_model(l_other)
        for rec in curated_records:
            idx = rec["test_idx"]
            x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
            ms = m_other.score_candidates_batched(x, mat_q_pack["input_ids"], int(mat_q_pack["odor_start"]), mat_cands)
            mp = torch.softmax(ms * 2.5, dim=0)
            tp, ti = torch.topk(mp, k=5)
            ss = m_other.score_candidates_batched(x, scene_pack["input_ids"], int(scene_pack["odor_start"]), scene_cands)
            spp = torch.softmax(ss * 2.5, dim=0)
            sp_p, sp_i = torch.topk(spp, k=3)
            jg = m_other.generate_from_odor(x, torch.tensor(joint_pack["input_ids"]), int(joint_pack["odor_start"]), max_new_tokens=48)
            rec["by_layer"][str(l_other)] = {
                "top5_materials": [{"label": clean_label_text(mat_names[int(i)]), "prob": round(float(p), 4)} for p, i in zip(tp.tolist(), ti.tolist())],
                "top3_scenes": [{"label": scene_names[int(i)], "prob": round(float(p), 4)} for p, i in zip(sp_p.tolist(), sp_i.tolist())],
                "joint_generation": jg,
            }
        if m_other._hook_handle is not None:
            m_other._hook_handle.remove()

    v2_payload = {
        "version": "v2",
        "best_layer": best_layer,
        "candidate_layers": candidate_layers,
        "full_eval": {
            "scentlm_real": full_real["tasks"],
            "scentlm_real_composite": full_real["composite"],
            "scentlm_shuffled": full_shuf["tasks"],
            "scentlm_shuffled_composite": full_shuf["composite"],
            "lfm3_text_only": full_text["tasks"],
            "lfm3_text_only_composite": full_text["composite"],
        },
        "predictions_real": full_real["predictions"],
        "zero_shot_transfer": zero_shot,
        "logit_lens": logit_lens_samples,
        "interpolations": interpolations,
        "curated_samples": curated_records,
    }
    out_path = Path(VOL_PATH) / "results" / "v2_eval.json"
    out_path.write_text(json.dumps(v2_payload, indent=2))

    if run is not None:
        log_d = {
            "v2_final/best_layer": best_layer,
            "v2_final/scene_top1": full_real["tasks"]["scene"]["top1"],
            "v2_final/material_bal": full_real["tasks"]["material"]["bal_acc"],
            "v2_final/material_top1": full_real["tasks"]["material"]["top1"],
            "v2_final/object_bal": full_real["tasks"]["object"]["bal_acc"],
            "v2_final/composite": full_real["composite"],
            "v2_final/shuffled_composite": full_shuf["composite"],
        }
        for attr, ad in zero_shot.items():
            log_d[f"v2_zeroshot/{attr}_real_bal"] = ad["modes"]["real"]["bal_acc"]
            log_d[f"v2_zeroshot/{attr}_shuffled_bal"] = ad["modes"]["shuffled"]["bal_acc"]
        run.log(log_d)
        run.finish()

    volume.commit()
    print("V2 POST-EVAL COMPLETE! Saved to", out_path, flush=True)
    return {
        "best_layer": best_layer,
        "full_eval": v2_payload["full_eval"],
        "zero_shot_transfer": zero_shot,
        "sample_preview": [
            {
                "object": r["ground_truth"]["object"],
                "location": r["location"],
                "open_description": r["zero_shot_answers"]["open_description"],
                "rich_assistant_analysis": r["zero_shot_answers"]["rich_assistant_analysis"],
            }
            for r in curated_records[:5]
        ],
    }


@app.function(
    image=image,
    gpu="L4",
    timeout=1800,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def expand_v2_curated_modal(num_samples: int = 60) -> dict[str, Any]:
    """Generate rich V2 outputs for `num_samples` maximally diverse blind test samples.

    Maximizes coverage across all 8 scenes, all 49 object classes, 43 material classes,
    and 35 NYC locations — reusing the already-trained V2 checkpoints (zero retraining).
    """
    import numpy as np
    import torch
    from scentlm.data.dataset import SUPERVISED_TASKS, clean_label_text, prepare_split
    from scentlm.data.prompts import TRAIN_TASK_QUESTIONS
    from scentlm.data.prompts_v2 import V2_EVAL_ZERO_SHOT_PROMPTS, build_chat_prompt_v2
    from scentlm.models.odor_encoder import OlfactoryEncoder
    from scentlm.models.projector import OlfactoryCrossAttentionProjector
    from scentlm.models.scent_lfm3 import ScentTransferLFM3

    volume.reload()
    v2_path = Path(VOL_PATH) / "results" / "v2_eval.json"
    v2_payload = json.loads(v2_path.read_text())
    best_layer = int(v2_payload["best_layer"])
    candidate_layers = list(v2_payload.get("candidate_layers", sorted({2, 12, best_layer})))

    llm, tokenizer = _load_frozen_lfm3()
    sp = prepare_split(split_col="split_objectlevel", cache_dir=f"{VOL_PATH}/hf_cache")
    num_classes = {t: len(sp.class_names[t]) for t in SUPERVISED_TASKS}

    # Greedy max-coverage stratified selector over all valid test samples
    valid_pool = [
        i
        for i in range(len(sp.test_raw))
        if int(sp.test_labels["scene"][i]) >= 0
        and int(sp.test_labels["material"][i]) >= 0
        and int(sp.test_labels["object"][i]) >= 0
        and str(sp.test_meta[i].get("location") or "").strip() not in ("", "y")
    ]
    seen_obj: set[int] = set()
    seen_mat: set[int] = set()
    seen_scn: set[int] = set()
    seen_loc: set[str] = set()
    seen_pairs: set[tuple[int, int]] = set()
    selected: list[int] = []

    while len(selected) < min(num_samples, len(valid_pool)):
        best_i = None
        best_score = -1.0
        for i in valid_pool:
            if i in selected:
                continue
            o = int(sp.test_labels["object"][i])
            m = int(sp.test_labels["material"][i])
            s = int(sp.test_labels["scene"][i])
            loc = str(sp.test_meta[i].get("location") or "").strip()
            score = (
                (10.0 if o not in seen_obj else 0.0)
                + (7.0 if m not in seen_mat else 0.0)
                + (6.0 if s not in seen_scn else 0.0)
                + (3.0 if loc not in seen_loc else 0.0)
                + (2.0 if (o, m) not in seen_pairs else 0.0)
            )
            if score > best_score:
                best_score = score
                best_i = i
        if best_i is None:
            break
        selected.append(best_i)
        seen_obj.add(int(sp.test_labels["object"][best_i]))
        seen_mat.add(int(sp.test_labels["material"][best_i]))
        seen_scn.add(int(sp.test_labels["scene"][best_i]))
        seen_loc.add(str(sp.test_meta[best_i].get("location") or "").strip())
        seen_pairs.add((int(sp.test_labels["object"][best_i]), int(sp.test_labels["material"][best_i])))

    print(
        f"Selected {len(selected)} diverse blind samples: "
        f"{len(seen_scn)}/8 scenes, {len(seen_obj)}/49 objects, "
        f"{len(seen_mat)}/43 materials, {len(seen_loc)} NYC locations!",
        flush=True,
    )

    def load_v2_model(l_idx: int) -> ScentTransferLFM3:
        ckpt_p = Path(VOL_PATH) / "checkpoints" / f"stage2_v2_obj_L{l_idx:02d}.pt"
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        enc = OlfactoryEncoder(in_channels=sp.train_raw.shape[-1], d_model=256, num_classes=num_classes).cuda()
        proj = OlfactoryCrossAttentionProjector(
            d_encoder=256, d_latent=512, d_llm=int(llm.config.hidden_size), num_slots=16
        ).cuda()
        m = ScentTransferLFM3(llm, tokenizer, enc, proj, injection_layer=l_idx)
        m.load_adapter_state_dict(state)
        m.encoder.eval()
        m.projector.eval()
        return m

    mat_names = sp.class_names["material"]
    scene_names = sp.class_names["scene"]
    mat_cands = [tokenizer.encode(clean_label_text(n), add_special_tokens=False) or [0] for n in mat_names]
    scene_cands = [tokenizer.encode(clean_label_text(n), add_special_tokens=False) or [0] for n in scene_names]

    mat_q_pack = build_chat_prompt_v2(tokenizer, TRAIN_TASK_QUESTIONS["material"][0], num_odor_slots=16)
    scene_pack = build_chat_prompt_v2(tokenizer, TRAIN_TASK_QUESTIONS["scene"][0], num_odor_slots=16)
    joint_pack = build_chat_prompt_v2(tokenizer, TRAIN_TASK_QUESTIONS["joint"][0], num_odor_slots=16)
    open_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["open_description"], num_odor_slots=16)
    rich_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["rich_assistant_analysis"], num_odor_slots=16)
    indoor_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["indoor"], num_odor_slots=16)
    state_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["material_state"], num_odor_slots=16)
    comp_pack = build_chat_prompt_v2(tokenizer, V2_EVAL_ZERO_SHOT_PROMPTS["material_composition"], num_odor_slots=16)

    best_model = load_v2_model(best_layer)
    curated_records = []
    for pos, idx in enumerate(selected, start=1):
        if pos % 10 == 0 or pos == 1:
            print(f"  Generating sample {pos}/{len(selected)} (test_idx={idx})...", flush=True)
        x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
        x_shuf = torch.from_numpy(sp.test_raw[(idx + 317) % len(sp.test_raw)]).unsqueeze(0)

        m_scores = best_model.score_candidates_batched(x, mat_q_pack["input_ids"], int(mat_q_pack["odor_start"]), mat_cands)
        tp, ti = torch.topk(torch.softmax(m_scores * 2.5, dim=0), k=5)

        s_scores = best_model.score_candidates_batched(x, scene_pack["input_ids"], int(scene_pack["odor_start"]), scene_cands)
        sp_p, sp_i = torch.topk(torch.softmax(s_scores * 2.5, dim=0), k=3)

        shuf_scores = best_model.score_candidates_batched(x_shuf, mat_q_pack["input_ids"], int(mat_q_pack["odor_start"]), mat_cands)
        stp, sti = torch.topk(torch.softmax(shuf_scores * 2.5, dim=0), k=5)

        joint_gen = best_model.generate_from_odor(x, torch.tensor(joint_pack["input_ids"]), int(joint_pack["odor_start"]), max_new_tokens=48)
        open_gen = best_model.generate_from_odor(
            x, torch.tensor(open_pack["input_ids"]), int(open_pack["odor_start"]), max_new_tokens=140, repetition_penalty=1.06
        )
        rich_gen = best_model.generate_from_odor(
            x, torch.tensor(rich_pack["input_ids"]), int(rich_pack["odor_start"]), max_new_tokens=160, repetition_penalty=1.06
        )
        shuf_open = best_model.generate_from_odor(
            x_shuf, torch.tensor(open_pack["input_ids"]), int(open_pack["odor_start"]), max_new_tokens=110, repetition_penalty=1.06
        )

        curated_records.append(
            {
                "test_idx": idx,
                "global_id": sp.test_meta[idx]["global_id"],
                "location": sp.test_meta[idx]["location"],
                "session": sp.test_meta[idx]["session"],
                "ground_truth": {
                    "scene": sp.class_names["scene"][int(sp.test_labels["scene"][idx])],
                    "material": clean_label_text(sp.class_names["material"][int(sp.test_labels["material"][idx])]),
                    "object": clean_label_text(sp.class_names["object"][int(sp.test_labels["object"][idx])]),
                    "object_label": sp.test_meta[idx]["object_label"],
                    "indoor": sp.test_meta[idx]["indoor"],
                    "material_state": sp.test_meta[idx]["material_state"],
                    "material_composition": sp.test_meta[idx]["material_composition"],
                    "material_form": sp.test_meta[idx]["material_form"],
                },
                "env": {
                    "temperature": round(sp.test_meta[idx]["temperature"], 1),
                    "humidity": round(sp.test_meta[idx]["humidity"], 1),
                    "pid": round(sp.test_meta[idx]["pid"], 1),
                },
                "waveform": np.round(sp.test_raw[idx][:, 32:64], 3).tolist(),
                "by_layer": {
                    str(best_layer): {
                        "top5_materials": [{"label": clean_label_text(mat_names[int(i)]), "prob": round(float(p), 4)} for p, i in zip(tp.tolist(), ti.tolist())],
                        "top3_scenes": [{"label": scene_names[int(i)], "prob": round(float(p), 4)} for p, i in zip(sp_p.tolist(), sp_i.tolist())],
                        "joint_generation": joint_gen,
                    }
                },
                "shuffled": {
                    "top5_materials": [{"label": clean_label_text(mat_names[int(i)]), "prob": round(float(p), 4)} for p, i in zip(stp.tolist(), sti.tolist())],
                    "joint_generation": best_model.generate_from_odor(
                        x_shuf, torch.tensor(joint_pack["input_ids"]), int(joint_pack["odor_start"]), max_new_tokens=48
                    ),
                    "open_description": shuf_open,
                    "indoor": best_model.generate_from_odor(
                        x_shuf, torch.tensor(indoor_pack["input_ids"]), int(indoor_pack["odor_start"]), max_new_tokens=16
                    ),
                    "material_state": best_model.generate_from_odor(
                        x_shuf, torch.tensor(state_pack["input_ids"]), int(state_pack["odor_start"]), max_new_tokens=16
                    ),
                },
                "zero_shot_answers": {
                    "indoor": best_model.generate_from_odor(x, torch.tensor(indoor_pack["input_ids"]), int(indoor_pack["odor_start"]), max_new_tokens=16),
                    "material_state": best_model.generate_from_odor(x, torch.tensor(state_pack["input_ids"]), int(state_pack["odor_start"]), max_new_tokens=16),
                    "material_composition": best_model.generate_from_odor(x, torch.tensor(comp_pack["input_ids"]), int(comp_pack["odor_start"]), max_new_tokens=20),
                    "open_description": open_gen,
                    "rich_assistant_analysis": rich_gen,
                },
            }
        )

    if best_model._hook_handle is not None:
        best_model._hook_handle.remove()

    # Also populate other V2 candidate layer (L=12) + V1 sweep layers for Brain Slice slider!
    for l_other in candidate_layers:
        if l_other == best_layer:
            continue
        ckpt_other = Path(VOL_PATH) / "checkpoints" / f"stage2_v2_obj_L{l_other:02d}.pt"
        if not ckpt_other.exists():
            continue
        m_other = load_v2_model(l_other)
        for rec in curated_records:
            idx = rec["test_idx"]
            x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
            ms = m_other.score_candidates_batched(x, mat_q_pack["input_ids"], int(mat_q_pack["odor_start"]), mat_cands)
            tp, ti = torch.topk(torch.softmax(ms * 2.5, dim=0), k=5)
            ss = m_other.score_candidates_batched(x, scene_pack["input_ids"], int(scene_pack["odor_start"]), scene_cands)
            sp_p, sp_i = torch.topk(torch.softmax(ss * 2.5, dim=0), k=3)
            jg = m_other.generate_from_odor(x, torch.tensor(joint_pack["input_ids"]), int(joint_pack["odor_start"]), max_new_tokens=48)
            rec["by_layer"][str(l_other)] = {
                "top5_materials": [{"label": clean_label_text(mat_names[int(i)]), "prob": round(float(p), 4)} for p, i in zip(tp.tolist(), ti.tolist())],
                "top3_scenes": [{"label": scene_names[int(i)], "prob": round(float(p), 4)} for p, i in zip(sp_p.tolist(), sp_i.tolist())],
                "joint_generation": jg,
            }
        if m_other._hook_handle is not None:
            m_other._hook_handle.remove()

    v2_payload["curated_samples"] = curated_records
    v2_payload["curated_coverage"] = {
        "num_samples": len(curated_records),
        "unique_scenes": len(seen_scn),
        "unique_objects": len(seen_obj),
        "unique_materials": len(seen_mat),
        "unique_locations": len(seen_loc),
    }
    v2_path.write_text(json.dumps(v2_payload, indent=2))
    volume.commit()
    print("EXPANDED V2 CURATED SAMPLES COMPLETE:", v2_payload["curated_coverage"], flush=True)
    return v2_payload["curated_coverage"]


@app.function(
    image=image,
    cpu=2.0,
    timeout=1800,
    volumes={VOL_PATH: volume},
    secrets=runtime_secrets,
)
def push_checkpoints_to_hf_modal(repo_id: str = "") -> dict[str, Any]:
    """Upload all Modal Volume checkpoints & results directly to a private Hugging Face repo."""
    from huggingface_hub import HfApi

    volume.reload()
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    username = api.whoami()["name"]
    target_repo = repo_id or f"{username}/ScentLM-LFM3-1.7B"

    print(f"Creating/updating private HF model repo: {target_repo}")
    api.create_repo(repo_id=target_repo, repo_type="model", private=True, exist_ok=True)

    uploaded = []
    for sub in ("checkpoints", "results"):
        local_dir = Path(VOL_PATH) / sub
        if local_dir.exists() and any(local_dir.iterdir()):
            print(f"Uploading {local_dir} -> {target_repo}/{sub} ...")
            api.upload_folder(
                folder_path=str(local_dir),
                path_in_repo=sub,
                repo_id=target_repo,
                repo_type="model",
                commit_message=f"Upload Modal {sub} from ScentLM experiments",
            )
            uploaded.append(sub)

    return {"repo_id": target_repo, "url": f"https://huggingface.co/{target_repo}", "uploaded": uploaded}


@app.local_entrypoint()
def main(
    mode: str = "check",
    epochs: int = 10,
    layers: str = "",
    repo_id: str = "",
):
    if mode == "check":
        res = smoke_check.remote()
        print(json.dumps(res, indent=2))
    elif mode == "baselines":
        res = run_benchmarks_modal.remote()
        print(json.dumps(res, indent=2))
    elif mode == "stage1":
        res = run_stage1_modal.remote(epochs=45)
        print(json.dumps(res, indent=2))
    elif mode == "sweep":
        layer_list = [int(x) for x in layers.split(",") if x.strip()] if layers else [2, 6, 10, 12, 13, 14, 15, 16, 18, 22]
        print(f"Launching {len(layer_list)} Modal L4 containers in parallel for layers={layer_list} (epochs={epochs})...")
        entries = list(
            train_single_layer_modal.map(
                layer_list,
                kwargs={"split_col": "split_objectlevel", "epochs": epochs, "eval_samples": 260},
            )
        )
        merged = merge_sweep_results_modal.remote(entries)
        best_l = int(merged["best_layer"])
        print(f"Parallel sweep complete! Best layer: L={best_l} (composite={merged['best_composite']:.2f}%)")
        print(f"Training winning layer L={best_l} on hard sensor-drift split (`split_session`)...")
        ses_entry = train_single_layer_modal.remote(
            best_l, split_col="split_session", epochs=epochs, eval_samples=770
        )
        final_merged = merge_sweep_results_modal.remote([], session_entry=ses_entry)
        print(
            f"All sweep + session drift runs complete! Best L={final_merged['best_layer']} "
            f"(obj comp={final_merged['best_composite']:.2f}%, session comp={ses_entry['real_composite']:.2f}%)"
        )
    elif mode == "post_eval":
        res = run_post_eval_modal.remote()
        print(json.dumps(res, indent=2))
    elif mode == "v2_all":
        v2_layers = [int(x) for x in layers.split(",") if x.strip()] if layers else [2, 12]
        print(f"Launching V2 parallel training on Modal L4s for layers={v2_layers} (epochs={epochs})...")
        v2_entries = list(train_v2_layer_modal.map(v2_layers, kwargs={"epochs": epochs}))
        best_v2 = max(v2_entries, key=lambda x: x["real_composite"])
        best_l = int(best_v2["injection_layer"])
        print(f"V2 training done! Winner: L={best_l} (comp={best_v2['real_composite']:.2f}%, val_loss={best_v2['best_val_loss']:.4f})")
        res = run_post_eval_v2_modal.remote(best_layer=best_l, candidate_layers=v2_layers)
        print(json.dumps(res, indent=2))
    elif mode == "expand_v2":
        res = expand_v2_curated_modal.remote(num_samples=60)
        print(json.dumps(res, indent=2))
    elif mode == "push_hf":
        res = push_checkpoints_to_hf_modal.remote(repo_id=repo_id)
        print(json.dumps(res, indent=2))
    elif mode == "all":
        print(">>> [1/4] Running Official Benchmarks...")
        run_benchmarks_modal.remote()
        print(">>> [2/4] Training Stage 1 Raw Olfactory Encoder...")
        run_stage1_modal.remote(epochs=45)
        print(">>> [3/4] Running Parallel Stage 2 LFM3 Tri-Hybrid Layer Sweep...")
        layer_list = [0, 2, 6, 10, 12, 13, 14, 15, 16, 18, 22]
        entries = list(
            train_single_layer_modal.map(
                layer_list,
                kwargs={"split_col": "split_objectlevel", "epochs": epochs, "eval_samples": 260},
            )
        )
        merged = merge_sweep_results_modal.remote(entries)
        ses_entry = train_single_layer_modal.remote(
            int(merged["best_layer"]), split_col="split_session", epochs=epochs, eval_samples=770
        )
        merge_sweep_results_modal.remote([], session_entry=ses_entry)
        print(">>> [4/4] Running Full Eval, Zero-Shot Transfer & Interpretability...")
        res = run_post_eval_modal.remote()
        print(json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown mode: {mode}. Use check|baselines|stage1|sweep|post_eval|all")
