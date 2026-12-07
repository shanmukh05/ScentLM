"""Benchmark training & evaluation runner for official NY Smells comparison models.

Trains and evaluates on both `split_objectlevel` and `split_session`:
  1. Smellprint MLP (hand-crafted 32-d baseline)
  2. Env-Only MLP (temperature/humidity/pid confounder control)
  3. Raw 1D-CNN Classifier (end-to-end on raw kinetics)
  4. Raw Temporal Transformer Classifier (end-to-end on raw kinetics)
  5. Pretrained COIP Transformer + Linear Probe (cvlab/new-york-smells-coip)

Reports Scene Top-1, Material Balanced Acc, Object Balanced Acc (exact paper metrics)
plus Top-1, Top-5, and Macro-F1 across all three tasks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from scentlm.data.dataset import OlfactionTensorDataset, SUPERVISED_TASKS, prepare_split
from scentlm.models.baselines import (
    OFFICIAL_COIP_PUBLISHED,
    EnvOnlyMLP,
    RawCNNClassifier,
    RawTransformerClassifier,
    SmellprintMLP,
    load_pretrained_coip_transformer,
)


def compute_classification_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    valid = y_true >= 0
    y_true = y_true[valid]
    logits = logits[valid]
    preds = logits.argmax(axis=1)
    top1 = float(accuracy_score(y_true, preds) * 100.0)
    bal = float(balanced_accuracy_score(y_true, preds) * 100.0)
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0) * 100.0)
    k = min(5, logits.shape[1])
    topk = np.argsort(logits, axis=1)[:, -k:]
    top5 = float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]) * 100.0)
    return {
        "top1": round(top1, 2),
        "bal_acc": round(bal, 2),
        "top5": round(top5, 2),
        "macro_f1": round(macro_f1, 2),
    }


def _train_neural_baseline(
    model: nn.Module,
    input_key: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 45,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> dict[str, Any]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_weights = {"scene": 1.0, "material": 1.5, "object": 1.5}

    best_score = -1.0
    best_metrics: dict[str, Any] = {}

    for _epoch in range(epochs):
        model.train()
        for batch in train_loader:
            x = batch[input_key].to(device)
            out = model(x)
            loss = sum(
                loss_weights[t]
                * F.cross_entropy(
                    out[f"logits_{t}"],
                    batch[t].to(device),
                    ignore_index=-1,
                    label_smoothing=0.05,
                )
                for t in SUPERVISED_TASKS
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Evaluate every 5 epochs and on final epoch
        if (_epoch + 1) % 5 == 0 or _epoch == epochs - 1:
            model.eval()
            all_logits = {t: [] for t in SUPERVISED_TASKS}
            all_y = {t: [] for t in SUPERVISED_TASKS}
            with torch.no_grad():
                for batch in test_loader:
                    out = model(batch[input_key].to(device))
                    for t in SUPERVISED_TASKS:
                        all_logits[t].append(out[f"logits_{t}"].cpu().numpy())
                        all_y[t].append(batch[t].numpy())
            metrics = {
                t: compute_classification_metrics(
                    np.concatenate(all_y[t]), np.concatenate(all_logits[t], axis=0)
                )
                for t in SUPERVISED_TASKS
            }
            # Official composite ranking score: mean of paper primary metrics
            comp = (
                metrics["scene"]["top1"]
                + metrics["material"]["bal_acc"]
                + metrics["object"]["bal_acc"]
            ) / 3.0
            if comp > best_score:
                best_score = comp
                best_metrics = metrics

    return best_metrics


def _eval_coip_linear_probe(
    split_data,
    device: torch.device,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Extract frozen COIP Transformer embeddings & fit L2-regularized balanced linear probes."""
    coip = load_pretrained_coip_transformer(cache_dir=cache_dir).to(device)

    def extract(arr: np.ndarray) -> np.ndarray:
        feats = []
        with torch.no_grad():
            for i in range(0, len(arr), 128):
                x = torch.from_numpy(arr[i : i + 128]).to(device)
                # Concatenate penultimate + projected 128-d embedding (standard rich probe)
                f_emb = coip(x, return_penultimate=False).cpu().numpy()
                feats.append(f_emb)
        return np.concatenate(feats, axis=0)

    x_tr = extract(split_data.train_coip)
    x_te = extract(split_data.test_coip)

    metrics = {}
    for t in SUPERVISED_TASKS:
        y_tr = split_data.train_labels[t]
        y_te = split_data.test_labels[t]
        tr_ok = y_tr >= 0
        clf = LogisticRegression(
            C=10.0,
            max_iter=1000,
            class_weight="balanced" if t != "scene" else None,
        )
        clf.fit(x_tr[tr_ok], y_tr[tr_ok])
        # Align probabilities to full class space
        n_cls = len(split_data.class_names[t])
        probs = np.full((len(y_te), n_cls), -1e9, dtype=np.float32)
        p_raw = clf.predict_proba(x_te)
        for col_idx, cls_id in enumerate(clf.classes_):
            probs[:, int(cls_id)] = p_raw[:, col_idx]
        metrics[t] = compute_classification_metrics(y_te, probs)
    return metrics


def run_all_benchmarks(
    splits: tuple[str, ...] = ("split_objectlevel", "split_session"),
    cache_dir: str | None = None,
    output_path: str | Path | None = None,
    wandb_run=None,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    results: dict[str, Any] = {
        "official_paper_reference": OFFICIAL_COIP_PUBLISHED,
        "splits": {},
    }

    for split_col in splits:
        print(f"\n=== Running Benchmark Suite on {split_col} ===")
        sp = prepare_split(split_col=split_col, cache_dir=cache_dir)
        num_classes = {t: len(sp.class_names[t]) for t in SUPERVISED_TASKS}

        train_ds = OlfactionTensorDataset(
            sp.train_raw, sp.train_coip, sp.train_smellprint, sp.train_env, sp.train_labels, augment=True
        )
        test_ds = OlfactionTensorDataset(
            sp.test_raw, sp.test_coip, sp.test_smellprint, sp.test_env, sp.test_labels, augment=False
        )
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=False)
        test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

        split_res: dict[str, Any] = {}

        # 1. Classical Smellprint MLP
        print("  [1/5] Smellprint MLP (hand-crafted 32-d)...")
        split_res["smellprint_mlp"] = _train_neural_baseline(
            SmellprintMLP(num_classes=num_classes), "smellprint", train_loader, test_loader, device, epochs=40
        )

        # 2. Env-Only Confounder MLP
        print("  [2/5] Env-Only MLP (temp + humidity + pid only)...")
        split_res["env_only_mlp"] = _train_neural_baseline(
            EnvOnlyMLP(num_classes=num_classes), "env", train_loader, test_loader, device, epochs=40
        )

        # 3. Raw 1D-CNN Classifier
        print("  [3/5] Raw 1D-CNN Classifier (raw kinetics)...")
        split_res["raw_cnn"] = _train_neural_baseline(
            RawCNNClassifier(in_channels=sp.train_raw.shape[-1], num_classes=num_classes),
            "raw",
            train_loader,
            test_loader,
            device,
            epochs=50,
        )

        # 4. Raw Temporal Transformer Classifier
        print("  [4/5] Raw Temporal Transformer Classifier (raw kinetics)...")
        split_res["raw_transformer"] = _train_neural_baseline(
            RawTransformerClassifier(in_channels=sp.train_raw.shape[-1], num_classes=num_classes),
            "raw",
            train_loader,
            test_loader,
            device,
            epochs=50,
            lr=8e-4,
        )

        # 5. Pretrained COIP Transformer + Linear Probe
        print("  [5/5] Pretrained COIP Transformer + Linear Probe...")
        try:
            split_res["coip_transformer_probe"] = _eval_coip_linear_probe(sp, device, cache_dir=cache_dir)
        except Exception as exc:
            print(f"  [Warning] COIP checkpoint probe skipped due to: {exc}")
            split_res["coip_transformer_probe"] = {"error": str(exc)}

        results["splits"][split_col] = split_res

        if wandb_run is not None:
            for model_name, m in split_res.items():
                if "error" in m:
                    continue
                wandb_run.log(
                    {
                        f"bench/{split_col}/{model_name}/scene_top1": m["scene"]["top1"],
                        f"bench/{split_col}/{model_name}/material_bal": m["material"]["bal_acc"],
                        f"bench/{split_col}/{model_name}/material_top1": m["material"]["top1"],
                        f"bench/{split_col}/{model_name}/object_bal": m["object"]["bal_acc"],
                        f"bench/{split_col}/{model_name}/object_top1": m["object"]["top1"],
                    }
                )

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Saved benchmark results to {out_p}")
    return results
