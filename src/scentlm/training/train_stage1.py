"""Stage 1 Training: Raw Olfactory Temporal Encoder Pretraining (Multi-Scale CNN + BiGRU).

Analogous to Thought Transfer's Stage 1 phoneme CTC pretraining:
teaches the raw temporal encoder rich chemical representations strictly on
supervised targets (scene, material, object), NEVER touching zero-shot attributes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scentlm.data.dataset import OlfactionTensorDataset, SUPERVISED_TASKS, prepare_split
from scentlm.models.odor_encoder import OlfactoryEncoder
from scentlm.training.train_baselines import compute_classification_metrics


def train_stage1_encoder(
    split_col: str = "split_objectlevel",
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 1e-3,
    d_model: int = 256,
    cache_dir: str | None = None,
    ckpt_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    wandb_run=None,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    sp = prepare_split(split_col=split_col, cache_dir=cache_dir)
    num_classes = {t: len(sp.class_names[t]) for t in SUPERVISED_TASKS}

    train_ds = OlfactionTensorDataset(
        sp.train_raw, sp.train_coip, sp.train_smellprint, sp.train_env, sp.train_labels,
        augment=True, noise_std=0.03, channel_drop=0.08,
    )
    test_ds = OlfactionTensorDataset(
        sp.test_raw, sp.test_coip, sp.test_smellprint, sp.test_env, sp.test_labels, augment=False
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    encoder = OlfactoryEncoder(
        in_channels=sp.train_raw.shape[-1],
        d_model=d_model,
        num_gru_layers=2,
        dropout=0.2,
        num_classes=num_classes,
    ).to(device)

    # Mild inverse-sqrt class weighting for skewed material & object classes
    class_weights = {}
    for t in SUPERVISED_TASKS:
        valid_y = sp.train_labels[t][sp.train_labels[t] >= 0]
        counts = np.bincount(valid_y, minlength=num_classes[t]).astype(np.float32)
        w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
        w = w / w.mean()
        class_weights[t] = torch.tensor(w, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_w = {"scene": 1.0, "material": 1.5, "object": 1.5}

    best_score = -1.0
    best_state = None
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        encoder.train()
        tr_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            x = batch["raw"].to(device)
            out = encoder(x)
            loss = sum(
                loss_w[t]
                * F.cross_entropy(
                    out[f"logits_{t}"],
                    batch[t].to(device),
                    weight=class_weights[t] if t != "scene" else None,
                    ignore_index=-1,
                    label_smoothing=0.05,
                )
                for t in SUPERVISED_TASKS
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_batches += 1
        sched.step()
        tr_loss /= max(n_batches, 1)

        if epoch % 3 == 0 or epoch == epochs:
            encoder.eval()
            all_logits = {t: [] for t in SUPERVISED_TASKS}
            all_y = {t: [] for t in SUPERVISED_TASKS}
            with torch.no_grad():
                for batch in test_loader:
                    out = encoder(batch["raw"].to(device))
                    for t in SUPERVISED_TASKS:
                        all_logits[t].append(out[f"logits_{t}"].cpu().numpy())
                        all_y[t].append(batch[t].numpy())
            metrics = {
                t: compute_classification_metrics(
                    np.concatenate(all_y[t]), np.concatenate(all_logits[t], axis=0)
                )
                for t in SUPERVISED_TASKS
            }
            comp = (
                metrics["scene"]["top1"]
                + metrics["material"]["bal_acc"]
                + metrics["object"]["bal_acc"]
            ) / 3.0
            rec = {"epoch": epoch, "train_loss": round(tr_loss, 4), "composite": round(comp, 2), **metrics}
            history.append(rec)
            print(
                f"  [Stage 1 | {split_col}] Epoch {epoch:02d}/{epochs} | loss={tr_loss:.3f} | "
                f"Scene T1={metrics['scene']['top1']:.1f}% | "
                f"Mat Bal={metrics['material']['bal_acc']:.1f}% (T1={metrics['material']['top1']:.1f}%) | "
                f"Obj Bal={metrics['object']['bal_acc']:.1f}% (T1={metrics['object']['top1']:.1f}%)"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        f"stage1/{split_col}/epoch": epoch,
                        f"stage1/{split_col}/train_loss": tr_loss,
                        f"stage1/{split_col}/scene_top1": metrics["scene"]["top1"],
                        f"stage1/{split_col}/material_bal": metrics["material"]["bal_acc"],
                        f"stage1/{split_col}/material_top1": metrics["material"]["top1"],
                        f"stage1/{split_col}/object_bal": metrics["object"]["bal_acc"],
                        f"stage1/{split_col}/object_top1": metrics["object"]["top1"],
                    }
                )
            if comp > best_score:
                best_score = comp
                best_metrics = metrics
                best_state = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}

    if ckpt_path is not None and best_state is not None:
        cp = Path(ckpt_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "split_col": split_col,
                "in_channels": sp.train_raw.shape[-1],
                "d_model": d_model,
                "num_classes": num_classes,
                "state_dict": best_state,
                "best_metrics": best_metrics,
                "raw_standardizer": sp.raw_standardizer.to_dict(),
            },
            cp,
        )
        print(f"Saved Stage 1 encoder checkpoint to {cp}")

    summary = {
        "split_col": split_col,
        "best_composite": round(best_score, 2),
        "best_metrics": best_metrics,
        "history": history,
    }
    if metrics_path is not None:
        mp = Path(metrics_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(summary, indent=2))
    return summary
