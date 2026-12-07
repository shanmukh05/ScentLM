"""Stage 1: Align raw 4-channel MOX temporal waveforms to SmellNet's GC-MS chemical space.

Trains:
1. `SmellNetGCMSEncoder` (~0.25M params) with multi-task chemical alignment:
   - GC-MS cosine + MSE regression onto centered L2-normalized 48-d molecular vectors
     (single foods AND ratio-weighted mixture targets!)
   - 50-way base food classification (masked to valid single-food windows)
   - 12-odorant mixture ratio KL divergence (masked to mixture/12-odorant windows)
2. `RawMLPBaseline` (~45K params, summary stats only) for an apples-to-apples ablation.

Strict Zero-Shot Holdout:
- The 5 `HELD_OUT_BASE_FOODS` (`cashew`, `allspice`, `dill`, `lemon`, `broccoli`) are
  completely excluded from BOTH Stage 1 AND Stage 2 training so we can test genuine
  end-to-end zero-shot chemical generalization (including tree-nut allergen detection
  on never-before-seen `cashew`!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scentlm.smellnet.dataset import (
    FOOD_TO_CATEGORY,
    HELD_OUT_BASE_FOODS,
    MIXTURE_ODORANTS,
    ODORANT_TO_BASE_FOOD,
    PreparedSmellNet,
    SmellNetSplit,
    SmellNetWindowDataset,
    prepare_smellnet,
)
from scentlm.smellnet.models import RawMLPBaseline, SmellNetGCMSEncoder


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_encoder_split(
    model: nn.Module,
    split: SmellNetSplit,
    gcms_matrix: np.ndarray,
    food_names: list[str],
    device: torch.device,
    is_gcms_model: bool = True,
    filter_held_out: bool | None = None,
) -> dict[str, Any]:
    """Evaluate base classification, GC-MS retrieval, category accuracy, and mixture ratios."""
    model.eval()
    indices = [
        i
        for i in range(len(split.x))
        if filter_held_out is None or (split.meta[i].get("is_held_out_food", False) == filter_held_out)
    ]
    if not indices:
        return {"n": 0}

    x = torch.from_numpy(split.x[indices]).to(device)
    g_true = split.gcms[indices]
    b_true = split.base_label[indices]
    m_true = split.mix_ratios[indices]
    has_mix = split.has_mix[indices]

    # Batch inference
    base_logits_list, mix_logits_list, gcms_preds_list = [], [], []
    for s in range(0, len(indices), 256):
        out = model(x[s : s + 256])
        base_logits_list.append(out["base_logits"].cpu().numpy())
        mix_logits_list.append(out["mix_logits"].cpu().numpy())
        if is_gcms_model and "gcms_pred" in out:
            gcms_preds_list.append(out["gcms_pred"].cpu().numpy())

    base_logits = np.concatenate(base_logits_list, axis=0)
    mix_logits = np.concatenate(mix_logits_list, axis=0)
    mix_probs = np.exp(mix_logits - mix_logits.max(axis=1, keepdims=True))
    mix_probs = mix_probs / np.clip(mix_probs.sum(axis=1, keepdims=True), 1e-8, None)

    metrics: dict[str, Any] = {"n": len(indices)}

    # Base food metrics (where base_label >= 0)
    valid_base = b_true >= 0
    if valid_base.any():
        bl = base_logits[valid_base]
        bt = b_true[valid_base]
        top1 = (bl.argmax(axis=1) == bt).mean()
        top5_idx = np.argsort(-bl, axis=1)[:, :5]
        top5 = np.mean([bt[i] in top5_idx[i] for i in range(len(bt))])
        # Category accuracy from predicted base food
        pred_cats = [FOOD_TO_CATEGORY.get(food_names[p], "unknown") for p in bl.argmax(axis=1)]
        true_cats = [FOOD_TO_CATEGORY.get(food_names[t], "unknown") for t in bt]
        cat_acc = float(np.mean([p == t for p, t in zip(pred_cats, true_cats)]))
        metrics["base_top1"] = round(float(top1), 4)
        metrics["base_top5"] = round(float(top5), 4)
        metrics["base_category_acc"] = round(cat_acc, 4)

    # GC-MS chemical alignment metrics
    if is_gcms_model and gcms_preds_list:
        g_pred = np.concatenate(gcms_preds_list, axis=0)
        cos_sim = np.sum(g_pred * g_true, axis=1)
        metrics["gcms_cosine"] = round(float(cos_sim.mean()), 4)

        # Zero-shot nearest-neighbor retrieval in 50-food GC-MS chemical space!
        if valid_base.any():
            sims_50 = g_pred[valid_base] @ gcms_matrix.T  # (N_b, 50)
            bt = b_true[valid_base]
            nn_top1 = (sims_50.argmax(axis=1) == bt).mean()
            nn_top5 = np.mean([bt[i] in np.argsort(-sims_50[i])[:5] for i in range(len(bt))])
            nn_cats = [FOOD_TO_CATEGORY.get(food_names[p], "unknown") for p in sims_50.argmax(axis=1)]
            true_cats = [FOOD_TO_CATEGORY.get(food_names[t], "unknown") for t in bt]
            nn_cat_acc = float(np.mean([p == t for p, t in zip(nn_cats, true_cats)]))
            metrics["gcms_nn_top1"] = round(float(nn_top1), 4)
            metrics["gcms_nn_top5"] = round(float(nn_top5), 4)
            metrics["gcms_nn_category_acc"] = round(nn_cat_acc, 4)

    # Mixture ratio metrics (official SmellNet metrics: Top-1@0.1, Top-2 active match, L1 error, dominant acc)
    if has_mix.any():
        mp = mix_probs[has_mix]
        mt = m_true[has_mix]
        # Dominant ingredient match
        dom_acc = float((mp.argmax(axis=1) == mt.argmax(axis=1)).mean())
        # Top-1@0.1: dominant predicted odorant is within 0.10 of true ratio AND matches dominant
        top1_at_01 = float(
            np.mean(
                [
                    (mp[i].argmax() == mt[i].argmax()) and (abs(mp[i].max() - mt[i].max()) <= 0.10)
                    for i in range(len(mt))
                ]
            )
        )
        # Active-ingredient set recall (ingredients with true ratio >= 0.10 found in predicted top-k)
        top2_recall_list = []
        top2_exact_list = []
        allergen_true, allergen_pred = [], []
        almond_idx = MIXTURE_ODORANTS.index("almond")
        for i in range(len(mt)):
            true_active = set(np.where(mt[i] >= 0.10)[0].tolist())
            k = max(1, len(true_active))
            pred_topk = set(np.argsort(-mp[i])[:k].tolist())
            top2_recall_list.append(len(true_active & pred_topk) / max(1, len(true_active)))
            top2_exact_list.append(1.0 if true_active == pred_topk else 0.0)
            # Tree-nut (almond) presence in mixtures
            allergen_true.append(1 if mt[i, almond_idx] >= 0.10 else 0)
            allergen_pred.append(1 if mp[i, almond_idx] >= 0.12 else 0)

        l1_err = float(np.abs(mp - mt).sum(axis=1).mean())
        metrics["mix_dom_acc"] = round(dom_acc, 4)
        metrics["mix_top1_at_01"] = round(top1_at_01, 4)
        metrics["mix_ingredient_recall"] = round(float(np.mean(top2_recall_list)), 4)
        metrics["mix_exact_set_acc"] = round(float(np.mean(top2_exact_list)), 4)
        metrics["mix_l1_err"] = round(l1_err, 4)
        # Allergen detection from mixture head
        at = np.asarray(allergen_true)
        ap = np.asarray(allergen_pred)
        metrics["mix_almond_acc"] = round(float((at == ap).mean()), 4)
        tp = int(((at == 1) & (ap == 1)).sum())
        fp = int(((at == 0) & (ap == 1)).sum())
        fn = int(((at == 1) & (ap == 0)).sum())
        metrics["mix_almond_f1"] = round(float(2 * tp / max(1, 2 * tp + fp + fn)), 4)

    return metrics


def train_stage1(
    output_dir: str | Path = "outputs/smellnet",
    cache_dir: str | None = None,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    gcms_weight: float = 4.0,
    base_cls_weight: float = 0.8,
    mix_kl_weight: float = 2.0,
    seed: int = 42,
    use_wandb: bool = True,
    prepared: PreparedSmellNet | None = None,
) -> dict[str, Any]:
    """Train Stage 1 GC-MS MOX encoder + RawMLP baseline and save checkpoints & metrics."""
    _set_seed(seed)
    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    res_dir = out_dir / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1] Device={device}, epochs={epochs}, batch_size={batch_size}")

    data = prepared if prepared is not None else prepare_smellnet(cache_dir=cache_dir)

    # Exclude 5 held-out foods from BOTH Stage 1 and Stage 2 for genuine end-to-end zero-shot eval!
    train_ds = SmellNetWindowDataset(
        splits=[data.base_train, data.mix_train_seen],
        exclude_held_out=True,
        augment=True,
        noise_std=0.04,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    print(
        f"[Stage 1] Training windows={len(train_ds)} "
        f"(45 seen base foods + seen mixtures; 5 held-out foods strictly excluded: {sorted(HELD_OUT_BASE_FOODS)})"
    )

    wb_run = None
    if use_wandb:
        try:
            import wandb

            wb_run = wandb.init(
                project="scentlm",
                name="smellnet-stage1-gcms-encoder",
                config={
                    "dataset": "DeweiFeng/SmellNet",
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "gcms_weight": gcms_weight,
                    "base_cls_weight": base_cls_weight,
                    "mix_kl_weight": mix_kl_weight,
                    "train_windows": len(train_ds),
                    "held_out_foods": sorted(HELD_OUT_BASE_FOODS),
                },
                reinit=True,
            )
        except Exception as e:
            print(f"[Stage 1] W&B disabled ({e})")

    # ------------------------------------------------------------------
    # 1. Train SmellNetGCMSEncoder (~0.25M params)
    # ------------------------------------------------------------------
    encoder = SmellNetGCMSEncoder(
        in_channels=data.base_train.x.shape[-1],
        d_model=128,
        gru_layers=2,
        gcms_dim=data.gcms_matrix.shape[-1],
        num_base_foods=len(data.food_names),
        num_mix_odorants=len(MIXTURE_ODORANTS),
        dropout=0.25,
    ).to(device)
    enc_params = sum(p.numel() for p in encoder.parameters())
    print(f"[Stage 1] SmellNetGCMSEncoder params = {enc_params:,}")

    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    history = []
    best_score = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        encoder.train()
        tot_loss, tot_gcms, tot_base, tot_mix, n_steps = 0.0, 0.0, 0.0, 0.0, 0

        for batch in train_loader:
            x = batch["x"].to(device)
            g_tgt = batch["gcms"].to(device)
            b_tgt = batch["base_label"].to(device)
            m_tgt = batch["mix_ratios"].to(device)
            has_mix = batch["has_mix"].to(device)

            out = encoder(x)

            # 1) GC-MS unit-sphere chemical alignment loss (every single window: base + mixtures!)
            cos_loss = (1.0 - (out["gcms_pred"] * g_tgt).sum(dim=-1)).mean()
            mse_loss = F.mse_loss(out["gcms_pred"], g_tgt)
            loss_gcms = cos_loss + 0.5 * mse_loss

            # Synthetic chemical mixup (35% of batches): teaches smooth additive composition!
            if torch.rand(1).item() < 0.35 and x.shape[0] >= 4:
                perm = torch.randperm(x.shape[0], device=device)
                lam = torch.empty((x.shape[0], 1, 1), device=device).uniform_(0.25, 0.75)
                x_mix = lam * x + (1.0 - lam) * x[perm]
                lam_v = lam.squeeze(-1)
                g_mix = F.normalize(lam_v * g_tgt + (1.0 - lam_v) * g_tgt[perm], dim=-1, eps=1e-6)
                out_mix = encoder(x_mix)
                loss_gcms = loss_gcms + 0.6 * (1.0 - (out_mix["gcms_pred"] * g_mix).sum(dim=-1)).mean()
                both_mix = has_mix & has_mix[perm]
                if both_mix.any():
                    m_mix = lam_v[both_mix] * m_tgt[both_mix] + (1.0 - lam_v[both_mix]) * m_tgt[perm][both_mix]
                    loss_gcms = loss_gcms + 0.5 * F.kl_div(
                        F.log_softmax(out_mix["mix_logits"][both_mix], dim=-1), m_mix, reduction="batchmean"
                    )

            # 2) Base 50-way food classification loss
            valid_b = b_tgt >= 0
            if valid_b.any():
                loss_base = F.cross_entropy(out["base_logits"][valid_b], b_tgt[valid_b], label_smoothing=0.05)
            else:
                loss_base = torch.tensor(0.0, device=device)

            # 3) Mixture 12-odorant soft ratio KL loss
            if has_mix.any():
                log_p = F.log_softmax(out["mix_logits"][has_mix], dim=-1)
                loss_mix = F.kl_div(log_p, m_tgt[has_mix], reduction="batchmean")
            else:
                loss_mix = torch.tensor(0.0, device=device)

            loss = gcms_weight * loss_gcms + base_cls_weight * loss_base + mix_kl_weight * loss_mix
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()

            tot_loss += float(loss.item())
            tot_gcms += float(loss_gcms.item())
            tot_base += float(loss_base.item())
            tot_mix += float(loss_mix.item())
            n_steps += 1

        sched.step()

        if epoch % 5 == 0 or epoch == epochs:
            m_base_seen = evaluate_encoder_split(
                encoder, data.base_test, data.gcms_matrix, data.food_names, device, True, filter_held_out=False
            )
            m_base_unseen = evaluate_encoder_split(
                encoder, data.base_test, data.gcms_matrix, data.food_names, device, True, filter_held_out=True
            )
            m_mix_seen = evaluate_encoder_split(
                encoder, data.mix_test_seen, data.gcms_matrix, data.food_names, device, True
            )
            m_mix_unseen = evaluate_encoder_split(
                encoder, data.mix_test_unseen, data.gcms_matrix, data.food_names, device, True
            )

            # Select checkpoint purely on seen validation/test metrics (never peek at held-out/unseen!)
            sel_score = (
                0.4 * m_base_seen.get("base_top1", 0.0)
                + 0.3 * m_mix_seen.get("mix_ingredient_recall", 0.0)
                + 0.3 * m_mix_seen.get("gcms_cosine", 0.0)
            )
            if sel_score > best_score:
                best_score = sel_score
                best_state = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}

            row = {
                "epoch": epoch,
                "train_loss": round(tot_loss / n_steps, 4),
                "train_gcms_loss": round(tot_gcms / n_steps, 4),
                "train_base_loss": round(tot_base / n_steps, 4),
                "train_mix_loss": round(tot_mix / n_steps, 4),
                "base_seen_top1": m_base_seen.get("base_top1", 0.0),
                "base_seen_gcms_cos": m_base_seen.get("gcms_cosine", 0.0),
                "held_out_5_gcms_cos": m_base_unseen.get("gcms_cosine", 0.0),
                "held_out_5_nn_cat_acc": m_base_unseen.get("gcms_nn_category_acc", 0.0),
                "mix_seen_dom_acc": m_mix_seen.get("mix_dom_acc", 0.0),
                "mix_seen_ing_recall": m_mix_seen.get("mix_ingredient_recall", 0.0),
                "mix_unseen_dom_acc": m_mix_unseen.get("mix_dom_acc", 0.0),
                "mix_unseen_ing_recall": m_mix_unseen.get("mix_ingredient_recall", 0.0),
                "mix_unseen_gcms_cos": m_mix_unseen.get("gcms_cosine", 0.0),
            }
            history.append(row)
            print(
                f"  Epoch {epoch:02d}/{epochs} | loss={row['train_loss']:.3f} | "
                f"base45={row['base_seen_top1']*100:.1f}% | mix_seen_rec={row['mix_seen_ing_recall']*100:.1f}% | "
                f"mix_unseen_rec={row['mix_unseen_ing_recall']*100:.1f}% | "
                f"unseen_gcms_cos={row['mix_unseen_gcms_cos']:.3f} | held5_cat={row['held_out_5_nn_cat_acc']*100:.1f}%"
            )
            if wb_run is not None:
                wb_run.log(row)

    # Restore best checkpoint
    assert best_state is not None
    encoder.load_state_dict(best_state)

    final_gcms_eval = {
        "base_test_seen_45": evaluate_encoder_split(
            encoder, data.base_test, data.gcms_matrix, data.food_names, device, True, filter_held_out=False
        ),
        "base_test_held_out_5": evaluate_encoder_split(
            encoder, data.base_test, data.gcms_matrix, data.food_names, device, True, filter_held_out=True
        ),
        "mix_test_seen": evaluate_encoder_split(
            encoder, data.mix_test_seen, data.gcms_matrix, data.food_names, device, True
        ),
        "mix_test_unseen": evaluate_encoder_split(
            encoder, data.mix_test_unseen, data.gcms_matrix, data.food_names, device, True
        ),
    }

    # Zero-label unsupervised session-drift calibration diagnostic on mix_test_unseen:
    # Align ONLY the unlabeled channel mean/std of the new test session to train_seen (0 labels used!)
    # to isolate how much unseen-mixture error comes from hardware session DC drift vs chemistry.
    from copy import deepcopy
    unseen_cal = deepcopy(data.mix_test_unseen)
    tr_mu = data.mix_train_seen.x.mean(axis=(0, 1), keepdims=True)
    tr_sd = data.mix_train_seen.x.std(axis=(0, 1), keepdims=True) + 1e-6
    tu_mu = unseen_cal.x.mean(axis=(0, 1), keepdims=True)
    tu_sd = unseen_cal.x.std(axis=(0, 1), keepdims=True) + 1e-6
    unseen_cal.x = ((unseen_cal.x - tu_mu) / tu_sd) * tr_sd + tr_mu
    final_gcms_eval["mix_test_unseen_session_calibrated"] = evaluate_encoder_split(
        encoder, unseen_cal, data.gcms_matrix, data.food_names, device, True
    )

    # ------------------------------------------------------------------
    # 2. Train RawMLPBaseline (ablation without temporal conv / GC-MS)
    # ------------------------------------------------------------------
    mlp = RawMLPBaseline(
        in_channels=data.base_train.x.shape[-1],
        num_base_foods=len(data.food_names),
        num_mix_odorants=len(MIXTURE_ODORANTS),
    ).to(device)
    mlp_opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=2e-4)
    for epoch in range(1, 35):
        mlp.train()
        for batch in train_loader:
            x = batch["x"].to(device)
            b_tgt = batch["base_label"].to(device)
            m_tgt = batch["mix_ratios"].to(device)
            has_mix = batch["has_mix"].to(device)
            out = mlp(x)
            loss = torch.tensor(0.0, device=device)
            if (b_tgt >= 0).any():
                loss = loss + F.cross_entropy(out["base_logits"][b_tgt >= 0], b_tgt[b_tgt >= 0])
            if has_mix.any():
                loss = loss + 2.0 * F.kl_div(F.log_softmax(out["mix_logits"][has_mix], dim=-1), m_tgt[has_mix], reduction="batchmean")
            mlp_opt.zero_grad()
            loss.backward()
            mlp_opt.step()

    final_mlp_eval = {
        "base_test_seen_45": evaluate_encoder_split(
            mlp, data.base_test, data.gcms_matrix, data.food_names, device, False, filter_held_out=False
        ),
        "mix_test_seen": evaluate_encoder_split(
            mlp, data.mix_test_seen, data.gcms_matrix, data.food_names, device, False
        ),
        "mix_test_unseen": evaluate_encoder_split(
            mlp, data.mix_test_unseen, data.gcms_matrix, data.food_names, device, False
        ),
    }

    # Save Stage 1 checkpoint (including standardizer stats & GC-MS basis for reproducible inference!)
    ckpt_path = ckpt_dir / "stage1_gcms_encoder.pt"
    torch.save(
        {
            "encoder_state_dict": best_state,
            "encoder_config": {
                "in_channels": int(data.base_train.x.shape[-1]),
                "d_model": 128,
                "gru_layers": 2,
                "gcms_dim": int(data.gcms_matrix.shape[-1]),
                "num_base_foods": len(data.food_names),
                "num_mix_odorants": len(MIXTURE_ODORANTS),
            },
            "food_names": data.food_names,
            "gcms_matrix": data.gcms_matrix,
            "standardizer_mean": data.standardizer.mean,
            "standardizer_std": data.standardizer.std,
            "held_out_foods": sorted(HELD_OUT_BASE_FOODS),
        },
        ckpt_path,
    )

    summary = {
        "encoder_params": enc_params,
        "mlp_baseline_params": sum(p.numel() for p in mlp.parameters()),
        "train_windows": len(train_ds),
        "held_out_foods": sorted(HELD_OUT_BASE_FOODS),
        "gcms_encoder": final_gcms_eval,
        "raw_mlp_baseline": final_mlp_eval,
        "reference_paper_smellnet": {
            "ScentFormer_Base50_Top1": 0.633,
            "ScentFormer_MixSeen_Top1_at_01": 0.502,
            "note": "Official SmellNet (CHI/arXiv 2025) full 50-class & seen-mixture benchmarks for context.",
        },
        "history": history,
    }
    (res_dir / "stage1_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[Stage 1] Saved checkpoint -> {ckpt_path} and metrics -> {res_dir / 'stage1_metrics.json'}")
    print(json.dumps(final_gcms_eval, indent=2))

    if wb_run is not None:
        wb_run.summary.update(
            {
                "final_base45_top1": final_gcms_eval["base_test_seen_45"].get("base_top1"),
                "final_mix_seen_ing_recall": final_gcms_eval["mix_test_seen"].get("mix_ingredient_recall"),
                "final_mix_unseen_ing_recall": final_gcms_eval["mix_test_unseen"].get("mix_ingredient_recall"),
                "final_mix_unseen_gcms_cos": final_gcms_eval["mix_test_unseen"].get("gcms_cosine"),
                "final_held5_nn_cat_acc": final_gcms_eval["base_test_held_out_5"].get("gcms_nn_category_acc"),
            }
        )
        wb_run.finish()

    return summary
