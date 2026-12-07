"""Stage 2 Training: Mid-Layer Olfactory Alignment into Frozen LiquidAI/LFM3-1.7B.

Trains ONLY the lightweight OlfactoryEncoder (fine-tuned at low LR) + Cross-Attention
Perceiver Projector (~8.4M total trainable params, ~0.48% of LFM3) while keeping
100% of LiquidAI/LFM3-1.7B frozen (`requires_grad = False`).

Strictly enforces the Zero-Shot Firewall: training samples ONLY query supervised
targets (`scene`, `material`, `object`, `joint`). Held-out attributes (`indoor`,
`material_state`, `material_composition`, `material_form`) are NEVER seen in training.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from scentlm.data.dataset import PreparedSplit, SUPERVISED_TASKS, clean_label_text
from scentlm.data.prompts import (
    TRAIN_TASK_QUESTIONS,
    build_chat_prompt_with_slots,
    format_supervised_target,
)
from scentlm.models.odor_encoder import OlfactoryEncoder
from scentlm.models.projector import OlfactoryCrossAttentionProjector
from scentlm.models.scent_lfm3 import ScentTransferLFM3


class ScentChatDataset(Dataset):
    """Pairs raw e-nose recordings with supervised chat prompts containing K odor slots."""

    def __init__(
        self,
        raw: np.ndarray,
        labels: dict[str, np.ndarray],
        class_names: dict[str, list[str]],
        tokenizer,
        num_odor_slots: int = 16,
        augment: bool = True,
        noise_std: float = 0.03,
        channel_drop: float = 0.08,
        tasks: tuple[str, ...] = ("scene", "material", "object", "joint"),
        deterministic_task: str | None = None,
    ):
        self.raw = raw
        self.labels = labels
        self.class_names = class_names
        self.tokenizer = tokenizer
        self.num_odor_slots = num_odor_slots
        self.augment = augment
        self.noise_std = noise_std
        self.channel_drop = channel_drop
        self.tasks = tasks
        self.deterministic_task = deterministic_task

        # Precompute prompt templates per (task, question_idx) for fast tokenization
        self._slot_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        x_raw = torch.from_numpy(self.raw[idx].copy())
        if self.augment:
            if self.noise_std > 0:
                x_raw = x_raw + torch.randn_like(x_raw) * self.noise_std
            if self.channel_drop > 0:
                mask = (torch.rand(x_raw.shape[-1]) > self.channel_drop).float()
                x_raw = x_raw * mask.unsqueeze(0)

        s_id = int(self.labels["scene"][idx])
        m_id = int(self.labels["material"][idx])
        o_id = int(self.labels["object"][idx])

        valid_tasks = []
        if s_id >= 0:
            valid_tasks.append("scene")
        if m_id >= 0:
            valid_tasks.append("material")
        if o_id >= 0:
            valid_tasks.append("object")
        if s_id >= 0 and m_id >= 0 and o_id >= 0:
            valid_tasks.append("joint")

        if self.deterministic_task and self.deterministic_task in valid_tasks:
            task = self.deterministic_task
        elif valid_tasks:
            cand = [t for t in self.tasks if t in valid_tasks] or valid_tasks
            task = cand[0] if self.deterministic_task else random.choice(cand)
        else:
            task = "scene"

        q_list = TRAIN_TASK_QUESTIONS[task]
        question = q_list[0] if self.deterministic_task else random.choice(q_list)

        scene_name = self.class_names["scene"][s_id] if s_id >= 0 else "unknown"
        mat_name = self.class_names["material"][m_id] if m_id >= 0 else "unknown"
        obj_name = self.class_names["object"][o_id] if o_id >= 0 else "unknown"
        answer = format_supervised_target(task, scene_name, mat_name, obj_name)

        pack = build_chat_prompt_with_slots(
            tokenizer=self.tokenizer,
            question=question,
            num_odor_slots=self.num_odor_slots,
            slot_token_id=self._slot_token_id,
            answer=answer,
        )
        return {
            "raw": x_raw,
            "input_ids": pack["input_ids"],
            "labels": pack["labels"],
            "odor_start": pack["odor_start"],
        }


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        odor_starts = torch.zeros(bsz, dtype=torch.long)
        raw = torch.stack([item["raw"] for item in batch], dim=0)

        for b, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[b, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            labels[b, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
            attn_mask[b, :seq_len] = 1
            odor_starts[b] = int(item["odor_start"])

        return {
            "raw": raw,
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": labels,
            "odor_starts": odor_starts,
        }

    return collate


def pick_qualitative_probe_indices(sp: PreparedSplit, k: int = 5) -> list[int]:
    """Select k diverse, recognizable test smells for epoch-by-epoch qualitative tracking."""
    preferred_objects = ["coffee_tea", "pizza", "plants_shrub", "book", "fixtures_metal"]
    obj_names = sp.class_names["object"]
    obj_to_id = {name: i for i, name in enumerate(obj_names)}
    chosen: list[int] = []
    for name in preferred_objects:
        cid = obj_to_id.get(name)
        if cid is None:
            continue
        matches = np.where(sp.test_labels["object"] == cid)[0]
        if len(matches) > 0:
            chosen.append(int(matches[0]))
    for idx in range(len(sp.test_raw)):
        if len(chosen) >= k:
            break
        if idx not in chosen:
            chosen.append(idx)
    return chosen[:k]


@torch.no_grad()
def snapshot_generations(
    model: ScentTransferLFM3,
    sp: PreparedSplit,
    indices: list[int],
    num_odor_slots: int = 16,
) -> list[dict[str, str]]:
    model.encoder.eval()
    model.projector.eval()
    q = TRAIN_TASK_QUESTIONS["joint"][0]
    pack = build_chat_prompt_with_slots(model.tokenizer, q, num_odor_slots=num_odor_slots)
    prompt_ids = torch.tensor(pack["input_ids"], dtype=torch.long)
    odor_start = int(pack["odor_start"])

    snaps = []
    for idx in indices:
        x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
        pred = model.generate_from_odor(x, prompt_ids, odor_start, max_new_tokens=36)
        truth = format_supervised_target(
            "joint",
            sp.class_names["scene"][int(sp.test_labels["scene"][idx])] if int(sp.test_labels["scene"][idx]) >= 0 else "unknown",
            sp.class_names["material"][int(sp.test_labels["material"][idx])] if int(sp.test_labels["material"][idx]) >= 0 else "unknown",
            sp.class_names["object"][int(sp.test_labels["object"][idx])] if int(sp.test_labels["object"][idx]) >= 0 else "unknown",
        )
        snaps.append(
            {
                "test_idx": idx,
                "location": sp.test_meta[idx]["location"],
                "ground_truth": truth,
                "prediction": pred,
            }
        )
    return snaps


def train_stage2_scent_transfer(
    llm,
    tokenizer,
    sp: PreparedSplit,
    injection_layer: int = 14,
    stage1_ckpt_path: str | Path | None = None,
    num_odor_slots: int = 16,
    epochs: int = 10,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    encoder_lr: float = 8e-5,
    projector_lr: float = 4e-4,
    ckpt_path: str | Path | None = None,
    wandb_run=None,
    log_prefix: str | None = None,
) -> tuple[ScentTransferLFM3, dict[str, Any]]:
    """Train Stage 2 Scent Transfer adapter at `injection_layer` of frozen LFM3-1.7B."""
    device = next(llm.parameters()).device
    torch.manual_seed(42 + injection_layer)
    np.random.seed(42 + injection_layer)
    random.seed(42 + injection_layer)

    num_classes = {t: len(sp.class_names[t]) for t in SUPERVISED_TASKS}
    encoder = OlfactoryEncoder(
        in_channels=sp.train_raw.shape[-1],
        d_model=256,
        num_gru_layers=2,
        dropout=0.2,
        num_classes=num_classes,
    )
    if stage1_ckpt_path is not None and Path(stage1_ckpt_path).exists():
        s1 = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=False)
        encoder.load_state_dict(s1["state_dict"], strict=True)
        print(f"  Loaded Stage 1 encoder weights from {stage1_ckpt_path}")

    hidden_size = int(llm.config.hidden_size)
    projector = OlfactoryCrossAttentionProjector(
        d_encoder=256,
        d_latent=512,
        d_llm=hidden_size,
        num_slots=num_odor_slots,
        num_heads=8,
        num_layers=2,
        dropout=0.1,
        rms_match_scale=True,
    )

    model = ScentTransferLFM3(
        llm=llm,
        tokenizer=tokenizer,
        encoder=encoder.to(device),
        projector=projector.to(device),
        injection_layer=injection_layer,
    )

    # Verify 100% of LFM3 weights are strictly frozen
    frozen_trainable = sum(p.numel() for p in model.llm.parameters() if p.requires_grad)
    assert frozen_trainable == 0, f"LFM3 must be 100% frozen, found {frozen_trainable} trainable params!"
    adapter_params = sum(p.numel() for p in model.encoder.parameters()) + sum(
        p.numel() for p in model.projector.parameters()
    )

    # Calibrate RMS scale to match Layer L's empirical residual stream norm
    cal_pack = build_chat_prompt_with_slots(
        tokenizer, TRAIN_TASK_QUESTIONS["joint"][0], num_odor_slots=num_odor_slots
    )
    cal_ids = torch.tensor([cal_pack["input_ids"]], dtype=torch.long, device=device)
    layer_rms = model.calibrate_layer_rms(cal_ids)
    layer_type = (
        "embedding" if injection_layer == 0 else str(llm.config.layer_types[injection_layer])
    )
    print(
        f"\n=== Stage 2 Scent Transfer | L={injection_layer:02d} ({layer_type}) | "
        f"adapter={adapter_params/1e6:.2f}M params | target_rms={layer_rms:.3f} ==="
    )

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = make_collate_fn(pad_id)

    train_ds = ScentChatDataset(
        sp.train_raw, sp.train_labels, sp.class_names, tokenizer,
        num_odor_slots=num_odor_slots, augment=True,
    )
    val_ds = ScentChatDataset(
        sp.test_raw, sp.test_labels, sp.class_names, tokenizer,
        num_odor_slots=num_odor_slots, augment=False, deterministic_task="joint",
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": encoder_lr, "weight_decay": 1e-3},
            {"params": model.projector.parameters(), "lr": projector_lr, "weight_decay": 1e-2},
        ]
    )
    total_steps = math.ceil(len(train_loader) / grad_accum_steps) * epochs
    warmup_steps = max(1, int(total_steps * 0.08))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    probe_indices = pick_qualitative_probe_indices(sp, k=5)
    evolution_snapshots: list[dict[str, Any]] = [
        {"epoch": 0, "samples": snapshot_generations(model, sp, probe_indices, num_odor_slots)}
    ]

    prefix = log_prefix or f"stage2/L{injection_layer:02d}"
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_adapter_state = None
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.encoder.train()
        model.projector.train()
        model.llm.eval()

        running_loss = 0.0
        n_steps = 0
        last_proj_gnorm = 0.0
        last_enc_gnorm = 0.0
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader, start=1):
            out = model(
                raw_odor=batch["raw"].to(device),
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                odor_starts=batch["odor_starts"].to(device),
                labels=batch["labels"].to(device),
                use_cache=False,
            )
            loss = out.loss / grad_accum_steps
            loss.backward()
            running_loss += float(out.loss.item())
            n_steps += 1

            if step_idx % grad_accum_steps == 0 or step_idx == len(train_loader):
                last_proj_gnorm = float(
                    torch.nn.utils.clip_grad_norm_(model.projector.parameters(), 1.0).item()
                )
                last_enc_gnorm = float(
                    torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0).item()
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

        train_loss = running_loss / max(n_steps, 1)

        # Validation causal LM loss on joint prompt
        model.encoder.eval()
        model.projector.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    raw_odor=batch["raw"].to(device),
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    odor_starts=batch["odor_starts"].to(device),
                    labels=batch["labels"].to(device),
                    use_cache=False,
                )
                val_losses.append(float(out.loss.item()))
        val_loss = float(np.mean(val_losses))
        learned_rms = float(torch.exp(model.projector.log_rms_scale).item())

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "proj_grad_norm": round(last_proj_gnorm, 4),
            "enc_grad_norm": round(last_enc_gnorm, 4),
            "learned_rms_scale": round(learned_rms, 4),
        }
        history.append(rec)
        print(
            f"  [L={injection_layer:02d}] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"rms={learned_rms:.3f} | proj_gn={last_proj_gnorm:.2f}"
        )

        if wandb_run is not None:
            wandb_run.log(
                {
                    f"{prefix}/epoch": epoch,
                    f"{prefix}/train_loss": train_loss,
                    f"{prefix}/val_loss": val_loss,
                    f"{prefix}/proj_grad_norm": last_proj_gnorm,
                    f"{prefix}/enc_grad_norm": last_enc_gnorm,
                    f"{prefix}/learned_rms_scale": learned_rms,
                }
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_adapter_state = {
                "injection_layer": injection_layer,
                "layer_type": layer_type,
                "num_odor_slots": num_odor_slots,
                "encoder": {k: v.cpu().clone() for k, v in model.encoder.state_dict().items()},
                "projector": {k: v.cpu().clone() for k, v in model.projector.state_dict().items()},
                "best_val_loss": best_val_loss,
            }

        # Capture mid-training and final generation evolution snapshots
        if epoch in (max(1, epochs // 2), epochs):
            evolution_snapshots.append(
                {"epoch": epoch, "samples": snapshot_generations(model, sp, probe_indices, num_odor_slots)}
            )

    # Restore best checkpoint weights into model before returning
    if best_adapter_state is not None:
        model.load_adapter_state_dict(best_adapter_state)
        if ckpt_path is not None:
            cp = Path(ckpt_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_adapter_state, cp)
            print(f"  Saved Stage 2 adapter checkpoint to {cp}")

    train_summary = {
        "injection_layer": injection_layer,
        "layer_type": layer_type,
        "adapter_params": adapter_params,
        "initial_layer_rms": round(layer_rms, 4),
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
        "evolution_snapshots": evolution_snapshots,
    }
    return model, train_summary
