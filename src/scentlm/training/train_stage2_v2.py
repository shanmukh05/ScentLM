"""Stage 2 V2 Training: Instruction-Diverse + Rich Sensory Alignment into Frozen LFM3-1.7B."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from scentlm.data.dataset import PreparedSplit, SUPERVISED_TASKS, clean_label_text
from scentlm.data.prompts import TRAIN_TASK_QUESTIONS
from scentlm.data.prompts_v2 import (
    V2_EVAL_ZERO_SHOT_PROMPTS,
    build_chat_prompt_v2,
    sample_v2_training_pair,
)
from scentlm.models.odor_encoder import OlfactoryEncoder
from scentlm.models.projector import OlfactoryCrossAttentionProjector
from scentlm.models.scent_lfm3 import ScentTransferLFM3
from scentlm.training.train_stage2 import make_collate_fn, pick_qualitative_probe_indices


class ScentChatDatasetV2(Dataset):
    """V2 instruction-diverse dataset with enable_thinking=False and rich sensory targets."""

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
        val_mode: bool = False,
        seed: int = 42,
    ):
        self.raw = raw
        self.labels = labels
        self.class_names = class_names
        self.tokenizer = tokenizer
        self.num_odor_slots = num_odor_slots
        self.augment = augment
        self.noise_std = noise_std
        self.channel_drop = channel_drop
        self.val_mode = val_mode
        self.rng = random.Random(seed)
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

        s_name = self.class_names["scene"][s_id] if s_id >= 0 else "campus building"
        m_name = self.class_names["material"][m_id] if m_id >= 0 else "unknown"
        o_name = self.class_names["object"][o_id] if o_id >= 0 else "unknown"

        if self.val_mode:
            q = TRAIN_TASK_QUESTIONS["joint"][0]
            a = f"Scene: {clean_label_text(s_name)}. Material: {clean_label_text(m_name)}. Object: {clean_label_text(o_name)}."
        else:
            q, a = sample_v2_training_pair(
                s_name,
                m_name,
                o_name,
                self.class_names["scene"],
                self.class_names["material"],
                self.class_names["object"],
                self.rng,
            )

        pack = build_chat_prompt_v2(
            tokenizer=self.tokenizer,
            question=q,
            num_odor_slots=self.num_odor_slots,
            slot_token_id=self._slot_token_id,
            answer=a,
        )
        return {
            "raw": x_raw,
            "input_ids": pack["input_ids"],
            "labels": pack["labels"],
            "odor_start": pack["odor_start"],
        }


@torch.no_grad()
def snapshot_generations_v2(
    model: ScentTransferLFM3,
    sp: PreparedSplit,
    indices: list[int],
    num_odor_slots: int = 16,
) -> list[dict[str, str]]:
    model.encoder.eval()
    model.projector.eval()
    q = V2_EVAL_ZERO_SHOT_PROMPTS["rich_assistant_analysis"]
    pack = build_chat_prompt_v2(model.tokenizer, q, num_odor_slots=num_odor_slots)
    prompt_ids = torch.tensor(pack["input_ids"], dtype=torch.long)
    odor_start = int(pack["odor_start"])

    snaps = []
    for idx in indices:
        x = torch.from_numpy(sp.test_raw[idx]).unsqueeze(0)
        pred = model.generate_from_odor(x, prompt_ids, odor_start, max_new_tokens=110)
        snaps.append(
            {
                "test_idx": idx,
                "location": sp.test_meta[idx]["location"],
                "ground_truth": (
                    f"{sp.class_names['scene'][int(sp.test_labels['scene'][idx])]} | "
                    f"{clean_label_text(sp.class_names['material'][int(sp.test_labels['material'][idx])])} | "
                    f"{clean_label_text(sp.class_names['object'][int(sp.test_labels['object'][idx])])}"
                ),
                "prediction": pred,
            }
        )
    return snaps


def train_stage2_v2(
    llm,
    tokenizer,
    sp: PreparedSplit,
    injection_layer: int = 12,
    stage1_ckpt_path: str | Path | None = None,
    num_odor_slots: int = 16,
    epochs: int = 8,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    encoder_lr: float = 8e-5,
    projector_lr: float = 4e-4,
    ckpt_path: str | Path | None = None,
    wandb_run=None,
) -> tuple[ScentTransferLFM3, dict[str, Any]]:
    """Train Stage 2 V2 instruction-diverse adapter at `injection_layer` of frozen LFM3-1.7B."""
    device = next(llm.parameters()).device
    torch.manual_seed(1042 + injection_layer)
    np.random.seed(1042 + injection_layer)
    random.seed(1042 + injection_layer)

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
        print(f"  [V2] Loaded Stage 1 encoder weights from {stage1_ckpt_path}")

    projector = OlfactoryCrossAttentionProjector(
        d_encoder=256,
        d_latent=512,
        d_llm=int(llm.config.hidden_size),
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

    assert sum(p.numel() for p in model.llm.parameters() if p.requires_grad) == 0

    cal_pack = build_chat_prompt_v2(
        tokenizer, TRAIN_TASK_QUESTIONS["joint"][0], num_odor_slots=num_odor_slots
    )
    layer_rms = model.calibrate_layer_rms(torch.tensor([cal_pack["input_ids"]], dtype=torch.long, device=device))
    layer_type = "embedding" if injection_layer == 0 else str(llm.config.layer_types[injection_layer])
    print(f"\n=== Stage 2 V2 (Instruction-Diverse) | L={injection_layer:02d} ({layer_type}) | rms={layer_rms:.4f} ===")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = make_collate_fn(pad_id)

    train_ds = ScentChatDatasetV2(
        sp.train_raw, sp.train_labels, sp.class_names, tokenizer,
        num_odor_slots=num_odor_slots, augment=True, val_mode=False, seed=42 + injection_layer,
    )
    val_ds = ScentChatDatasetV2(
        sp.test_raw, sp.test_labels, sp.class_names, tokenizer,
        num_odor_slots=num_odor_slots, augment=False, val_mode=True,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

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

    history = []
    best_val_loss = float("inf")
    best_state = None
    snaps = []

    for epoch in range(1, epochs + 1):
        model.encoder.train()
        model.projector.train()
        model.llm.eval()
        tr_loss = 0.0
        n_b = 0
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
            (out.loss / grad_accum_steps).backward()
            tr_loss += float(out.loss.item())
            n_b += 1
            if step_idx % grad_accum_steps == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.projector.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        tr_loss /= max(n_b, 1)

        model.encoder.eval()
        model.projector.eval()
        v_losses = []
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
                v_losses.append(float(out.loss.item()))
        v_loss = float(np.mean(v_losses))
        learned_rms = float(torch.exp(model.projector.log_rms_scale).item())
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(v_loss, 4), "rms": round(learned_rms, 4)})
        print(f"  [V2 L={injection_layer:02d}] Epoch {epoch:02d}/{epochs} | train_loss={tr_loss:.4f} | val_loss={v_loss:.4f} | rms={learned_rms:.4f}")

        if wandb_run is not None:
            wandb_run.log(
                {
                    f"v2/L{injection_layer:02d}/epoch": epoch,
                    f"v2/L{injection_layer:02d}/train_loss": tr_loss,
                    f"v2/L{injection_layer:02d}/val_loss": v_loss,
                    f"v2/L{injection_layer:02d}/rms": learned_rms,
                }
            )

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {
                "version": "v2",
                "enable_thinking": False,
                "injection_layer": injection_layer,
                "layer_type": layer_type,
                "num_odor_slots": num_odor_slots,
                "encoder": {k: v.cpu().clone() for k, v in model.encoder.state_dict().items()},
                "projector": {k: v.cpu().clone() for k, v in model.projector.state_dict().items()},
                "best_val_loss": best_val_loss,
            }

        if epoch in (max(1, epochs // 2), epochs):
            snaps.append({"epoch": epoch, "samples": snapshot_generations_v2(model, sp, probe_indices, num_odor_slots)})

    if best_state is not None:
        model.load_adapter_state_dict(best_state)
        if ckpt_path is not None:
            cp = Path(ckpt_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, cp)
            print(f"  Saved Stage 2 V2 checkpoint to {cp}")

    return model, {
        "version": "v2",
        "injection_layer": injection_layer,
        "layer_type": layer_type,
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
        "evolution_snapshots": snaps,
    }
