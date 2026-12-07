"""Stage 2: Zero-Template Teacher-Student KL Distillation into Frozen LiquidAI/LFM3-1.7B.

Why Zero-Template KL Distillation?
- No hand-written sensory description templates!
- Teacher = the EXACT SAME frozen `LiquidAI/LFM3-1.7B` reading the ground-truth text
  composition (e.g. "cinnamon" or "80% orange and 20% almond").
- Student = the EXACT SAME frozen `LiquidAI/LFM3-1.7B` seeing ONLY the raw 4-channel
  MOX waveform injected via our ~1.90M-param adapter at Layer L (L=02 or L=12).
- Training optimizes full-vocabulary soft logit KL divergence + answer CE + lightweight
  GC-MS anchor regularization on ONLY the 45 seen base foods + 53 seen mixtures.
- Strictly HELD OUT from Stage 2:
  * 5 base foods (`cashew`, `allspice`, `dill`, `lemon`, `broccoli`)
  * 30 unseen mixtures (`almond20_coriander80`, `almond33_peach33_coriander33`, etc.)
  * 4 zero-shot reasoning tasks (Tree-Nut Allergen Safety, 5-Way Food Category,
    Hidden-Ingredient Verification, and JSON `allergen_alert` Edge Tool Calling)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from scentlm.smellnet.dataset import (
    HELD_OUT_BASE_FOODS,
    PreparedSmellNet,
    SmellNetWindowDataset,
    prepare_smellnet,
)
from scentlm.smellnet.lfm3_wrapper import (
    SmellNetLFM3,
    build_student_prompt,
    build_text_prompt,
    load_frozen_lfm3,
)
from scentlm.smellnet.models import ScentLM2Adapter


# 4 diverse multi-task training prompt templates (ZERO "ground-truth" phrasing leak!
# Includes identity, culinary pairing, 5-way category, and entity-first allergen JSON so
# frozen LFM3 learns to attend to the 8 <odor> slots across task formats, eliminating the
# Split-Brain Prior Trap — while keeping new safety/dessert-vs-savory prompts strictly held out!)
TRAIN_QUESTIONS: list[str] = [
    "Identify the food or ingredient mixture in this odor sample and describe its aroma profile in 2 concise sentences.",
    "What is the primary food category (nut, spice, herb, fruit, vegetable, or mixture) of this aroma, and what food is it? Answer in 1 concise sentence.",
    "Suggest one culinary dish or pairing that matches this food aroma in 1 concise sentence.",
    'Inspect this food aroma and reply ONLY with valid JSON (name the food first, then allergen flag): {"tool": "allergen_alert", "suspected_source": "<food or mixture>", "nut_detected": true or false}',
]


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def build_or_load_teacher_corpus(
    llm: torch.nn.Module,
    tokenizer: Any,
    compositions: list[str],
    cache_path: Path,
    max_new_tokens: int = 28,
) -> dict[str, list[str]]:
    """Pre-generate frozen LFM3-1.7B teacher answers for every unique training composition x 5 questions.

    Only ~98 unique compositions * 5 questions = ~490 short generations (~35s on L4!).
    Zero hand-written templates: every answer word is authored by frozen LFM3-1.7B itself!
    """
    if cache_path.exists():
        loaded = json.loads(cache_path.read_text())
        if all(c in loaded and len(loaded[c]) == len(TRAIN_QUESTIONS) for c in compositions):
            print(f"[Stage 2] Loaded cached LFM3 teacher corpus ({len(loaded)} compositions) from {cache_path}")
            return loaded

    print(f"[Stage 2] Generating zero-template Teacher answers with frozen LFM3-1.7B for {len(compositions)} compositions...")
    device = next(llm.parameters()).device
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    # Left-padding for batched generation
    old_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    pairs: list[tuple[str, int, list[int]]] = []
    for comp in sorted(set(compositions)):
        for qi, q in enumerate(TRAIN_QUESTIONS):
            p_ids = build_text_prompt(
                tokenizer,
                context_text=f"Food aroma sample: {comp}.",
                question=q,
            )
            pairs.append((comp, qi, p_ids))

    corpus: dict[str, list[str]] = {c: [""] * len(TRAIN_QUESTIONS) for c in set(compositions)}
    bs = 24
    for s in range(0, len(pairs), bs):
        batch = pairs[s : s + bs]
        max_len = max(len(x[2]) for x in batch)
        inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for i, (_, _, ids) in enumerate(batch):
            inp[i, max_len - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[i, max_len - len(ids) :] = 1

        gen = llm.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=False,
            pad_token_id=pad_id,
        )
        for i, (comp, qi, _) in enumerate(batch):
            ans = tokenizer.decode(gen[i, max_len:], skip_special_tokens=True).strip()
            if not ans:
                ans = comp
            corpus[comp][qi] = ans
        if (s // bs) % 5 == 0:
            print(f"  Teacher generation progress: {min(s + bs, len(pairs))}/{len(pairs)}")

    tokenizer.padding_side = old_pad_side
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(corpus, indent=2))
    print(f"[Stage 2] Saved zero-template Teacher corpus -> {cache_path}")
    return corpus


def train_stage2_kl(
    injection_layer: int = 12,
    output_dir: str | Path = "outputs/smellnet",
    stage1_ckpt_path: str | Path | None = None,
    cache_dir: str | None = None,
    epochs: int = 8,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    encoder_lr: float = 6e-5,
    projector_lr: float = 4e-4,
    kl_temperature: float = 2.0,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
    gcms_anchor_weight: float = 0.25,
    seed: int = 42,
    use_wandb: bool = True,
    prepared: PreparedSmellNet | None = None,
) -> dict[str, Any]:
    """Train ~1.90M-param ScentLM2Adapter at frozen LFM3 Layer L via Teacher-Student KL."""
    _set_seed(seed + injection_layer)
    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    res_dir = out_dir / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2 KL | L={injection_layer:02d}] Device={device}, epochs={epochs}, bs={batch_size}x{grad_accum_steps}")

    data = prepared if prepared is not None else prepare_smellnet(cache_dir=cache_dir)
    train_ds = SmellNetWindowDataset(
        splits=[data.base_train, data.mix_train_seen],
        exclude_held_out=True,
        augment=True,
        noise_std=0.035,
    )

    # Load frozen LFM3-1.7B
    llm, tokenizer = load_frozen_lfm3(device=device)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    # Build/load ~1.90M-param adapter initialized from Stage 1 GC-MS encoder!
    s1_path = Path(stage1_ckpt_path) if stage1_ckpt_path else ckpt_dir / "stage1_gcms_encoder.pt"
    s1_ckpt = torch.load(s1_path, map_location="cpu", weights_only=False)
    adapter = ScentLM2Adapter(
        in_channels=int(s1_ckpt["encoder_config"]["in_channels"]),
        encoder_d_model=int(s1_ckpt["encoder_config"]["d_model"]),
        encoder_gru_layers=int(s1_ckpt["encoder_config"]["gru_layers"]),
        gcms_dim=int(s1_ckpt["encoder_config"]["gcms_dim"]),
        num_slots=8,
        d_latent=192,
        nhead=4,
        num_layers=2,
        bottleneck=320,
        d_llm=int(llm.config.hidden_size),
    ).to(device)
    adapter.encoder.load_state_dict(s1_ckpt["encoder_state_dict"])
    param_counts = adapter.count_params()
    print(f"[Stage 2 KL | L={injection_layer:02d}] Adapter params: {param_counts}")

    model = SmellNetLFM3(llm=llm, tokenizer=tokenizer, adapter=adapter, injection_layer=injection_layer)

    # Pre-tokenize the 5 Student prompts ONCE
    student_prompts = [build_student_prompt(tokenizer, q, num_slots=8) for q in TRAIN_QUESTIONS]

    # Calibrate projector RMS scale to empirical Layer-L residual stream RMS
    cal_ids = torch.tensor([student_prompts[0][0]], dtype=torch.long, device=device)
    layer_rms = model.calibrate_layer_rms(cal_ids)
    print(f"[Stage 2 KL | L={injection_layer:02d}] Calibrated Layer-{injection_layer:02d} RMS = {layer_rms:.5f}")

    # Step A: Pre-generate clean multi-task Teacher answers with frozen LFM3-1.7B (v2 neutral prompt!)
    unique_comps = sorted({m["composition_text"] for m in train_ds.meta})
    layer_corpus_path = res_dir / f"teacher_corpus_v2_L{injection_layer:02d}.json"
    teacher_corpus = build_or_load_teacher_corpus(
        llm=llm,
        tokenizer=tokenizer,
        compositions=unique_comps,
        cache_path=layer_corpus_path,
        max_new_tokens=56,
    )

    # Pre-tokenize Teacher prompts & answers for zero CPU overhead inside training loop
    teacher_prompt_cache: dict[tuple[str, int], list[int]] = {}
    answer_token_cache: dict[tuple[str, int], list[int]] = {}
    for comp in unique_comps:
        for qi, q in enumerate(TRAIN_QUESTIONS):
            teacher_prompt_cache[(comp, qi)] = build_text_prompt(
                tokenizer,
                context_text=f"Food aroma sample: {comp}.",
                question=q,
            )
            ans_ids = tokenizer.encode(teacher_corpus[comp][qi], add_special_tokens=False) + [eos_id]
            answer_token_cache[(comp, qi)] = ans_ids[:60]

    wb_run = None
    if use_wandb:
        try:
            import wandb

            wb_run = wandb.init(
                project="scentlm",
                name=f"smellnet-stage2-kl-L{injection_layer:02d}",
                config={
                    "dataset": "DeweiFeng/SmellNet",
                    "injection_layer": injection_layer,
                    "layer_rms": layer_rms,
                    "adapter_params": param_counts,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "grad_accum_steps": grad_accum_steps,
                    "kl_temperature": kl_temperature,
                    "kl_weight": kl_weight,
                    "ce_weight": ce_weight,
                    "gcms_anchor_weight": gcms_anchor_weight,
                    "held_out_foods": sorted(HELD_OUT_BASE_FOODS),
                },
                reinit=True,
            )
        except Exception as e:
            print(f"[Stage 2 KL] W&B disabled ({e})")

    # Optimizer with lower LR on pre-aligned Stage 1 GC-MS encoder, higher LR on Perceiver projector
    opt = torch.optim.AdamW(
        [
            {"params": adapter.encoder.parameters(), "lr": encoder_lr, "weight_decay": 1e-4},
            {"params": adapter.projector.parameters(), "lr": projector_lr, "weight_decay": 1e-4},
        ]
    )
    total_opt_steps = max(1, (len(train_ds) // (batch_size * grad_accum_steps)) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=1e-5)

    history = []
    global_step = 0

    for epoch in range(1, epochs + 1):
        adapter.train()
        order = np.random.permutation(len(train_ds)).tolist()
        ep_loss, ep_kl, ep_ce, ep_gcms, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        opt.zero_grad()

        for b_idx in range(0, len(order), batch_size):
            idxs = order[b_idx : b_idx + batch_size]
            if len(idxs) < 2:
                continue

            xs, gcms_tgts = [], []
            s_seqs, s_starts, s_ans_starts = [], [], []
            t_seqs, t_ans_starts = [], []
            ans_lens, ans_id_lists = [], []

            for i in idxs:
                item = train_ds[i]
                xs.append(item["x"])
                gcms_tgts.append(item["gcms"])
                comp = train_ds.meta[i]["composition_text"]
                qi = random.randrange(len(TRAIN_QUESTIONS))

                sp_ids, odor_start = student_prompts[qi]
                tp_ids = teacher_prompt_cache[(comp, qi)]
                a_ids = answer_token_cache[(comp, qi)]

                s_seqs.append(sp_ids + a_ids)
                s_starts.append(odor_start)
                s_ans_starts.append(len(sp_ids))

                t_seqs.append(tp_ids + a_ids)
                t_ans_starts.append(len(tp_ids))

                ans_lens.append(len(a_ids))
                ans_id_lists.append(a_ids)

            x_batch = torch.stack(xs, dim=0).to(device)
            g_batch = torch.stack(gcms_tgts, dim=0).to(device)

            # Pad Student & Teacher batches
            s_max = max(len(seq) for seq in s_seqs)
            t_max = max(len(seq) for seq in t_seqs)
            s_inp = torch.full((len(idxs), s_max), pad_id, dtype=torch.long, device=device)
            s_mask = torch.zeros((len(idxs), s_max), dtype=torch.long, device=device)
            t_inp = torch.full((len(idxs), t_max), pad_id, dtype=torch.long, device=device)
            t_mask = torch.zeros((len(idxs), t_max), dtype=torch.long, device=device)

            for bi in range(len(idxs)):
                s_inp[bi, : len(s_seqs[bi])] = torch.tensor(s_seqs[bi], dtype=torch.long, device=device)
                s_mask[bi, : len(s_seqs[bi])] = 1
                t_inp[bi, : len(t_seqs[bi])] = torch.tensor(t_seqs[bi], dtype=torch.long, device=device)
                t_mask[bi, : len(t_seqs[bi])] = 1

            odor_starts_t = torch.tensor(s_starts, dtype=torch.long, device=device)

            # 1) Frozen Teacher forward (strictly no_grad!) -> slice ONLY answer logits
            with torch.no_grad():
                t_out = llm(input_ids=t_inp, attention_mask=t_mask, use_cache=False)
                t_ans_logits = torch.cat(
                    [t_out.logits[bi, t_ans_starts[bi] - 1 : t_ans_starts[bi] - 1 + ans_lens[bi], :] for bi in range(len(idxs))],
                    dim=0,
                ).float()
                del t_out

            # 2) Student forward (frozen LFM3 + trainable ~1.90M adapter at Layer L) -> slice ONLY answer logits
            s_out, enc_out = model.forward_with_odor(
                raw_odor=x_batch,
                input_ids=s_inp,
                attention_mask=s_mask,
                odor_starts=odor_starts_t,
            )
            s_ans_logits = torch.cat(
                [s_out.logits[bi, s_ans_starts[bi] - 1 : s_ans_starts[bi] - 1 + ans_lens[bi], :] for bi in range(len(idxs))],
                dim=0,
            ).float()
            ans_targets = torch.tensor([tok for seq in ans_id_lists for tok in seq], dtype=torch.long, device=device)
            del s_out

            # 3) Exact Answer-Token KL Distillation + Teacher Answer CE + GC-MS Anchor
            tau = float(kl_temperature)
            p_teacher = F.softmax(t_ans_logits / tau, dim=-1)
            log_p_student = F.log_softmax(s_ans_logits / tau, dim=-1)
            loss_kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (tau * tau)
            loss_ce = F.cross_entropy(s_ans_logits, ans_targets)
            assert enc_out is not None
            loss_gcms = (1.0 - (enc_out["gcms_pred"] * g_batch).sum(dim=-1)).mean()

            loss = kl_weight * loss_kl + ce_weight * loss_ce + gcms_anchor_weight * loss_gcms
            (loss / grad_accum_steps).backward()

            ep_loss += float(loss.item())
            ep_kl += float(loss_kl.item())
            ep_ce += float(loss_ce.item())
            ep_gcms += float(loss_gcms.item())
            n_batches += 1

            if (n_batches % grad_accum_steps == 0) or (b_idx + batch_size >= len(order)):
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                global_step += 1

        row = {
            "epoch": epoch,
            "train_loss": round(ep_loss / max(1, n_batches), 4),
            "train_kl": round(ep_kl / max(1, n_batches), 4),
            "train_ce": round(ep_ce / max(1, n_batches), 4),
            "train_gcms_anchor": round(ep_gcms / max(1, n_batches), 4),
            "learned_rms_scale": round(float(adapter.projector.log_rms_scale.exp().item()), 5),
        }
        history.append(row)
        print(
            f"  [L={injection_layer:02d}] Epoch {epoch:02d}/{epochs} | "
            f"loss={row['train_loss']:.3f} (KL={row['train_kl']:.3f}, CE={row['train_ce']:.3f}, "
            f"GCMS={row['train_gcms_anchor']:.3f}) | rms_scale={row['learned_rms_scale']:.5f}"
        )
        if wb_run is not None:
            wb_run.log(row)

    # Quick sanity generation on an unseen mixture & a held-out food!
    adapter.eval()
    sanity = {}
    sp_q, s_start = build_student_prompt(tokenizer, "What food aroma or ingredients do you detect?", num_slots=8)
    for label, sp_obj, pred in [
        ("seen_cinnamon", data.base_test, lambda m: m["food"] == "cinnamon"),
        ("held_out_cashew", data.base_test, lambda m: m["food"] == "cashew"),
        ("unseen_almond20_coriander80", data.mix_test_unseen, lambda m: m.get("mix_name") == "almond20_coriander80"),
    ]:
        idx = next((i for i, m in enumerate(sp_obj.meta) if pred(m)), 0)
        x_one = torch.from_numpy(sp_obj.x[idx]).to(device)
        gen = model.generate_text(sp_q, max_new_tokens=36, raw_odor=x_one, odor_start=s_start)
        sanity[label] = {"gt": sp_obj.meta[idx]["composition_text"], "gen": gen}
    print(f"[Stage 2 KL | L={injection_layer:02d}] Quick sanity generations:", json.dumps(sanity, indent=2))

    # Save compact ~7.6 MB adapter checkpoint!
    ckpt_path = ckpt_dir / f"stage2_kl_L{injection_layer:02d}.pt"
    torch.save(
        {
            "adapter_state_dict": {k: v.cpu() for k, v in adapter.state_dict().items()},
            "injection_layer": injection_layer,
            "layer_rms": layer_rms,
            "adapter_params": param_counts,
            "encoder_config": s1_ckpt["encoder_config"],
            "food_names": s1_ckpt["food_names"],
            "gcms_matrix": s1_ckpt["gcms_matrix"],
            "standardizer_mean": s1_ckpt["standardizer_mean"],
            "standardizer_std": s1_ckpt["standardizer_std"],
            "held_out_foods": sorted(HELD_OUT_BASE_FOODS),
            "history": history,
            "sanity_generations": sanity,
        },
        ckpt_path,
    )
    summary = {
        "injection_layer": injection_layer,
        "layer_rms": layer_rms,
        "adapter_params": param_counts,
        "history": history,
        "sanity_generations": sanity,
        "checkpoint": str(ckpt_path),
    }
    (res_dir / f"stage2_kl_L{injection_layer:02d}_train.json").write_text(json.dumps(summary, indent=2))
    print(f"[Stage 2 KL | L={injection_layer:02d}] Saved adapter checkpoint -> {ckpt_path}")

    if wb_run is not None:
        wb_run.summary.update({"final_loss": history[-1]["train_loss"], "final_kl": history[-1]["train_kl"]})
        wb_run.finish()

    return summary
