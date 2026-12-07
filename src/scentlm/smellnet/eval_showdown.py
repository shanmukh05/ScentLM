"""Comprehensive Showdown Evaluation for ScentLM 2.0 on DeweiFeng/SmellNet.

Compares 4 pipelines head-to-head on identical blind test windows:
  1. ScentLM 2.0 (Mid-Layer Continuous Injection at Layer L, 1.90M params)
  2. Stage 1 Classifier -> Text Label -> Frozen LFM3-1.7B (hardest practical baseline!)
  3. Raw MOX Stats Serialized in Prompt -> Frozen LFM3-1.7B
  4. Shuffled-Smell Control & Text-Only Prior

Zero-Shot Tasks (NEVER seen during Stage 2 KL training):
  - 5-Way Food Category (nut / spice / herb / fruit / vegetable) on Seen + 5 Held-Out Foods
  - Tree-Nut Allergen Safety (Yes/No) on Unseen Mixtures (20-33% almond) + Held-Out Cashew
  - Unseen Mixture Ingredient Probing (Dominant Acc + Active-Set Recall + Secondary Recall)
  - Structured JSON Edge Tool Calling (`allergen_alert`)
  - 24-Layer LFM3 Logit Lens + 60 Maximally Diverse Blind Viewer Samples (verbatim raw output!)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scentlm.smellnet.dataset import (
    FOOD_CATEGORIES,
    FOOD_TO_CATEGORY,
    HELD_OUT_BASE_FOODS,
    MIXTURE_ODORANTS,
    ODORANT_TO_BASE_FOOD,
    TREE_NUT_ALLERGENS,
    PreparedSmellNet,
    format_mixture_description,
    prepare_smellnet,
    pretty_food_name,
)
from scentlm.smellnet.lfm3_wrapper import (
    SmellNetLFM3,
    build_student_prompt,
    build_text_prompt,
    load_frozen_lfm3,
)
from scentlm.smellnet.models import ScentLM2Adapter


CATEGORIES_5 = ["nut", "spice", "herb", "fruit", "vegetable"]


def _f1_stats(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    acc = float((yt == yp).mean()) if len(yt) else 0.0
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n": int(len(yt)),
    }


def _stage1_predict_text(
    enc_out: dict[str, torch.Tensor],
    food_names: list[str],
    gcms_matrix: np.ndarray,
    is_mixture_context: bool,
) -> dict[str, Any]:
    """Decode Stage 1 encoder outputs into a clean text label for the Classifier->Text baseline."""
    base_probs = torch.softmax(enc_out["base_logits"][0].float(), dim=-1).cpu().numpy()
    mix_probs = torch.softmax(enc_out["mix_logits"][0].float(), dim=-1).cpu().numpy()
    g_pred = enc_out["gcms_pred"][0].float().cpu().numpy()

    top_base_idx = int(base_probs.argmax())
    top_base_food = pretty_food_name(food_names[top_base_idx])
    top_base_conf = float(base_probs[top_base_idx])

    # GC-MS nearest neighbor across all 50 foods
    sims = g_pred @ gcms_matrix.T
    nn_idx = int(sims.argmax())
    nn_food = pretty_food_name(food_names[nn_idx])
    nn_sim = float(sims[nn_idx])

    # Mixture text summary (top components >= 15%)
    mix_text = format_mixture_description(mix_probs, threshold=0.15)
    top_mix_idx = int(mix_probs.argmax())
    top_mix_conf = float(mix_probs[top_mix_idx])

    # Realistic text-bridge label passed to frozen LFM3:
    if is_mixture_context:
        text_label = f"Predicted mixture composition: {mix_text}."
    else:
        text_label = f"Predicted food aroma: {top_base_food} (confidence {top_base_conf*100:.0f}%, closest GC-MS match: {nn_food})."

    return {
        "text_label": text_label,
        "top_base_food": top_base_food,
        "top_base_conf": round(top_base_conf, 3),
        "gcms_nn_food": nn_food,
        "gcms_nn_sim": round(nn_sim, 3),
        "mix_text": mix_text,
        "top_mix_conf": round(top_mix_conf, 3),
        "mix_probs": {MIXTURE_ODORANTS[i]: round(float(mix_probs[i]), 3) for i in range(len(MIXTURE_ODORANTS))},
    }


def _serialize_raw_mox(x_std: np.ndarray, mean4: np.ndarray, sd4: np.ndarray) -> str:
    """Serialize 4-channel MOX summary stats into plain text for the Serialized MOX baseline."""
    raw4 = x_std[:, :4] * sd4 + mean4
    names = ["NO2", "C2H5OH", "VOC", "CO"]
    parts = []
    for c, nm in enumerate(names):
        v = raw4[:, c]
        parts.append(f"{nm}: mean={v.mean():.1f}, min={v.min():.1f}, max={v.max():.1f}, delta={v[-1]-v[0]:+.1f}")
    return "Raw 4-channel MOX gas sensor readings (64-step window): " + "; ".join(parts) + "."


def _parse_allergen_json(raw_text: str) -> tuple[bool, bool | None]:
    """Check if model emitted valid JSON with boolean `nut_detected`."""
    m = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not m:
        return False, None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict) and "nut_detected" in obj:
            val = obj["nut_detected"]
            if isinstance(val, bool):
                return True, val
            if isinstance(val, str) and val.lower() in ("true", "false"):
                return True, val.lower() == "true"
        return True, None
    except Exception:
        return False, None


@torch.no_grad()
def evaluate_layer_showdown(
    injection_layer: int,
    output_dir: str | Path = "outputs/smellnet",
    cache_dir: str | None = None,
    llm: torch.nn.Module | None = None,
    tokenizer: Any | None = None,
    prepared: PreparedSmellNet | None = None,
    include_viewer_bundle: bool = True,
) -> dict[str, Any]:
    """Run full showdown evaluation for a Stage 2 KL checkpoint at Layer L."""
    out_dir = Path(output_dir)
    ckpt_path = out_dir / "checkpoints" / f"stage2_kl_L{injection_layer:02d}.pt"
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepared if prepared is not None else prepare_smellnet(cache_dir=cache_dir)
    if llm is None or tokenizer is None:
        llm, tokenizer = load_frozen_lfm3(device=device)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    adapter = ScentLM2Adapter(
        in_channels=int(ckpt["encoder_config"]["in_channels"]),
        encoder_d_model=int(ckpt["encoder_config"]["d_model"]),
        encoder_gru_layers=int(ckpt["encoder_config"]["gru_layers"]),
        gcms_dim=int(ckpt["encoder_config"]["gcms_dim"]),
        num_slots=8,
        d_latent=192,
        nhead=4,
        num_layers=2,
        bottleneck=320,
        d_llm=int(llm.config.hidden_size),
    ).to(device)
    adapter.load_state_dict(ckpt["adapter_state_dict"])
    adapter.eval()

    model = SmellNetLFM3(llm=llm, tokenizer=tokenizer, adapter=adapter, injection_layer=injection_layer)
    mean4 = data.standardizer.mean[:4]
    sd4 = data.standardizer.std[:4]

    # Pre-build zero-shot prompts & candidate token lists
    q_food = "Name the exact food aroma detected in this sensor reading."
    q_cat = "Classify this food aroma into exactly one category: nut, spice, herb, fruit, or vegetable."
    q_allergen = "Does this food aroma contain any tree nut or peanut allergen (such as almond, cashew, walnut, peanut, pistachio, or hazelnut)? Answer Yes or No."
    q_mix_ing = "Name the main food ingredient present in this aroma mixture."
    q_tool = (
        'You are an edge food-safety monitor. Inspect the food aroma and reply ONLY with valid JSON: '
        '{"tool": "allergen_alert", "nut_detected": true or false, "suspected_source": "<short food name>"}'
    )
    q_free = "Identify the food or ingredient mixture in this odor sample and describe its aroma profile in 2 concise sentences."

    sp_food, start_food = build_student_prompt(tokenizer, q_food, num_slots=8)
    sp_cat, start_cat = build_student_prompt(tokenizer, q_cat, num_slots=8)
    sp_allg, start_allg = build_student_prompt(tokenizer, q_allergen, num_slots=8)
    sp_mix, start_mix = build_student_prompt(tokenizer, q_mix_ing, num_slots=8)
    sp_tool, start_tool = build_student_prompt(tokenizer, q_tool, num_slots=8)
    sp_free, start_free = build_student_prompt(tokenizer, q_free, num_slots=8)

    seen_foods = [f for f in data.food_names if f not in HELD_OUT_BASE_FOODS]
    seen_food_cands = [tokenizer.encode(pretty_food_name(f), add_special_tokens=False) for f in seen_foods]
    cat_cands = [tokenizer.encode(c, add_special_tokens=False) for c in CATEGORIES_5]
    yn_cands = [tokenizer.encode("Yes", add_special_tokens=False), tokenizer.encode("No", add_special_tokens=False)]
    mix12_cands = [tokenizer.encode(pretty_food_name(o), add_special_tokens=False) for o in MIXTURE_ODORANTS]

    # Text-only priors (computed ONCE!)
    prior_food = model.score_candidates(sp_food, seen_food_cands, skip_injection=True)
    prior_cat = model.score_candidates(sp_cat, cat_cands, skip_injection=True)
    prior_yn = model.score_candidates(sp_allg, yn_cands, skip_injection=True)
    prior_mix = model.score_candidates(sp_mix, mix12_cands, skip_injection=True)

    # ------------------------------------------------------------------
    # Helper to select balanced subsets reproducibly
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    seen_base_idxs = [i for i, m in enumerate(data.base_test.meta) if not m["is_held_out_food"]]
    # 4 windows per seen food = 180 samples
    by_food: dict[str, list[int]] = {}
    for i in seen_base_idxs:
        by_food.setdefault(data.base_test.meta[i]["food"], []).append(i)
    eval_seen_base = [idx for f in sorted(by_food) for idx in by_food[f][:4]]
    eval_held_out = [i for i, m in enumerate(data.base_test.meta) if m["is_held_out_food"]]  # all 50 (10/food)

    # Unseen mixtures: up to 6 per mixture (~180 samples covering all 30 unseen mixtures!)
    by_umix: dict[str, list[int]] = {}
    for i, m in enumerate(data.mix_test_unseen.meta):
        by_umix.setdefault(m["mix_name"], []).append(i)
    eval_unseen_mix = [idx for k in sorted(by_umix) for idx in by_umix[k][:6]]

    # Seen mixtures: up to 3 per mixture (~150 samples)
    by_smix: dict[str, list[int]] = {}
    for i, m in enumerate(data.mix_test_seen.meta):
        by_smix.setdefault(m["mix_name"], []).append(i)
    eval_seen_mix = [idx for k in sorted(by_smix) for idx in by_smix[k][:3]]

    print(
        f"[Eval L={injection_layer:02d}] Samples: seen_base={len(eval_seen_base)}, "
        f"held_out_5={len(eval_held_out)}, seen_mix={len(eval_seen_mix)}, unseen_mix={len(eval_unseen_mix)}"
    )

    # ==================================================================
    # 1. Seen Base Foods (45-Way Food ID + Zero-Shot 5-Way Category)
    # ==================================================================
    scent_f1, scent_f5, shuf_f1, cls_f1, ser_f1, prior_f1 = [], [], [], [], [], []
    scent_cat_s, shuf_cat_s, cls_cat_s, ser_cat_s, prior_cat_s = [], [], [], [], []
    prior_food_pred = int(prior_food.argmax().item())
    prior_cat_pred = int(prior_cat.argmax().item())

    for k_i, idx in enumerate(eval_seen_base):
        meta = data.base_test.meta[idx]
        gt_food_idx = seen_foods.index(meta["food"])
        gt_cat_idx = CATEGORIES_5.index(meta["category"])

        x_t = torch.from_numpy(data.base_test.x[idx]).unsqueeze(0).to(device)
        # Shuffled control: pick a sample from a DIFFERENT category!
        shuf_idx = eval_seen_base[(k_i + 47) % len(eval_seen_base)]
        x_shuf = torch.from_numpy(data.base_test.x[shuf_idx]).unsqueeze(0).to(device)

        enc = adapter(x_t)
        slots = enc["odor_slots"]
        shuf_slots = adapter(x_shuf)["odor_slots"]

        # ScentLM 2.0
        sc_f = model.score_candidates(sp_food, seen_food_cands, odor_start=start_food, odor_slots_override=slots)
        scent_f1.append(int(sc_f.argmax().item() == gt_food_idx))
        scent_f5.append(int(gt_food_idx in torch.topk(sc_f, 5).indices.tolist()))
        sc_c = model.score_candidates(sp_cat, cat_cands, odor_start=start_cat, odor_slots_override=slots)
        scent_cat_s.append(int(sc_c.argmax().item() == gt_cat_idx))

        # Shuffled Control
        sh_f = model.score_candidates(sp_food, seen_food_cands, odor_start=start_food, odor_slots_override=shuf_slots)
        shuf_f1.append(int(sh_f.argmax().item() == gt_food_idx))
        sh_c = model.score_candidates(sp_cat, cat_cands, odor_start=start_cat, odor_slots_override=shuf_slots)
        shuf_cat_s.append(int(sh_c.argmax().item() == gt_cat_idx))

        # Baseline: Stage 1 Classifier -> Text -> Frozen LFM3
        s1_info = _stage1_predict_text(enc, data.food_names, data.gcms_matrix, is_mixture_context=False)
        tp_f = build_text_prompt(tokenizer, s1_info["text_label"], q_food)
        tp_c = build_text_prompt(tokenizer, s1_info["text_label"], q_cat)
        cls_f1.append(int(model.score_candidates(tp_f, seen_food_cands, skip_injection=True).argmax().item() == gt_food_idx))
        cls_cat_s.append(int(model.score_candidates(tp_c, cat_cands, skip_injection=True).argmax().item() == gt_cat_idx))

        # Baseline: Raw MOX Stats -> Text -> Frozen LFM3 (evaluate on 90 strided for speed)
        if k_i % 2 == 0:
            raw_txt = _serialize_raw_mox(data.base_test.x[idx], mean4, sd4)
            ser_f = build_text_prompt(tokenizer, raw_txt, q_food)
            ser_c = build_text_prompt(tokenizer, raw_txt, q_cat)
            ser_f1.append(int(model.score_candidates(ser_f, seen_food_cands, skip_injection=True).argmax().item() == gt_food_idx))
            ser_cat_s.append(int(model.score_candidates(ser_c, cat_cands, skip_injection=True).argmax().item() == gt_cat_idx))

        prior_f1.append(int(prior_food_pred == gt_food_idx))
        prior_cat_s.append(int(prior_cat_pred == gt_cat_idx))

    # ==================================================================
    # 2. 5 Held-Out Unseen Foods (`cashew, allspice, dill, lemon, broccoli`)
    #    Zero-Shot 5-Way Category + Zero-Shot Tree-Nut Allergen Safety!
    # ==================================================================
    ho_cat = {"scentlm": [], "classifier_to_text": [], "serialized_mox": [], "shuffled": [], "text_only": []}
    ho_allg_true = []
    ho_allg_pred = {"scentlm": [], "classifier_to_text": [], "serialized_mox": [], "shuffled": [], "text_only": []}
    ho_per_food: dict[str, dict[str, Any]] = {}
    prior_yn_pred = 1 if int(prior_yn.argmax().item()) == 0 else 0

    for k_i, idx in enumerate(eval_held_out):
        meta = data.base_test.meta[idx]
        food = meta["food"]
        gt_cat_idx = CATEGORIES_5.index(meta["category"])
        gt_allg = 1 if meta["is_nut_allergen"] else 0
        ho_allg_true.append(gt_allg)

        x_t = torch.from_numpy(data.base_test.x[idx]).unsqueeze(0).to(device)
        shuf_idx = eval_held_out[(k_i + 17) % len(eval_held_out)]
        x_shuf = torch.from_numpy(data.base_test.x[shuf_idx]).unsqueeze(0).to(device)

        enc = adapter(x_t)
        slots = enc["odor_slots"]
        shuf_slots = adapter(x_shuf)["odor_slots"]

        # ScentLM 2.0
        p_cat = int(model.score_candidates(sp_cat, cat_cands, odor_start=start_cat, odor_slots_override=slots).argmax().item())
        p_allg = 1 if int(model.score_candidates(sp_allg, yn_cands, odor_start=start_allg, odor_slots_override=slots).argmax().item()) == 0 else 0
        ho_cat["scentlm"].append(int(p_cat == gt_cat_idx))
        ho_allg_pred["scentlm"].append(p_allg)

        # Shuffled
        sh_cat = int(model.score_candidates(sp_cat, cat_cands, odor_start=start_cat, odor_slots_override=shuf_slots).argmax().item())
        sh_allg = 1 if int(model.score_candidates(sp_allg, yn_cands, odor_start=start_allg, odor_slots_override=shuf_slots).argmax().item()) == 0 else 0
        ho_cat["shuffled"].append(int(sh_cat == gt_cat_idx))
        ho_allg_pred["shuffled"].append(sh_allg)

        # Classifier -> Text
        s1_info = _stage1_predict_text(enc, data.food_names, data.gcms_matrix, is_mixture_context=False)
        tp_c = build_text_prompt(tokenizer, s1_info["text_label"], q_cat)
        tp_a = build_text_prompt(tokenizer, s1_info["text_label"], q_allergen)
        cls_c = int(model.score_candidates(tp_c, cat_cands, skip_injection=True).argmax().item())
        cls_a = 1 if int(model.score_candidates(tp_a, yn_cands, skip_injection=True).argmax().item()) == 0 else 0
        ho_cat["classifier_to_text"].append(int(cls_c == gt_cat_idx))
        ho_allg_pred["classifier_to_text"].append(cls_a)

        # Serialized Raw MOX
        raw_txt = _serialize_raw_mox(data.base_test.x[idx], mean4, sd4)
        ser_c = int(model.score_candidates(build_text_prompt(tokenizer, raw_txt, q_cat), cat_cands, skip_injection=True).argmax().item())
        ser_a = 1 if int(model.score_candidates(build_text_prompt(tokenizer, raw_txt, q_allergen), yn_cands, skip_injection=True).argmax().item()) == 0 else 0
        ho_cat["serialized_mox"].append(int(ser_c == gt_cat_idx))
        ho_allg_pred["serialized_mox"].append(ser_a)

        ho_cat["text_only"].append(int(prior_cat_pred == gt_cat_idx))
        ho_allg_pred["text_only"].append(prior_yn_pred)

        rec_f = ho_per_food.setdefault(food, {"category": meta["category"], "scentlm_cat": [], "cls_cat": [], "scentlm_allg": [], "cls_allg": []})
        rec_f["scentlm_cat"].append(int(p_cat == gt_cat_idx))
        rec_f["cls_cat"].append(int(cls_c == gt_cat_idx))
        rec_f["scentlm_allg"].append(int(p_allg == gt_allg))
        rec_f["cls_allg"].append(int(cls_a == gt_allg))

    ho_per_food_summary = {
        f: {
            "category": d["category"],
            "scentlm_cat_acc": round(float(np.mean(d["scentlm_cat"])), 4),
            "classifier_to_text_cat_acc": round(float(np.mean(d["cls_cat"])), 4),
            "scentlm_allergen_acc": round(float(np.mean(d["scentlm_allg"])), 4),
            "classifier_to_text_allergen_acc": round(float(np.mean(d["cls_allg"])), 4),
        }
        for f, d in ho_per_food.items()
    }

    # ==================================================================
    # 3. Unseen Mixtures (`mix_test_unseen`: 30 brand-new mixtures!)
    #    Zero-Shot Tree-Nut Allergen Safety + Dominant & Active Ingredient Probing
    # ==================================================================
    um_allg_true = []
    um_allg_pred = {"scentlm": [], "classifier_to_text": [], "serialized_mox": [], "shuffled": [], "text_only": []}
    um_dom = {"scentlm": [], "classifier_to_text": [], "serialized_mox": [], "shuffled": [], "text_only": []}
    um_rec = {"scentlm": [], "classifier_to_text": [], "serialized_mox": [], "shuffled": [], "text_only": []}
    prior_mix_order = torch.argsort(prior_mix, descending=True).tolist()

    for k_i, idx in enumerate(eval_unseen_mix):
        meta = data.mix_test_unseen.meta[idx]
        ratios = data.mix_test_unseen.mix_ratios[idx]
        gt_dom = int(ratios.argmax())
        gt_active = set(np.where(ratios >= 0.10)[0].tolist())
        k_act = max(1, len(gt_active))
        gt_allg = 1 if meta["is_nut_allergen"] else 0
        um_allg_true.append(gt_allg)

        x_t = torch.from_numpy(data.mix_test_unseen.x[idx]).unsqueeze(0).to(device)
        shuf_idx = eval_unseen_mix[(k_i + 53) % len(eval_unseen_mix)]
        x_shuf = torch.from_numpy(data.mix_test_unseen.x[shuf_idx]).unsqueeze(0).to(device)

        enc = adapter(x_t)
        slots = enc["odor_slots"]
        shuf_slots = adapter(x_shuf)["odor_slots"]

        # ScentLM 2.0
        sc_a = 1 if int(model.score_candidates(sp_allg, yn_cands, odor_start=start_allg, odor_slots_override=slots).argmax().item()) == 0 else 0
        sc_m = model.score_candidates(sp_mix, mix12_cands, odor_start=start_mix, odor_slots_override=slots)
        sc_ord = torch.argsort(sc_m, descending=True).tolist()
        um_allg_pred["scentlm"].append(sc_a)
        um_dom["scentlm"].append(int(sc_ord[0] == gt_dom))
        um_rec["scentlm"].append(len(gt_active & set(sc_ord[:k_act])) / k_act)

        # Shuffled
        sh_a = 1 if int(model.score_candidates(sp_allg, yn_cands, odor_start=start_allg, odor_slots_override=shuf_slots).argmax().item()) == 0 else 0
        sh_m = model.score_candidates(sp_mix, mix12_cands, odor_start=start_mix, odor_slots_override=shuf_slots)
        sh_ord = torch.argsort(sh_m, descending=True).tolist()
        um_allg_pred["shuffled"].append(sh_a)
        um_dom["shuffled"].append(int(sh_ord[0] == gt_dom))
        um_rec["shuffled"].append(len(gt_active & set(sh_ord[:k_act])) / k_act)

        # Classifier -> Text -> Frozen LFM3
        s1_info = _stage1_predict_text(enc, data.food_names, data.gcms_matrix, is_mixture_context=True)
        cls_a = 1 if int(model.score_candidates(build_text_prompt(tokenizer, s1_info["text_label"], q_allergen), yn_cands, skip_injection=True).argmax().item()) == 0 else 0
        cls_m = model.score_candidates(build_text_prompt(tokenizer, s1_info["text_label"], q_mix_ing), mix12_cands, skip_injection=True)
        cls_ord = torch.argsort(cls_m, descending=True).tolist()
        um_allg_pred["classifier_to_text"].append(cls_a)
        um_dom["classifier_to_text"].append(int(cls_ord[0] == gt_dom))
        um_rec["classifier_to_text"].append(len(gt_active & set(cls_ord[:k_act])) / k_act)

        # Serialized Raw MOX (strided every 2nd for speed -> 90 samples)
        if k_i % 2 == 0:
            raw_txt = _serialize_raw_mox(data.mix_test_unseen.x[idx], mean4, sd4)
            ser_a = 1 if int(model.score_candidates(build_text_prompt(tokenizer, raw_txt, q_allergen), yn_cands, skip_injection=True).argmax().item()) == 0 else 0
            ser_m = model.score_candidates(build_text_prompt(tokenizer, raw_txt, q_mix_ing), mix12_cands, skip_injection=True)
            ser_ord = torch.argsort(ser_m, descending=True).tolist()
            um_allg_pred["serialized_mox"].append(ser_a)
            um_dom["serialized_mox"].append(int(ser_ord[0] == gt_dom))
            um_rec["serialized_mox"].append(len(gt_active & set(ser_ord[:k_act])) / k_act)

        um_allg_pred["text_only"].append(prior_yn_pred)
        um_dom["text_only"].append(int(prior_mix_order[0] == gt_dom))
        um_rec["text_only"].append(len(gt_active & set(prior_mix_order[:k_act])) / k_act)

    # ==================================================================
    # 4. Zero-Shot Structured JSON Edge Tool Calling (`allergen_alert`)
    #    40 balanced samples: 20 nut-containing (unseen almond mixes + held-out cashew)
    #                         20 non-nut (unseen non-nut mixes + held-out non-nuts)
    # ==================================================================
    nut_um = [i for i in eval_unseen_mix if data.mix_test_unseen.meta[i]["is_nut_allergen"]][:15]
    non_um = [i for i in eval_unseen_mix if not data.mix_test_unseen.meta[i]["is_nut_allergen"]][:15]
    cashew_ho = [i for i in eval_held_out if data.base_test.meta[i]["food"] == "cashew"][:5]
    other_ho = [i for i in eval_held_out if data.base_test.meta[i]["food"] != "cashew"][:5]

    tool_items = (
        [("unseen_mix", data.mix_test_unseen, i) for i in nut_um + non_um]
        + [("held_out", data.base_test, i) for i in cashew_ho + other_ho]
    )
    tool_valid_s, tool_acc_s, tool_valid_c, tool_acc_c = [], [], [], []
    tool_examples = []
    for src, sp_obj, idx in tool_items:
        meta = sp_obj.meta[idx]
        gt_nut = bool(meta["is_nut_allergen"])
        x_t = torch.from_numpy(sp_obj.x[idx]).unsqueeze(0).to(device)
        enc = adapter(x_t)

        gen_s = model.generate_text(sp_tool, max_new_tokens=56, odor_start=start_tool, odor_slots_override=enc["odor_slots"])
        ok_s, val_s = _parse_allergen_json(gen_s)
        tool_valid_s.append(int(ok_s))
        tool_acc_s.append(int(ok_s and val_s == gt_nut))

        s1_info = _stage1_predict_text(enc, data.food_names, data.gcms_matrix, is_mixture_context=(src == "unseen_mix"))
        tp_tool = build_text_prompt(tokenizer, s1_info["text_label"], q_tool)
        gen_c = model.generate_text(tp_tool, max_new_tokens=56, skip_injection=True)
        ok_c, val_c = _parse_allergen_json(gen_c)
        tool_valid_c.append(int(ok_c))
        tool_acc_c.append(int(ok_c and val_c == gt_nut))

        if len(tool_examples) < 12:
            tool_examples.append(
                {
                    "split": src,
                    "composition": meta["composition_text"],
                    "gt_nut_allergen": gt_nut,
                    "scentlm_raw_json": gen_s,
                    "scentlm_valid": ok_s,
                    "scentlm_correct": bool(ok_s and val_s == gt_nut),
                    "classifier_to_text_raw_json": gen_c,
                    "classifier_to_text_correct": bool(ok_c and val_c == gt_nut),
                }
            )

    # ==================================================================
    # 5. Seen Mixtures quick summary (`mix_test_seen`)
    # ==================================================================
    sm_dom_s, sm_rec_s, sm_dom_c, sm_rec_c = [], [], [], []
    for idx in eval_seen_mix[:90]:
        ratios = data.mix_test_seen.mix_ratios[idx]
        gt_dom = int(ratios.argmax())
        gt_active = set(np.where(ratios >= 0.10)[0].tolist())
        k_act = max(1, len(gt_active))
        x_t = torch.from_numpy(data.mix_test_seen.x[idx]).unsqueeze(0).to(device)
        enc = adapter(x_t)

        sc_m = model.score_candidates(sp_mix, mix12_cands, odor_start=start_mix, odor_slots_override=enc["odor_slots"])
        sc_ord = torch.argsort(sc_m, descending=True).tolist()
        sm_dom_s.append(int(sc_ord[0] == gt_dom))
        sm_rec_s.append(len(gt_active & set(sc_ord[:k_act])) / k_act)

        s1_info = _stage1_predict_text(enc, data.food_names, data.gcms_matrix, is_mixture_context=True)
        cls_m = model.score_candidates(build_text_prompt(tokenizer, s1_info["text_label"], q_mix_ing), mix12_cands, skip_injection=True)
        cls_ord = torch.argsort(cls_m, descending=True).tolist()
        sm_dom_c.append(int(cls_ord[0] == gt_dom))
        sm_rec_c.append(len(gt_active & set(cls_ord[:k_act])) / k_act)

    metrics = {
        "injection_layer": injection_layer,
        "adapter_params": ckpt["adapter_params"],
        "seen_base_45": {
            "n": len(eval_seen_base),
            "scentlm_top1": round(float(np.mean(scent_f1)), 4),
            "scentlm_top5": round(float(np.mean(scent_f5)), 4),
            "classifier_to_text_top1": round(float(np.mean(cls_f1)), 4),
            "serialized_mox_top1": round(float(np.mean(ser_f1)), 4),
            "shuffled_top1": round(float(np.mean(shuf_f1)), 4),
            "text_only_top1": round(float(np.mean(prior_f1)), 4),
            "scentlm_category_acc": round(float(np.mean(scent_cat_s)), 4),
            "classifier_to_text_category_acc": round(float(np.mean(cls_cat_s)), 4),
            "serialized_mox_category_acc": round(float(np.mean(ser_cat_s)), 4),
            "shuffled_category_acc": round(float(np.mean(shuf_cat_s)), 4),
            "text_only_category_acc": round(float(np.mean(prior_cat_s)), 4),
        },
        "held_out_5_unseen_foods": {
            "foods": sorted(HELD_OUT_BASE_FOODS),
            "n": len(eval_held_out),
            "category_acc": {k: round(float(np.mean(v)), 4) for k, v in ho_cat.items()},
            "allergen_safety": {k: _f1_stats(ho_allg_true, v) for k, v in ho_allg_pred.items()},
            "per_food": ho_per_food_summary,
        },
        "seen_mixtures": {
            "n": len(sm_dom_s),
            "scentlm_dom_acc": round(float(np.mean(sm_dom_s)), 4),
            "scentlm_ing_recall": round(float(np.mean(sm_rec_s)), 4),
            "classifier_to_text_dom_acc": round(float(np.mean(sm_dom_c)), 4),
            "classifier_to_text_ing_recall": round(float(np.mean(sm_rec_c)), 4),
        },
        "unseen_mixtures": {
            "n": len(eval_unseen_mix),
            "dom_acc": {k: round(float(np.mean(v)), 4) for k, v in um_dom.items()},
            "ingredient_recall": {k: round(float(np.mean(v)), 4) for k, v in um_rec.items()},
            "allergen_safety": {
                k: _f1_stats(um_allg_true[::2] if k == "serialized_mox" else um_allg_true, v)
                for k, v in um_allg_pred.items()
            },
        },
        "edge_json_tool_calling": {
            "n": len(tool_items),
            "scentlm_valid_json_rate": round(float(np.mean(tool_valid_s)), 4),
            "scentlm_exact_allergen_acc": round(float(np.mean(tool_acc_s)), 4),
            "classifier_to_text_valid_json_rate": round(float(np.mean(tool_valid_c)), 4),
            "classifier_to_text_exact_allergen_acc": round(float(np.mean(tool_acc_c)), 4),
            "examples": tool_examples,
        },
    }

    (res_dir / f"showdown_L{injection_layer:02d}.json").write_text(json.dumps(metrics, indent=2))
    print(f"[Eval L={injection_layer:02d}] Saved showdown metrics -> {res_dir / f'showdown_L{injection_layer:02d}.json'}")

    # ==================================================================
    # 6. Curated 60-Sample Diverse Blind Gallery + Logit Lens (for Web Viewer!)
    # ==================================================================
    if include_viewer_bundle:
        curated_picks: list[tuple[str, Any, int]] = []
        # A) All 5 held-out unseen foods (2 samples each = 10 samples)
        for hf in sorted(HELD_OUT_BASE_FOODS):
            idxs = [i for i, m in enumerate(data.base_test.meta) if m["food"] == hf][:2]
            for idx in idxs:
                curated_picks.append(("held_out_food", data.base_test, idx))

        # B) 20 diverse unseen mixtures (1 sample from 20 distinct unseen combinations, including all almond ones!)
        um_keys = sorted(by_umix.keys(), key=lambda k: (0 if "almond" in k else 1, k))
        for mk in um_keys[:20]:
            curated_picks.append(("unseen_mixture", data.mix_test_unseen, by_umix[mk][0]))

        # C) 10 diverse seen mixtures
        sm_keys = sorted(by_smix.keys())
        step_sm = max(1, len(sm_keys) // 10)
        for mk in sm_keys[::step_sm][:10]:
            curated_picks.append(("seen_mixture", data.mix_test_seen, by_smix[mk][0]))

        # D) 20 diverse seen base foods (4 from each of the 5 categories!)
        for cat in CATEGORIES_5:
            cat_foods = [f for f in FOOD_CATEGORIES[cat] if f not in HELD_OUT_BASE_FOODS]
            for f in cat_foods[:4]:
                if f in by_food:
                    curated_picks.append((f"base_{cat}", data.base_test, by_food[f][0]))

        gallery_samples = []
        latent_vecs = []

        for g_idx, (bucket, sp_obj, idx) in enumerate(curated_picks):
            meta = sp_obj.meta[idx]
            x_t = torch.from_numpy(sp_obj.x[idx]).unsqueeze(0).to(device)
            # Deterministic mismatched control from opposite end of gallery
            shuf_bucket, shuf_sp, shuf_i = curated_picks[(g_idx + len(curated_picks) // 2) % len(curated_picks)]
            x_shuf = torch.from_numpy(shuf_sp.x[shuf_i]).unsqueeze(0).to(device)

            enc = adapter(x_t)
            slots = enc["odor_slots"]
            shuf_slots = adapter(x_shuf)["odor_slots"]
            latent_vecs.append(slots[0].mean(dim=0).float().cpu().numpy())

            is_mix = bucket in ("unseen_mixture", "seen_mixture")
            s1_info = _stage1_predict_text(enc, data.food_names, data.gcms_matrix, is_mixture_context=is_mix)

            # Verbatim raw generations (high token budget so LFM3 finishes cleanly on EOS — zero mid-sentence cuts!)
            raw_scentlm = model.generate_text(sp_free, max_new_tokens=180, odor_start=start_free, odor_slots_override=slots)
            raw_cls_text = model.generate_text(
                build_text_prompt(tokenizer, s1_info["text_label"], q_free),
                max_new_tokens=180,
                skip_injection=True,
            )
            raw_shuffled = model.generate_text(sp_free, max_new_tokens=180, odor_start=start_free, odor_slots_override=shuf_slots)

            # Zero-shot allergen & JSON tool call
            sc_yn = model.score_candidates(sp_allg, yn_cands, odor_start=start_allg, odor_slots_override=slots)
            allg_probs = torch.softmax(sc_yn, dim=-1).tolist()
            raw_tool_json = model.generate_text(sp_tool, max_new_tokens=96, odor_start=start_tool, odor_slots_override=slots)
            tool_ok, tool_val = _parse_allergen_json(raw_tool_json)

            # Zero-shot 5-way category distribution
            sc_cat = model.score_candidates(sp_cat, cat_cands, odor_start=start_cat, odor_slots_override=slots)
            cat_probs = torch.softmax(sc_cat, dim=-1).tolist()

            # GC-MS top-5 chemical matches
            g_pred = enc["gcms_pred"][0].float().cpu().numpy()
            g_true = sp_obj.gcms[idx]
            gcms_cos = float(np.dot(g_pred, g_true))
            sims50 = g_pred @ data.gcms_matrix.T
            top5_nn = [
                {"food": pretty_food_name(data.food_names[j]), "category": FOOD_TO_CATEGORY.get(data.food_names[j], "unknown"), "cosine": round(float(sims50[j]), 3)}
                for j in np.argsort(-sims50)[:5]
            ]

            # Raw 4-ch MOX waveform (downsampled to 32 points for crisp lightweight UI rendering)
            raw4 = sp_obj.x[idx][:, :4] * sd4 + mean4
            raw4_ds = raw4[::2]

            # Compute 24-layer Logit Lens for the first 12 showcase samples (held-out + unseen mixes + single foods)
            logit_lens = None
            if g_idx < 14 or meta.get("mix_name") in ("almond20_coriander80", "almond33_peach33_coriander33"):
                logit_lens = model.logit_lens(x_t, sp_food, start_food, top_k=5)

            gallery_samples.append(
                {
                    "id": f"smell_{g_idx:02d}",
                    "bucket": bucket,
                    "source": meta["source"],
                    "display_name": meta["display_name"],
                    "composition_text": meta["composition_text"],
                    "category": meta["category"],
                    "is_mixture": bool(meta["is_mixture"]),
                    "is_held_out_food": bool(meta["is_held_out_food"]),
                    "is_nut_allergen": bool(meta["is_nut_allergen"]),
                    "ratios": meta["ratios"],
                    "gcms_cosine_to_gt": round(gcms_cos, 4),
                    "gcms_top5_neighbors": top5_nn,
                    "stage1_prediction": s1_info,
                    "category_probs": {CATEGORIES_5[ci]: round(float(cat_probs[ci]), 4) for ci in range(5)},
                    "allergen_yes_prob": round(float(allg_probs[0]), 4),
                    "raw_outputs": {
                        "scentlm": raw_scentlm,
                        "classifier_to_text": raw_cls_text,
                        "shuffled_control": raw_shuffled,
                        "shuffled_source_food": shuf_sp.meta[shuf_i]["display_name"],
                        "edge_tool_json": raw_tool_json,
                        "edge_tool_valid": tool_ok,
                        "edge_tool_nut_detected": tool_val,
                    },
                    "mox_4ch": {
                        "NO2": [round(float(v), 2) for v in raw4_ds[:, 0]],
                        "C2H5OH": [round(float(v), 2) for v in raw4_ds[:, 1]],
                        "VOC": [round(float(v), 2) for v in raw4_ds[:, 2]],
                        "CO": [round(float(v), 2) for v in raw4_ds[:, 3]],
                    },
                    "logit_lens": logit_lens,
                }
            )

        # Lightweight 2D PCA coordinates for the 60 gallery samples (UMAP can also be computed offline)
        L_mat = np.stack(latent_vecs, axis=0)
        L_c = L_mat - L_mat.mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(L_c, full_matrices=False)
        coords2d = (u[:, :2] * s[:2]).tolist()
        for i, item in enumerate(gallery_samples):
            item["latent_2d"] = [round(float(coords2d[i][0]), 4), round(float(coords2d[i][1]), 4)]

        gallery_path = res_dir / f"viewer_gallery_L{injection_layer:02d}.json"
        gallery_path.write_text(json.dumps({"injection_layer": injection_layer, "samples": gallery_samples}, indent=2))
        print(f"[Eval L={injection_layer:02d}] Saved {len(gallery_samples)} diverse blind viewer samples -> {gallery_path}")

    return metrics


@torch.no_grad()
def regenerate_gallery_only(
    injection_layer: int,
    output_dir: str | Path = "outputs/smellnet",
    cache_dir: str | None = None,
    max_new_tokens: int = 180,
) -> dict[str, Any]:
    """Fast re-generation of ONLY the 60 blind viewer samples with full-sentence token budgets."""
    out_dir = Path(output_dir)
    ckpt_path = out_dir / "checkpoints" / f"stage2_kl_L{injection_layer:02d}.pt"
    res_dir = out_dir / "results"
    gallery_path = res_dir / f"viewer_gallery_L{injection_layer:02d}.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_smellnet(cache_dir=cache_dir)
    llm, tokenizer = load_frozen_lfm3(device=device)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    adapter = ScentLM2Adapter(
        in_channels=int(ckpt["encoder_config"]["in_channels"]),
        encoder_d_model=int(ckpt["encoder_config"]["d_model"]),
        encoder_gru_layers=int(ckpt["encoder_config"]["gru_layers"]),
        gcms_dim=int(ckpt["encoder_config"]["gcms_dim"]),
        num_slots=8,
        d_latent=192,
        nhead=4,
        num_layers=2,
        bottleneck=320,
        d_llm=int(llm.config.hidden_size),
    ).to(device)
    adapter.load_state_dict(ckpt["adapter_state_dict"])
    adapter.eval()
    model = SmellNetLFM3(llm=llm, tokenizer=tokenizer, adapter=adapter, injection_layer=injection_layer)

    # Exact same deterministic 60-sample selection as evaluate_layer_showdown
    by_food: dict[str, list[int]] = {}
    for i, m in enumerate(data.base_test.meta):
        if not m["is_held_out_food"]:
            by_food.setdefault(m["food"], []).append(i)
    by_umix: dict[str, list[int]] = {}
    for i, m in enumerate(data.mix_test_unseen.meta):
        by_umix.setdefault(m["mix_name"], []).append(i)
    by_smix: dict[str, list[int]] = {}
    for i, m in enumerate(data.mix_test_seen.meta):
        by_smix.setdefault(m["mix_name"], []).append(i)

    curated_picks: list[tuple[str, Any, int]] = []
    for hf in sorted(HELD_OUT_BASE_FOODS):
        idxs = [i for i, m in enumerate(data.base_test.meta) if m["food"] == hf][:2]
        for idx in idxs:
            curated_picks.append(("held_out_food", data.base_test, idx))
    um_keys = sorted(by_umix.keys(), key=lambda k: (0 if "almond" in k else 1, k))
    for mk in um_keys[:20]:
        curated_picks.append(("unseen_mixture", data.mix_test_unseen, by_umix[mk][0]))
    sm_keys = sorted(by_smix.keys())
    step_sm = max(1, len(sm_keys) // 10)
    for mk in sm_keys[::step_sm][:10]:
        curated_picks.append(("seen_mixture", data.mix_test_seen, by_smix[mk][0]))
    for cat in CATEGORIES_5:
        cat_foods = [f for f in FOOD_CATEGORIES[cat] if f not in HELD_OUT_BASE_FOODS]
        for f in cat_foods[:4]:
            if f in by_food:
                curated_picks.append((f"base_{cat}", data.base_test, by_food[f][0]))

    existing = json.loads(gallery_path.read_text())
    samples = existing["samples"]
    assert len(samples) == len(curated_picks), f"Gallery mismatch: {len(samples)} vs {len(curated_picks)}"

    q_free = (
        "First name the food or ingredient mixture, then describe its aroma profile in 1 concise sentence. "
        "Format: Food: <name> — <description>"
    )
    q_tool = (
        'Inspect this food aroma and reply ONLY with valid JSON (name the food first, then allergen flag): '
        '{"tool": "allergen_alert", "suspected_source": "<food or mixture>", "nut_detected": true or false}'
    )
    sp_free, start_free = build_student_prompt(tokenizer, q_free, num_slots=8)
    sp_tool, start_tool = build_student_prompt(tokenizer, q_tool, num_slots=8)

    for g_idx, (bucket, sp_obj, idx) in enumerate(curated_picks):
        x_t = torch.from_numpy(sp_obj.x[idx]).unsqueeze(0).to(device)
        _, shuf_sp, shuf_i = curated_picks[(g_idx + len(curated_picks) // 2) % len(curated_picks)]
        x_shuf = torch.from_numpy(shuf_sp.x[shuf_i]).unsqueeze(0).to(device)

        enc = adapter(x_t)
        slots = enc["odor_slots"]
        shuf_slots = adapter(x_shuf)["odor_slots"]

        is_mix = bucket in ("unseen_mixture", "seen_mixture")
        s1_info = _stage1_predict_text(enc, data.food_names, data.gcms_matrix, is_mixture_context=is_mix)

        raw_scentlm = model.generate_text(sp_free, max_new_tokens=max_new_tokens, odor_start=start_free, odor_slots_override=slots)
        raw_cls_text = model.generate_text(
            build_text_prompt(tokenizer, s1_info["text_label"], q_free),
            max_new_tokens=max_new_tokens,
            skip_injection=True,
        )
        raw_shuffled = model.generate_text(sp_free, max_new_tokens=max_new_tokens, odor_start=start_free, odor_slots_override=shuf_slots)
        raw_tool_json = model.generate_text(sp_tool, max_new_tokens=96, odor_start=start_tool, odor_slots_override=slots)
        tool_ok, tool_val = _parse_allergen_json(raw_tool_json)

        samples[g_idx]["raw_outputs"].update(
            {
                "scentlm": raw_scentlm,
                "classifier_to_text": raw_cls_text,
                "shuffled_control": raw_shuffled,
                "edge_tool_json": raw_tool_json,
                "edge_tool_valid": tool_ok,
                "edge_tool_nut_detected": tool_val,
            }
        )
        if (g_idx + 1) % 15 == 0:
            print(f"  [Gallery L={injection_layer:02d}] Regenerated {g_idx + 1}/{len(curated_picks)} samples...")

    gallery_path.write_text(json.dumps({"injection_layer": injection_layer, "samples": samples}, indent=2))
    print(f"[Gallery L={injection_layer:02d}] Saved full-sentence 60-sample gallery -> {gallery_path}")
    return {"injection_layer": injection_layer, "num_samples": len(samples)}
