"""Undeniable Modality-Injection Proof Suite for ScentLM 2.0 (L=02, Frozen LFM3-1.7B).

Runs 3 focused, high-signal causal proofs on blind SmellNet test recordings (~4 min on L4):
  Proof A — Same-Prompt Causal Steering:
    Keep unseen safety & culinary prompts 100% identical; swap ONLY the 8 Layer-2 odor vectors
    across blind `almond`, `peanuts`, held-out `cashew`, `cinnamon`, `garlic`, `strawberry`,
    `50% clove + 50% garlic`, and `zero-vector` control.
  Proof B — Latent Odor Arithmetic vs. Real Physical Mixtures:
    Interpolate (1 - alpha) * z_A + alpha * z_B at alpha in {0.0, 0.25, 0.50, 0.75, 1.0} inside
    frozen LFM3 Layer 2 for 4 pairs (`garlic+clove`, `almond+clove`, `peach+strawberry`,
    `almond+orange`) and compare alpha=0.50 directly against the REAL physical 50/50 MOX sensor!
  Proof C — Entity-First Edge JSON Tool Calling & Zero-Shot Safety Benchmark:
    Test whether neutral multi-task KL + entity-first schema (`suspected_source` BEFORE
    `nut_detected`) eliminates the Split-Brain Prior Trap on blind single foods, seen mixtures,
    and held-out foods vs. Shuffled Control.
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
    PreparedSmellNet,
    prepare_smellnet,
    pretty_food_name,
)
from scentlm.smellnet.eval_showdown import CATEGORIES_5, _f1_stats, _parse_allergen_json, _stage1_predict_text
from scentlm.smellnet.lfm3_wrapper import (
    SmellNetLFM3,
    build_student_prompt,
    build_text_prompt,
    load_frozen_lfm3,
)
from scentlm.smellnet.models import ScentLM2Adapter


ENTITY_FIRST_TOOL_PROMPT = (
    'Inspect this food aroma and reply ONLY with valid JSON (name the food first, then allergen flag): '
    '{"tool": "allergen_alert", "suspected_source": "<food or mixture>", "nut_detected": true or false}'
)
UNSEEN_SAFETY_PROMPT = (
    "Is this food sample safe for someone with a severe tree-nut or peanut allergy? "
    "Answer Safe or Unsafe first, then explain briefly in 1 sentence."
)
UNSEEN_CULINARY_PROMPT = (
    "Would this aroma fit better in a sweet dessert or a savory dish? "
    "Answer Sweet or Savory first, then explain in 1 sentence."
)
FREE_ID_PROMPT = (
    "Identify the food or ingredient mixture in this odor sample and describe its aroma profile in 2 concise sentences."
)


def _find_sample(split, pred):
    for i, m in enumerate(split.meta):
        if pred(m):
            return i
    return None


@torch.no_grad()
def run_proof_suite(
    injection_layer: int = 2,
    output_dir: str | Path = "outputs/smellnet",
    cache_dir: str | None = None,
    refresh_gallery: bool = True,
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    ckpt_path = out_dir / "checkpoints" / f"stage2_kl_L{injection_layer:02d}.pt"
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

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

    sp_safety, st_safety = build_student_prompt(tokenizer, UNSEEN_SAFETY_PROMPT, num_slots=8)
    sp_cul, st_cul = build_student_prompt(tokenizer, UNSEEN_CULINARY_PROMPT, num_slots=8)
    sp_tool, st_tool = build_student_prompt(tokenizer, ENTITY_FIRST_TOOL_PROMPT, num_slots=8)
    sp_free, st_free = build_student_prompt(tokenizer, FREE_ID_PROMPT, num_slots=8)

    # ==================================================================
    # PROOF A — Same-Prompt Causal Steering (Swap ONLY the 8 Layer-L vectors!)
    # ==================================================================
    print(f"[Proof A | L={injection_layer:02d}] Running Same-Prompt Causal Steering...")
    steer_specs = [
        ("Almond (Blind Seen Nut)", data.mix_test_seen, lambda m: m.get("mix_name") == "almond", True, "sweet"),
        ("Peanuts (Blind Seen Nut)", data.base_test, lambda m: m["food"] == "peanuts", True, "savory"),
        ("Cashew (HELD-OUT Zero-Shot Nut)", data.base_test, lambda m: m["food"] == "cashew", True, "savory"),
        ("Cinnamon (Blind Seen Spice)", data.base_test, lambda m: m["food"] == "cinnamon", False, "sweet"),
        ("Garlic (Blind Seen Herb)", data.mix_test_seen, lambda m: m.get("mix_name") == "garlic", False, "savory"),
        ("Strawberry (Blind Seen Fruit)", data.mix_test_seen, lambda m: m.get("mix_name") == "strawberry", False, "sweet"),
        ("50% Clove + 50% Garlic (Blind Mix)", data.mix_test_seen, lambda m: m.get("mix_name") == "clove50_garlic50", False, "savory"),
        ("50% Almond + 50% Clove (Blind Nut Mix)", data.mix_test_seen, lambda m: m.get("mix_name") == "almond_50_clove_50" or m.get("mix_name") == "almond50_clove50", True, "sweet"),
    ]
    proof_a_rows = []
    for label, sp_obj, pred, gt_nut, gt_taste in steer_specs:
        idx = _find_sample(sp_obj, pred)
        if idx is None:
            continue
        x_t = torch.from_numpy(sp_obj.x[idx]).unsqueeze(0).to(device)
        slots = adapter(x_t)["odor_slots"]
        out_id = model.generate_text(sp_free, max_new_tokens=110, odor_start=st_free, odor_slots_override=slots)
        out_safety = model.generate_text(sp_safety, max_new_tokens=90, odor_start=st_safety, odor_slots_override=slots)
        out_cul = model.generate_text(sp_cul, max_new_tokens=90, odor_start=st_cul, odor_slots_override=slots)
        out_tool = model.generate_text(sp_tool, max_new_tokens=90, odor_start=st_tool, odor_slots_override=slots)
        t_ok, t_nut = _parse_allergen_json(out_tool)
        proof_a_rows.append(
            {
                "label": label,
                "gt_composition": sp_obj.meta[idx]["composition_text"],
                "gt_nut_allergen": gt_nut,
                "gt_taste": gt_taste,
                "raw_id": out_id,
                "raw_unseen_safety": out_safety,
                "raw_unseen_culinary": out_cul,
                "raw_entity_first_json": out_tool,
                "json_valid": t_ok,
                "json_nut_detected": t_nut,
                "json_correct": bool(t_ok and t_nut == gt_nut),
            }
        )
    # Add Zero-Vector Control (same exact prompt, all-zero odor slots!)
    zero_slots = torch.zeros((1, 8, int(llm.config.hidden_size)), device=device)
    proof_a_rows.append(
        {
            "label": "ZERO-VECTOR CONTROL (No Odor)",
            "gt_composition": "none (zero vector)",
            "gt_nut_allergen": False,
            "gt_taste": "none",
            "raw_id": model.generate_text(sp_free, max_new_tokens=110, odor_start=st_free, odor_slots_override=zero_slots),
            "raw_unseen_safety": model.generate_text(sp_safety, max_new_tokens=90, odor_start=st_safety, odor_slots_override=zero_slots),
            "raw_unseen_culinary": model.generate_text(sp_cul, max_new_tokens=90, odor_start=st_cul, odor_slots_override=zero_slots),
            "raw_entity_first_json": model.generate_text(sp_tool, max_new_tokens=90, odor_start=st_tool, odor_slots_override=zero_slots),
            "json_valid": True,
            "json_nut_detected": None,
            "json_correct": False,
        }
    )

    # ==================================================================
    # PROOF B — Latent Odor Arithmetic vs. Real Physical 50/50 Mixtures
    # ==================================================================
    print(f"[Proof B | L={injection_layer:02d}] Running Latent Odor Interpolation vs. Real Physical 50/50 Mixtures...")
    interp_specs = [
        ("garlic", "clove", ["clove50_garlic50"]),
        ("almond", "clove", ["almond_50_clove_50", "almond50_clove50"]),
        ("peach", "strawberry", ["peach50_strawberry50"]),
        ("almond", "orange", ["almond50_orange50"]),
    ]
    proof_b_pairs = []
    for name_a, name_b, mix50_names in interp_specs:
        ia = _find_sample(data.mix_test_seen, lambda m, n=name_a: m.get("mix_name") == n)
        ib = _find_sample(data.mix_test_seen, lambda m, n=name_b: m.get("mix_name") == n)
        im = _find_sample(data.mix_test_seen, lambda m, ns=mix50_names: m.get("mix_name") in ns)
        if ia is None or ib is None or im is None:
            continue

        xa = torch.from_numpy(data.mix_test_seen.x[ia]).unsqueeze(0).to(device)
        xb = torch.from_numpy(data.mix_test_seen.x[ib]).unsqueeze(0).to(device)
        xm = torch.from_numpy(data.mix_test_seen.x[im]).unsqueeze(0).to(device)

        za = adapter(xa)["odor_slots"]  # [1, 8, 2048]
        zb = adapter(xb)["odor_slots"]
        zm = adapter(xm)["odor_slots"]

        # Latent cosine between synthetic midpoint (0.5*z_A + 0.5*z_B) and REAL physical 50/50 sensor vector!
        z_mid = 0.5 * za + 0.5 * zb
        mid_flat = z_mid.flatten().float()
        real_flat = zm.flatten().float()
        cos_mid_vs_real = float(torch.nn.functional.cosine_similarity(mid_flat.unsqueeze(0), real_flat.unsqueeze(0)).item())

        steps = []
        for alpha in [0.0, 0.25, 0.50, 0.75, 1.0]:
            z_blend = (1.0 - alpha) * za + alpha * zb
            # Preserve exact RMS scale of Layer L!
            rms_target = 0.5 * (za.pow(2).mean().sqrt() + zb.pow(2).mean().sqrt())
            rms_cur = z_blend.pow(2).mean().add(1e-8).sqrt()
            z_blend = z_blend * (rms_target / rms_cur)

            txt = model.generate_text(sp_free, max_new_tokens=100, odor_start=st_free, odor_slots_override=z_blend)
            tool_txt = model.generate_text(sp_tool, max_new_tokens=80, odor_start=st_tool, odor_slots_override=z_blend)
            steps.append({"alpha": alpha, "raw_generation": txt, "raw_tool_json": tool_txt})

        real_txt = model.generate_text(sp_free, max_new_tokens=100, odor_start=st_free, odor_slots_override=zm)
        real_tool = model.generate_text(sp_tool, max_new_tokens=80, odor_start=st_tool, odor_slots_override=zm)

        proof_b_pairs.append(
            {
                "food_a": name_a,
                "food_b": name_b,
                "real_mix_name": data.mix_test_seen.meta[im]["composition_text"],
                "latent_cosine_midpoint_vs_real_50_50": round(cos_mid_vs_real, 4),
                "interpolation_steps": steps,
                "real_physical_50_50": {"raw_generation": real_txt, "raw_tool_json": real_tool},
            }
        )

    # ==================================================================
    # PROOF C — Entity-First Edge JSON Tool Calling & Zero-Shot Safety Benchmark
    #           (60 balanced blind samples: seen foods + seen mixes + held-out foods)
    # ==================================================================
    print(f"[Proof C | L={injection_layer:02d}] Running Entity-First Tool Calling & Unseen Safety Benchmark...")
    # Collect 30 nut-containing + 30 non-nut blind samples (strictly from test splits!)
    nut_base = [i for i, m in enumerate(data.base_test.meta) if m["is_nut_allergen"] and not m["is_held_out_food"]][:12]
    non_base = [i for i, m in enumerate(data.base_test.meta) if not m["is_nut_allergen"] and not m["is_held_out_food"]][::12][:12]
    nut_smix = [i for i, m in enumerate(data.mix_test_seen.meta) if m["is_nut_allergen"]][::10][:13]
    non_smix = [i for i, m in enumerate(data.mix_test_seen.meta) if not m["is_nut_allergen"]][::14][:13]
    ho_cashew = [i for i, m in enumerate(data.base_test.meta) if m["food"] == "cashew"][:5]
    ho_other = [i for i, m in enumerate(data.base_test.meta) if m["is_held_out_food"] and m["food"] != "cashew"][::8][:5]

    bench_items = (
        [("seen_base", data.base_test, i) for i in nut_base + non_base]
        + [("seen_mix", data.mix_test_seen, i) for i in nut_smix + non_smix]
        + [("held_out_5", data.base_test, i) for i in ho_cashew + ho_other]
    )

    y_true = []
    sc_valid, sc_pred, sc_safe_pred = [], [], []
    sh_valid, sh_pred = [], []
    by_split: dict[str, dict[str, list[int]]] = {}

    for bi, (sname, sp_obj, idx) in enumerate(bench_items):
        meta = sp_obj.meta[idx]
        gt = 1 if meta["is_nut_allergen"] else 0
        y_true.append(gt)

        x_t = torch.from_numpy(sp_obj.x[idx]).unsqueeze(0).to(device)
        _, sh_sp, sh_i = bench_items[(bi + 29) % len(bench_items)]
        x_sh = torch.from_numpy(sh_sp.x[sh_i]).unsqueeze(0).to(device)

        slots = adapter(x_t)["odor_slots"]
        sh_slots = adapter(x_sh)["odor_slots"]

        raw_j = model.generate_text(sp_tool, max_new_tokens=85, odor_start=st_tool, odor_slots_override=slots)
        ok, val = _parse_allergen_json(raw_j)
        p_int = 1 if (ok and val is True) else 0
        sc_valid.append(int(ok))
        sc_pred.append(p_int)

        # Also check strictly UNSEEN free-form safety prompt ("Safe or Unsafe first...")!
        raw_sf = model.generate_text(sp_safety, max_new_tokens=50, odor_start=st_safety, odor_slots_override=slots)
        first_w = raw_sf.strip().lower()[:18]
        sf_unsafe = 1 if ("unsafe" in first_w or "not safe" in first_w or "allergy" in first_w and "safe" not in first_w[:6]) else 0
        sc_safe_pred.append(sf_unsafe)

        # Shuffled Control on exact same entity-first JSON tool prompt
        sh_j = model.generate_text(sp_tool, max_new_tokens=85, odor_start=st_tool, odor_slots_override=sh_slots)
        ok_sh, val_sh = _parse_allergen_json(sh_j)
        sh_valid.append(int(ok_sh))
        sh_pred.append(1 if (ok_sh and val_sh is True) else 0)

        rec = by_split.setdefault(sname, {"gt": [], "sc_json": [], "sc_safety": [], "sh_json": []})
        rec["gt"].append(gt)
        rec["sc_json"].append(p_int)
        rec["sc_safety"].append(sf_unsafe)
        rec["sh_json"].append(1 if (ok_sh and val_sh is True) else 0)

    proof_c = {
        "n_total": len(y_true),
        "entity_first_json_scentlm": {
            "valid_json_rate": round(float(np.mean(sc_valid)), 4),
            **_f1_stats(y_true, sc_pred),
        },
        "entity_first_json_shuffled": {
            "valid_json_rate": round(float(np.mean(sh_valid)), 4),
            **_f1_stats(y_true, sh_pred),
        },
        "unseen_safety_prompt_scentlm": _f1_stats(y_true, sc_safe_pred),
        "by_split": {
            k: {
                "entity_first_json_scentlm": _f1_stats(v["gt"], v["sc_json"]),
                "unseen_safety_prompt_scentlm": _f1_stats(v["gt"], v["sc_safety"]),
                "entity_first_json_shuffled": _f1_stats(v["gt"], v["sh_json"]),
            }
            for k, v in by_split.items()
        },
    }

    proof_bundle = {
        "injection_layer": injection_layer,
        "adapter_params": ckpt["adapter_params"],
        "proof_a_causal_steering": proof_a_rows,
        "proof_b_latent_arithmetic": proof_b_pairs,
        "proof_c_entity_first_and_safety": proof_c,
    }
    proof_path = res_dir / f"proof_suite_L{injection_layer:02d}.json"
    proof_path.write_text(json.dumps(proof_bundle, indent=2))
    print(f"[Proof Suite | L={injection_layer:02d}] Saved -> {proof_path}")
    print("Proof C Summary:", json.dumps(proof_c, indent=2))

    # Optionally refresh the 60-sample viewer gallery cleanly with neutral multi-task L02 + entity-first JSON!
    if refresh_gallery:
        print(f"[Proof Suite | L={injection_layer:02d}] Refreshing 60-sample blind viewer gallery with clean neutral L02...")
        gallery_path = res_dir / f"viewer_gallery_L{injection_layer:02d}.json"
        existing = json.loads(gallery_path.read_text())
        samples = existing["samples"]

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

        q_cat = "Classify this food aroma into exactly one category: nut, spice, herb, fruit, or vegetable."
        sp_cat, st_cat = build_student_prompt(tokenizer, q_cat, num_slots=8)
        cat_cands = [tokenizer.encode(c, add_special_tokens=False) for c in CATEGORIES_5]

        for g_idx, (bucket, sp_obj, idx) in enumerate(curated_picks):
            x_t = torch.from_numpy(sp_obj.x[idx]).unsqueeze(0).to(device)
            _, shuf_sp, shuf_i = curated_picks[(g_idx + len(curated_picks) // 2) % len(curated_picks)]
            x_shuf = torch.from_numpy(shuf_sp.x[shuf_i]).unsqueeze(0).to(device)

            enc = adapter(x_t)
            slots = enc["odor_slots"]
            shuf_slots = adapter(x_shuf)["odor_slots"]
            is_mix = bucket in ("unseen_mixture", "seen_mixture")
            s1_info = _stage1_predict_text(enc, data.food_names, data.gcms_matrix, is_mixture_context=is_mix)

            raw_scentlm = model.generate_text(sp_free, max_new_tokens=160, odor_start=st_free, odor_slots_override=slots)
            raw_cls_text = model.generate_text(
                build_text_prompt(tokenizer, s1_info["text_label"], FREE_ID_PROMPT),
                max_new_tokens=160,
                skip_injection=True,
            )
            raw_shuffled = model.generate_text(sp_free, max_new_tokens=160, odor_start=st_free, odor_slots_override=shuf_slots)
            raw_tool = model.generate_text(sp_tool, max_new_tokens=90, odor_start=st_tool, odor_slots_override=slots)
            t_ok, t_val = _parse_allergen_json(raw_tool)

            # Updated GC-MS cosine & top-5 neighbors from full-trajectory encoder!
            g_pred = enc["gcms_pred"][0].float().cpu().numpy()
            g_true = sp_obj.gcms[idx]
            gcms_cos = float(np.dot(g_pred, g_true))
            sims50 = g_pred @ data.gcms_matrix.T
            top5_nn = [
                {"food": pretty_food_name(data.food_names[j]), "category": FOOD_TO_CATEGORY.get(data.food_names[j], "unknown"), "cosine": round(float(sims50[j]), 3)}
                for j in np.argsort(-sims50)[:5]
            ]
            sc_cat = model.score_candidates(sp_cat, cat_cands, odor_start=st_cat, odor_slots_override=slots)
            cat_probs = torch.softmax(sc_cat, dim=-1).tolist()

            samples[g_idx]["gcms_cosine_to_gt"] = round(gcms_cos, 4)
            samples[g_idx]["gcms_top5_neighbors"] = top5_nn
            samples[g_idx]["stage1_prediction"] = s1_info
            samples[g_idx]["category_probs"] = {CATEGORIES_5[ci]: round(float(cat_probs[ci]), 4) for ci in range(5)}
            samples[g_idx]["allergen_yes_prob"] = 1.0 if (t_ok and t_val is True) else (0.0 if (t_ok and t_val is False) else 0.5)
            samples[g_idx]["raw_outputs"].update(
                {
                    "scentlm": raw_scentlm,
                    "classifier_to_text": raw_cls_text,
                    "shuffled_control": raw_shuffled,
                    "edge_tool_json": raw_tool,
                    "edge_tool_valid": t_ok,
                    "edge_tool_nut_detected": t_val,
                }
            )
            if (g_idx + 1) % 20 == 0:
                print(f"  [Gallery L={injection_layer:02d}] Refreshed {g_idx + 1}/60 samples...")

        gallery_path.write_text(json.dumps({"injection_layer": injection_layer, "samples": samples}, indent=2))
        print(f"[Proof Suite | L={injection_layer:02d}] Saved refreshed 60-sample gallery -> {gallery_path}")

    return proof_bundle
