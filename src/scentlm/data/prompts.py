"""Prompt templates enforcing the strict train vs. zero-shot semantic transfer firewall.

Training prompts ONLY ever query:
  - scene (8 classes)
  - material (51 classes)
  - object (49 classes)

Zero-shot evaluation prompts query STRICTLY HELD-OUT dataset attributes that
neither Stage 1 nor Stage 2 ever saw:
  - indoor (indoors / outdoors)
  - material_state (biotic / abiotic)
  - material_composition (metal / organic / mineral / polymer / ...)
  - material_form
  - free-form open-ended sensory description
"""

from __future__ import annotations

import numpy as np

from scentlm.data.dataset import clean_label_text

# Use an existing LFM3 special/unused pad-like marker that tokenizes cleanly,
# or build explicit contiguous slot tokens from a dedicated reserved token id.
ODOR_START_TEXT = "<odor>"
ODOR_END_TEXT = "</odor>"

TRAIN_TASK_QUESTIONS: dict[str, list[str]] = {
    "scene": [
        "Based on the olfactory trace, what scene or environment was this sampled in?",
        "Identify the environment category of this e-nose reading.",
        "Which scene best matches this smell?",
    ],
    "material": [
        "Based on the olfactory trace, what material is the odor source made of?",
        "Identify the primary material from this e-nose reading.",
        "What material produces this scent signature?",
    ],
    "object": [
        "Based on the olfactory trace, what object category is being smelled?",
        "Identify the object category from this e-nose recording.",
        "What kind of object produced this odor?",
    ],
    "joint": [
        "Summarize the scene, material, and object category of this odor sample.",
        "From this e-nose trace, identify the scene, material, and object.",
    ],
}

ZERO_SHOT_PROMPTS: dict[str, str] = {
    "indoor": (
        "Based on this olfactory trace, was the sample collected indoors or outdoors? "
        "Answer with one word: indoors or outdoors."
    ),
    "material_state": (
        "Based on this olfactory trace, is the source material biotic (living/organic origin) "
        "or abiotic (non-living)? Answer with one word: biotic or abiotic."
    ),
    "material_composition": (
        "Based on this olfactory trace, what is the broad material composition "
        "(for example: metal, organic, mineral, polymer, ceramic, or composite)? "
        "Answer briefly with the composition category."
    ),
    "material_form": (
        "Based on this olfactory trace, what physical material form does this source belong to? "
        "Answer concisely with the form category."
    ),
    "open_description": (
        "Describe what you smell from this olfactory trace in 1-2 vivid sentences, "
        "mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) "
        "and where you might encounter it."
    ),
}


def format_supervised_target(
    task: str,
    scene_name: str,
    material_name: str,
    object_name: str,
) -> str:
    s = clean_label_text(scene_name)
    m = clean_label_text(material_name)
    o = clean_label_text(object_name)
    if task == "scene":
        return s
    if task == "material":
        return m
    if task == "object":
        return o
    if task == "joint":
        return f"Scene: {s}. Material: {m}. Object: {o}."
    raise ValueError(f"Unknown supervised task: {task}")


def format_serialized_stats_prefix(raw_kinetics: np.ndarray) -> str:
    """For the text-serialized baseline: summarize 32 sensor delta-R/R0 peaks as text."""
    # Channels 32..64 are normalized delta-R/R0 (or 0..32 if 32-ch)
    sl = slice(32, 64) if raw_kinetics.shape[-1] >= 64 else slice(0, 32)
    active = raw_kinetics[8:, sl]
    means = active.mean(axis=0)
    vals = ", ".join(f"s{i+1}:{v:+.2f}" for i, v in enumerate(means))
    return f"Electronic nose 32-sensor mean responses: [{vals}]."


def build_chat_prompt_with_slots(
    tokenizer,
    question: str,
    num_odor_slots: int = 16,
    slot_token_id: int | None = None,
    answer: str | None = None,
    system_prompt: str = (
        "You are ScentLM, an olfactory AI that directly perceives electronic-nose "
        "chemical traces and answers accurately and concisely."
    ),
    extra_user_prefix: str = "",
) -> dict[str, list[int] | int]:
    """Construct exact token_ids, labels, and the contiguous [odor_start, odor_end) span.

    Inserts exactly `num_odor_slots` copies of `slot_token_id` between <odor> and </odor>
    inside the user message so the forward pre-hook at layer L can overwrite those exact
    hidden states with zero ambiguity.
    """
    if slot_token_id is None:
        # Use pad_token_id or unk/eos fallback that won't interfere with text tokens
        slot_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

    sentinel = "<<<ODOR_SLOTS_HERE>>>"
    user_body = f"{extra_user_prefix}{ODOR_START_TEXT}{sentinel}{ODOR_END_TEXT}\n{question}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_body},
    ]

    # Render prompt up to assistant generation start
    rendered_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    before_str, after_str = rendered_prompt.split(sentinel, maxsplit=1)

    before_ids = tokenizer.encode(before_str, add_special_tokens=False)
    after_ids = tokenizer.encode(after_str, add_special_tokens=False)
    slot_ids = [int(slot_token_id)] * num_odor_slots

    prompt_ids = before_ids + slot_ids + after_ids
    odor_start = len(before_ids)
    odor_end = odor_start + num_odor_slots

    if answer is None:
        return {
            "input_ids": prompt_ids,
            "odor_start": odor_start,
            "odor_end": odor_end,
            "prompt_len": len(prompt_ids),
        }

    eos_id = tokenizer.eos_token_id
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    if eos_id is not None and (not answer_ids or answer_ids[-1] != eos_id):
        answer_ids = answer_ids + [int(eos_id)]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return {
        "input_ids": input_ids,
        "labels": labels,
        "odor_start": odor_start,
        "odor_end": odor_end,
        "prompt_len": len(prompt_ids),
    }
