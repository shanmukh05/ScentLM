"""V2 Instruction-Diverse & Rich Sensory Prompts for ScentLM (enable_thinking=False).

Fixes V1's terse-label overfitting while STRICTLY preserving the Zero-Shot Firewall:
- Never uses held-out dataset columns (`indoor`, `material_state`, `material_composition`,
  `material_form`) or forbidden words (`indoors`, `outdoors`, `biotic`, `abiotic`) in
  any training target.
- Trains on 4 balanced instruction families:
  1. Rich multi-sentence sensory descriptions (35%) — teaches LFM3 to speak richly
     about aroma notes, intensity, material cues, and surrounding environment.
  2. Binary Yes/No verification (20%) — teaches LFM3 to read & obey questions.
  3. 2-choice discrimination (15%) — unlocks clean option-following for zero-shot tasks.
  4. Structured ID (`scene`, `material`, `object`, `joint`, 30%) — preserves closed-set accuracy.
"""

from __future__ import annotations

import random
from typing import Any

from scentlm.data.dataset import clean_label_text
from scentlm.data.prompts import ODOR_END_TEXT, ODOR_START_TEXT, TRAIN_TASK_QUESTIONS, ZERO_SHOT_PROMPTS


V2_SYSTEM_PROMPT = (
    "You are ScentLM, an olfactory AI assistant that directly perceives electronic-nose "
    "chemical traces. Follow the user's instruction carefully and give clear, grounded, "
    "natural responses based strictly on the odor signal."
)

# Grounded sensory cues strictly per scene/material (ZERO use of held-out words:
# indoors/outdoors/biotic/abiotic/composition/form!)
SCENE_AMBIENCE: dict[str, str] = {
    "campus building": "cool, ventilated hallway air with subtle background building notes",
    "campus outdoors": "open breezy air carrying light botanical and ambient city notes",
    "apartment": "lived-in residential air with mild domestic warmth and everyday household traces",
    "street/park": "fresh open-air currents mixed with faint urban asphalt and greenery notes",
    "dining hall": "warm cafeteria air layered with lingering savory food and kitchen aromas",
    "library": "quiet, dry, slightly dusty air rich with aged paper and shelving undertones",
    "gym": "warm active room air with faint rubberized flooring and clean ventilation notes",
    "office": "dry climate-controlled workspace air with subtle stationery and electronics undertones",
}

MATERIAL_SENSORY_NOTES: dict[str, str] = {
    "iron": "a faint cool, dry, slightly metallic mineral edge",
    "steel": "a crisp, neutral, faintly metallic scent overshadowed by ambient air",
    "aluminum": "a very light, clean, almost odorless metallic finish",
    "brass": "a mild warm metallic tang with a hint of aged patina",
    "copper": "a subtle sharp metallic penny-like note",
    "granite": "a cool, dry, faint dusty stone scent",
    "limestone": "a chalky, dry, mildly earthy mineral note",
    "marble": "a cool, clean, nearly neutral polished stone note",
    "sandstone": "a dry, gritty, lightly dusty mineral scent",
    "quartz": "a crisp, neutral, clean mineral aroma",
    "gravel": "a dry dusty mineral scent with earthy undertones",
    "glass": "an ultra-clean, neutral surface profile that mostly reflects surrounding air",
    "plaster": "a dry, chalky, mildly dusty wall-finish note",
    "porcelain": "a smooth, clean, faintly glazed neutral scent",
    "terracotta": "a warm, dry, earthy baked-clay aroma",
    "asphalt": "a faint dry tarry, dusty roadway note",
    "brick": "a dry, earthy, dusty masonry scent",
    "cement": "a dry, chalky, dusty mineral scent",
    "concrete": "a cool, dusty, slightly chalky mineral undertone",
    "cotton": "a soft, mild, slightly warm woven-fabric scent",
    "linen": "a crisp, dry, lightly grassy woven-fabric aroma",
    "nylon": "a faint smooth synthetic fabric note",
    "polyester": "a light, clean, slightly warm synthetic textile note",
    "wool": "a warm, soft, mildly earthy fuzzy-fabric scent",
    "carbon fiber": "a sleek, dry, faintly resinous industrial note",
    "carpet": "a dry, mildly dusty fibrous floor-covering scent",
    "elastomer": "a distinct mild rubbery, slightly tangy tire-like note",
    "foam": "a light, airy, mildly sweet synthetic cushion scent",
    "paint": "a faint dry coated-surface or mild solvent-finish note",
    "thermoplastic": "a light, smooth, slightly warm plastic packaging note",
    "thermoset": "a faint hard-molded, slightly resinous synthetic scent",
    "wax": "a soft, mildly sweet, smooth waxy note",
    "flower": "a delicate, fresh, lightly sweet and fragrant petal aroma",
    "foliage": "a fresh green, leafy, lightly crushed-stem aroma",
    "ivy": "a crisp, green, slightly peppery leafy scent",
    "shrub": "a green, leafy, mildly woody bush aroma",
    "grass": "a bright, fresh, crisp green-blade aroma",
    "moss": "a damp, soft, green earthy undertone",
    "plant litter": "a rich, dry-to-damp earthy fallen-leaf aroma",
    "soil": "a deep, grounding, earthy loamy scent",
    "straw": "a dry, warm, mildly sweet hay-like scent",
    "cardboard": "a dry, warm, slightly woody corrugated-paper aroma",
    "paper": "a familiar dry, lightly woody, faintly dusty page aroma",
    "timber": "a warm, dry, subtly resinous woody grain scent",
    "tree bark": "a rough, dry, woody and earthy forest-like scent",
    "fur": "a soft, warm, mildly musky textured scent",
    "leather": "a rich, warm, slightly tangy tanned-hide aroma",
    "fruit": "a bright, fresh, mildly sweet fruity aroma",
    "vegetable": "a crisp, fresh, mildly green produce scent",
    "food-other": "a savory, warm, appetizing food aroma with kitchen undertones",
    "bread": "a warm, comforting, lightly yeasty baked-crust aroma",
}

RICH_DESCRIPTION_PROMPTS = [
    "Describe what you smell from this olfactory trace in 2-3 sentences, mentioning sensory notes and the likely setting.",
    "What does this e-nose recording smell like? Give a vivid, grounded summary of the scent and environment.",
    "Analyze this olfactory trace and explain what object, material, and ambient scent profile you detect.",
    "Tell me about this smell in natural language—what notes stand out and where does it seem to come from?",
]

V2_EVAL_ZERO_SHOT_PROMPTS: dict[str, str] = {
    **ZERO_SHOT_PROMPTS,
    "rich_assistant_analysis": (
        "Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, "
        "describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, "
        "what object or material is likely nearby, and what kind of environment you seem to be in."
    ),
}


def build_chat_prompt_v2(
    tokenizer,
    question: str,
    num_odor_slots: int = 16,
    slot_token_id: int | None = None,
    answer: str | None = None,
    system_prompt: str = V2_SYSTEM_PROMPT,
    extra_user_prefix: str = "",
) -> dict[str, Any]:
    """V2 chat builder with `enable_thinking=False` so LFM3 emits clean direct responses."""
    if slot_token_id is None:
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

    try:
        rendered_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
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


def sample_v2_training_pair(
    scene_name: str,
    mat_raw_name: str,
    obj_raw_name: str,
    all_scenes: list[str],
    all_materials: list[str],
    all_objects: list[str],
    rng: random.Random,
) -> tuple[str, str]:
    """Generate an instruction-diverse (question, answer) pair strictly from (scene, mat, obj)."""
    s = clean_label_text(scene_name)
    m = clean_label_text(mat_raw_name)
    o = clean_label_text(obj_raw_name)
    has_m = mat_raw_name != "unknown"
    has_o = obj_raw_name != "unknown"

    amb = SCENE_AMBIENCE.get(scene_name, f"characteristic {s} ambient air")
    m_note = MATERIAL_SENSORY_NOTES.get(mat_raw_name, f"distinctive {m} surface notes")

    r = rng.random()

    # 1. Rich multi-sentence sensory description (35%)
    if r < 0.35:
        q = rng.choice(RICH_DESCRIPTION_PROMPTS)
        if has_m and has_o:
            templates = [
                (
                    f"This olfactory trace carries {m_note}, pointing toward a {o} made of {m}. "
                    f"In the background, the sensor picks up {amb}, which strongly fits a {s} setting."
                ),
                (
                    f"I detect a scent profile typical of a {s} environment, marked by {amb}. "
                    f"Up close, the chemical signature suggests {o} with {m_note}."
                ),
                (
                    f"The dominant cues here reflect {amb} from a {s} setting. "
                    f"Layered over that ambience is {m_note}, consistent with {o} ({m})."
                ),
            ]
            return q, rng.choice(templates)
        return q, f"This olfactory trace is dominated by {amb}, pointing clearly to a {s} setting."

    # 2. Binary Yes/No Grounding (20%)
    if r < 0.55:
        is_pos = rng.random() < 0.5
        axis = rng.choice(["scene", "material", "object"] if (has_m and has_o) else ["scene"])
        if axis == "scene":
            target = s if is_pos else clean_label_text(rng.choice([x for x in all_scenes if x != scene_name]))
            q = f"Does this olfactory trace appear to come from a {target} environment? Answer yes or no and explain briefly."
            if is_pos:
                a = f"Yes. The chemical profile matches {amb}, consistent with a {s} setting."
            else:
                a = f"No. Instead of {target}, this trace carries {amb}, matching a {s} setting."
            return q, a
        if axis == "material":
            target = m if is_pos else clean_label_text(rng.choice([x for x in all_materials if x != mat_raw_name]))
            q = f"Is the primary odor source likely made of {target}? Answer yes or no and explain briefly."
            if is_pos:
                a = f"Yes. The signal shows {m_note}, consistent with {m} in a {s} setting."
            else:
                a = f"No. Rather than {target}, the trace exhibits {m_note}, pointing toward {m}."
            return q, a
        target = o if is_pos else clean_label_text(rng.choice([x for x in all_objects if x != obj_raw_name]))
        q = f"Could this smell trace be coming from {target}? Answer yes or no and explain briefly."
        if is_pos:
            a = f"Yes. The odor signature aligns with {o} ({m}) sampled in a {s} setting."
        else:
            a = f"No. The chemical signature fits {o} in a {s} environment rather than {target}."
        return q, a

    # 3. 2-Choice Discrimination (15%)
    if r < 0.70:
        axis = rng.choice(["scene", "material"] if has_m else ["scene"])
        if axis == "scene":
            other = clean_label_text(rng.choice([x for x in all_scenes if x != scene_name]))
            opts = [s, other]
            rng.shuffle(opts)
            q = f"Between {opts[0]} and {opts[1]}, which environment better matches this smell? Answer concisely."
            a = f"{s.capitalize()}. The ambient trace shows {amb}."
            return q, a
        other = clean_label_text(rng.choice([x for x in all_materials if x != mat_raw_name]))
        opts = [m, other]
        rng.shuffle(opts)
        q = f"Which material better fits this olfactory trace: {opts[0]} or {opts[1]}? Answer concisely."
        a = f"{m.capitalize()}. The sensor profile reflects {m_note}."
        return q, a

    # 4. Structured Identification (30% — preserves exact closed-set accuracy!)
    sub_tasks = ["scene", "joint"]
    if has_m:
        sub_tasks.append("material")
    if has_o:
        sub_tasks.append("object")
    t = rng.choice(sub_tasks)
    q = rng.choice(TRAIN_TASK_QUESTIONS[t])
    if t == "scene":
        return q, s
    if t == "material":
        return q, m
    if t == "object":
        return q, o
    return q, f"Scene: {s}. Material: {m}. Object: {o}."
