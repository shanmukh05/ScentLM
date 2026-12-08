"""Dataset loading and PyTorch wrappers for cvlab/new-york-smells (olfaction)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from torch.utils.data import Dataset

from scentlm.data.preprocessing import (
    ChannelStandardizer,
    compute_coip_raw,
    compute_raw_kinetics,
)
from scentlm.env import load_project_env


SUPERVISED_TASKS = ("scene", "material", "object")
ZERO_SHOT_ATTRIBUTES = ("indoor", "material_state", "material_composition", "material_form")


def clean_label_text(label: str) -> str:
    """Convert snake_case/slash dataset labels into natural readable English phrases."""
    text = str(label).strip()
    replacements = {
        "plants_shrub": "plant shrub",
        "plants_flower_ornamental": "ornamental flower",
        "tree_parts": "tree bark or branch",
        "elec_components": "electronic components",
        "paper_media_print": "printed paper media",
        "paper_loose": "loose paper",
        "posts_railings": "metal post or railing",
        "furniture_wood": "wooden furniture",
        "pantry_packaged": "packaged pantry food",
        "vehicle_bike": "bicycle or vehicle",
        "containers_bags": "container or bag",
        "waste_bins": "waste bin",
        "surfaces_textile": "textile surface",
        "soil_rock": "soil or rock",
        "fixtures_metal": "metal fixture",
        "computing_peripherals": "computer peripheral",
        "drinkware_tableware": "drinkware or tableware",
        "cleaning_hygiene": "cleaning or hygiene product",
        "boards_displays": "board or display",
        "av_devices": "audio-video device",
        "furniture_soft": "soft upholstered furniture",
        "furniture_plastic": "plastic furniture",
        "objects_wood": "wooden object",
        "surfaces_metal_plastic": "metal or plastic surface",
        "surfaces_wood": "wooden surface",
        "surfaces_masonry": "masonry surface",
        "kitchen_bath_fixtures": "kitchen or bath fixture",
        "street_outdoor_fixtures": "outdoor street fixture",
        "coffee_tea": "coffee or tea",
        "beverages_addons": "beverage or condiment",
        "produce_bread": "fresh produce or bread",
        "hand_tools": "hand tool",
        "fire_safety": "fire safety equipment",
        "food_misc": "miscellaneous food",
        "sports_toys": "sports gear or toy",
        "groundcover_moss": "groundcover or moss",
        "bags_wearables": "bag or wearable",
        "household_misc": "household item",
        "boxes_cardboard": "cardboard box",
        "electrical_fixtures": "electrical fixture",
        "food-other": "other food",
    }
    if text in replacements:
        return replacements[text]
    return text.replace("_", " ")


@dataclass
class PreparedSplit:
    split_name: str
    # Standardized tensors
    train_raw: np.ndarray          # (N_tr, 32, 64)
    test_raw: np.ndarray           # (N_te, 32, 64)
    train_coip: np.ndarray         # (N_tr, 28, 32)
    test_coip: np.ndarray          # (N_te, 28, 32)
    train_smellprint: np.ndarray   # (N_tr, 32)
    test_smellprint: np.ndarray    # (N_te, 32)
    train_env: np.ndarray          # (N_tr, 3) -> temp, humidity, pid
    test_env: np.ndarray           # (N_te, 3)
    # Supervised targets (indices)
    train_labels: dict[str, np.ndarray]
    test_labels: dict[str, np.ndarray]
    # Class names per supervised task
    class_names: dict[str, list[str]]
    # Metadata + strictly held-out zero-shot attributes
    train_meta: list[dict[str, Any]]
    test_meta: list[dict[str, Any]]
    # Standardizers for reproducibility & inference
    raw_standardizer: ChannelStandardizer
    coip_standardizer: ChannelStandardizer
    smellprint_standardizer: ChannelStandardizer
    env_standardizer: ChannelStandardizer


def load_full_olfaction_dataset(cache_dir: str | None = None):
    """Load and concatenate train + test splits from cvlab/new-york-smells (olfaction)."""
    load_project_env()
    ds_dict = load_dataset("cvlab/new-york-smells", "olfaction", cache_dir=cache_dir)
    full_ds = concatenate_datasets([ds_dict["train"], ds_dict["test"]])
    class_names = {
        task: list(ds_dict["train"].features[task].names) for task in SUPERVISED_TASKS
    }
    return full_ds, class_names


def _extract_arrays(rows, seq_len: int = 32, use_derivative: bool = True):
    n = len(rows)
    c = 96 if use_derivative else 32
    raw_arr = np.empty((n, seq_len, c), dtype=np.float32)
    coip_arr = np.empty((n, 28, 32), dtype=np.float32)
    sp_arr = np.empty((n, 32), dtype=np.float32)
    env_arr = np.empty((n, 3), dtype=np.float32)
    labels = {t: np.empty(n, dtype=np.int64) for t in SUPERVISED_TASKS}
    meta: list[dict[str, Any]] = []

    for i, r in enumerate(rows):
        raw_arr[i] = compute_raw_kinetics(
            r["baseline_raw"], r["sample_raw"], seq_len=seq_len, use_derivative=use_derivative
        )
        coip_arr[i] = compute_coip_raw(r["baseline_raw"], r["sample_raw"])
        sp = np.nan_to_num(np.asarray(r["smellprint_vector"], dtype=np.float32), nan=0.0)
        sp_arr[i] = sp[:32]
        env_arr[i] = np.nan_to_num(
            np.asarray([r["temperature"], r["humidity"], r["pid"]], dtype=np.float32), nan=0.0
        )
        for t in SUPERVISED_TASKS:
            labels[t][i] = int(r[t])
        meta.append(
            {
                "global_id": r["global_id"],
                "session": r["session"],
                "location": r["location"],
                "object_label": str(r["object_label"] or "").strip(),
                "material_label": str(r["material_label"] or "").strip(),
                "indoor": str(r["indoor"] or "").strip().lower(),
                "material_state": str(r["material_state"] or "").strip().lower(),
                "material_composition": str(r["material_composition"] or "").strip().lower(),
                "material_form": str(r["material_form"] or "").strip().lower(),
                "setting": str(r["setting"] or "").strip().lower(),
                "temperature": float(r["temperature"]) if r["temperature"] is not None else 0.0,
                "humidity": float(r["humidity"]) if r["humidity"] is not None else 0.0,
                "pid": float(r["pid"]) if r["pid"] is not None else 0.0,
            }
        )
    return raw_arr, coip_arr, sp_arr, env_arr, labels, meta


def prepare_split(
    split_col: str = "split_objectlevel",
    seq_len: int = 32,
    use_derivative: bool = True,
    cache_dir: str | None = None,
) -> PreparedSplit:
    """Prepare leak-free train/test tensors for an official NY Smells split column."""
    full_ds, class_names = load_full_olfaction_dataset(cache_dir=cache_dir)
    split_vals = full_ds[split_col]
    train_idx = [i for i, v in enumerate(split_vals) if str(v).lower() == "train"]
    test_idx = [i for i, v in enumerate(split_vals) if str(v).lower() == "test"]

    train_rows = full_ds.select(train_idx)
    test_rows = full_ds.select(test_idx)

    tr_raw, tr_coip, tr_sp, tr_env, tr_lbl, tr_meta = _extract_arrays(
        train_rows, seq_len=seq_len, use_derivative=use_derivative
    )
    te_raw, te_coip, te_sp, te_env, te_lbl, te_meta = _extract_arrays(
        test_rows, seq_len=seq_len, use_derivative=use_derivative
    )

    raw_std = ChannelStandardizer.fit(tr_raw)
    coip_std = ChannelStandardizer.fit(tr_coip)
    sp_std = ChannelStandardizer.fit(tr_sp)
    env_std = ChannelStandardizer.fit(tr_env)

    return PreparedSplit(
        split_name=split_col,
        train_raw=raw_std.transform(tr_raw),
        test_raw=raw_std.transform(te_raw),
        train_coip=coip_std.transform(tr_coip),
        test_coip=coip_std.transform(te_coip),
        train_smellprint=sp_std.transform(tr_sp),
        test_smellprint=sp_std.transform(te_sp),
        train_env=env_std.transform(tr_env),
        test_env=env_std.transform(te_env),
        train_labels=tr_lbl,
        test_labels=te_lbl,
        class_names=class_names,
        train_meta=tr_meta,
        test_meta=te_meta,
        raw_standardizer=raw_std,
        coip_standardizer=coip_std,
        smellprint_standardizer=sp_std,
        env_standardizer=env_std,
    )


class OlfactionTensorDataset(Dataset):
    """Simple PyTorch Dataset serving raw, COIP, smellprint, env, and multi-task labels."""

    def __init__(
        self,
        raw: np.ndarray,
        coip: np.ndarray,
        smellprint: np.ndarray,
        env: np.ndarray,
        labels: dict[str, np.ndarray],
        augment: bool = False,
        noise_std: float = 0.03,
        channel_drop: float = 0.08,
    ):
        self.raw = raw
        self.coip = coip
        self.smellprint = smellprint
        self.env = env
        self.labels = labels
        self.augment = augment
        self.noise_std = noise_std
        self.channel_drop = channel_drop

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x_raw = torch.from_numpy(self.raw[idx].copy())
        if self.augment:
            if self.noise_std > 0:
                x_raw = x_raw + torch.randn_like(x_raw) * self.noise_std
            if self.channel_drop > 0:
                c = x_raw.shape[-1]
                mask = (torch.rand(c) > self.channel_drop).float()
                x_raw = x_raw * mask.unsqueeze(0)
        return {
            "raw": x_raw,
            "coip": torch.from_numpy(self.coip[idx]),
            "smellprint": torch.from_numpy(self.smellprint[idx]),
            "env": torch.from_numpy(self.env[idx]),
            "scene": torch.tensor(self.labels["scene"][idx], dtype=torch.long),
            "material": torch.tensor(self.labels["material"][idx], dtype=torch.long),
            "object": torch.tensor(self.labels["object"][idx], dtype=torch.long),
            "index": torch.tensor(idx, dtype=torch.long),
        }
