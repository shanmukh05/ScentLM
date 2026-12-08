"""Compact, leak-free data loader for DeweiFeng/SmellNet (Base + Mixtures + GC-MS).

Unifies `base_data/` (50 foods, 6 MOX channels) and `mixture_data/` (43 mixtures over
12 odorants, 4 MOX channels) onto the 4 shared MOX channels:
    [NO2, C2H5OH/C2H5CH, VOC, CO]
plus local-centered deviation and temporal first derivative -> 12 input channels [64, 12].

Aligns every single food AND every mixture (via ratio-weighted linear combination!)
onto centered, L2-normalized GC-MS molecular vectors from `gcms_processed/gcms_food_vectors.csv`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sklearn.decomposition import PCA
from torch.utils.data import Dataset

from scentlm.env import load_project_env


@dataclass
class ChannelStandardizer:
    """Leak-free per-channel mean/std standardizer fit strictly on training data."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 1e-5) -> "ChannelStandardizer":
        axes = tuple(range(x.ndim - 1))
        mean = x.mean(axis=axes, keepdims=False).astype(np.float32)
        std = x.std(axis=axes, keepdims=False).astype(np.float32)
        std = np.where(std < eps, 1.0, std).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        out = (x - self.mean) / self.std
        if clip is not None:
            out = np.clip(out, -clip, clip)
        return out.astype(np.float32)


# 5 canonical food categories (10 foods each = 50 foods total)
FOOD_CATEGORIES: dict[str, list[str]] = {
    "nut": [
        "peanuts", "cashew", "chestnuts", "pistachios", "almond",
        "hazelnut", "walnuts", "pecans", "brazil_nut", "pili_nut",
    ],
    "spice": [
        "cumin", "star_anise", "nutmeg", "cloves", "ginger",
        "allspice", "chervil", "mustard", "cinnamon", "saffron",
    ],
    "herb": [
        "angelica", "garlic", "chives", "turnip", "dill",
        "mugwort", "chamomile", "coriander", "oregano", "mint",
    ],
    "fruit": [
        "kiwi", "pineapple", "banana", "lemon", "mandarin_orange",
        "strawberry", "apple", "mango", "peach", "pear",
    ],
    "vegetable": [
        "cauliflower", "brussel_sprouts", "broccoli", "sweet_potato", "asparagus",
        "avocado", "radish", "tomato", "potato", "cabbage",
    ],
}

TREE_NUT_ALLERGENS = {
    "almond", "cashew", "walnuts", "pecans", "pistachios",
    "hazelnut", "brazil_nut", "chestnuts", "pili_nut", "peanuts",
}

FOOD_TO_CATEGORY: dict[str, str] = {
    f: cat for cat, foods in FOOD_CATEGORIES.items() for f in foods
}

# Exact 12 odorants in SmellNet mixture_data index CSVs
MIXTURE_ODORANTS: list[str] = [
    "peach", "apple", "banana", "orange", "pear", "strawberry",
    "mango", "almond", "clove", "coriander", "cumin", "garlic",
]

# Name aliases between mixture columns / folder names and GC-MS / base_data food names
ODORANT_TO_BASE_FOOD: dict[str, str] = {
    "peach": "peach",
    "apple": "apple",
    "banana": "banana",
    "orange": "mandarin_orange",
    "pear": "pear",
    "strawberry": "strawberry",
    "mango": "mango",
    "almond": "almond",
    "clove": "cloves",
    "coriander": "coriander",
    "cumin": "cumin",
    "garlic": "garlic",
}

# 5 held-out base foods (1 from each category, none in MIXTURE_ODORANTS) excluded from Stage 2 LLM alignment
HELD_OUT_BASE_FOODS: set[str] = {"cashew", "allspice", "dill", "lemon", "broccoli"}


def pretty_food_name(name: str) -> str:
    return name.replace("_", " ").strip()


def format_mixture_description(ratios: np.ndarray, threshold: float = 0.05) -> str:
    """Turn a 12-d ratio vector into a natural English composition string."""
    parts = [
        (float(ratios[i]), pretty_food_name(MIXTURE_ODORANTS[i]))
        for i in range(len(MIXTURE_ODORANTS))
        if float(ratios[i]) >= threshold
    ]
    parts.sort(key=lambda x: -x[0])
    if not parts:
        return "unknown food aroma"
    if len(parts) == 1:
        return parts[0][1]
    return " and ".join(f"{int(round(r * 100))}% {name}" for r, name in parts)


def download_smellnet_subset(cache_dir: str | None = None) -> Path:
    """Download ONLY lightweight base_data/, mixture_data/, and gcms_food_vectors.csv."""
    load_project_env()
    local_dir = snapshot_download(
        repo_id="DeweiFeng/SmellNet",
        repo_type="dataset",
        allow_patterns=[
            "base_data/training/**/*.csv",
            "base_data/testing/**/*.csv",
            "mixture_data/training_seen/*.csv",
            "mixture_data/training_seen/**/*.csv",
            "mixture_data/test_seen/*.csv",
            "mixture_data/test_seen/**/*.csv",
            "mixture_data/test_unseen/*.csv",
            "mixture_data/test_unseen/**/*.csv",
            "mixture_data/*index*.csv",
            "gcms_processed/gcms_food_vectors.csv",
        ],
        cache_dir=cache_dir,
    )
    return Path(local_dir)


def _read_mox_4ch(csv_path: Path) -> np.ndarray:
    """Read shared 4 MOX gas channels [NO2, C2H5OH/C2H5CH, VOC, CO] -> (T, 4)."""
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return np.zeros((0, 4), dtype=np.float32)
        fnames = [c.strip() for c in reader.fieldnames]
        # Map C2H5OH or C2H5CH transparently
        c_no2 = next((c for c in fnames if c.upper() == "NO2"), None)
        c_eth = next((c for c in fnames if c.upper() in ("C2H5OH", "C2H5CH")), None)
        c_voc = next((c for c in fnames if c.upper() == "VOC"), None)
        c_co = next((c for c in fnames if c.upper() == "CO"), None)
        if None in (c_no2, c_eth, c_voc, c_co):
            return np.zeros((0, 4), dtype=np.float32)

        for r in reader:
            try:
                rows.append([float(r[c_no2]), float(r[c_eth]), float(r[c_voc]), float(r[c_co])])
            except (ValueError, TypeError, KeyError):
                continue
    if not rows:
        return np.zeros((0, 4), dtype=np.float32)
    arr = np.asarray(rows, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _window_to_12ch(win_4ch: np.ndarray) -> np.ndarray:
    """Expand a (T, 4) raw MOX trajectory into (T, 12) physics-grounded channels:
    [0..3]:  raw MOX readings [NO2, C2H5OH, VOC, CO] (domain-standardized per split)
    [4..7]:  log cross-channel ratios [NO2/CO, C2H5OH/CO, VOC/CO, VOC/NO2] (gain-drift invariant!)
    [8..11]: per-window relative shape (raw - t0) / (|t0| + 10) + temporal slope (kinetics!)
    """
    raw = np.clip(win_4ch.astype(np.float32), 0.0, None)
    log_r = np.log1p(raw)
    ratios = np.stack(
        [
            log_r[:, 0] - log_r[:, 3],  # log(NO2 / CO)
            log_r[:, 1] - log_r[:, 3],  # log(C2H5OH / CO)
            log_r[:, 2] - log_r[:, 3],  # log(VOC / CO)
            log_r[:, 2] - log_r[:, 0],  # log(VOC / NO2)
        ],
        axis=-1,
    )
    t0 = raw[:1, :]
    rel_t0 = (raw - t0) / (np.abs(t0) + 10.0)
    dt = np.zeros_like(raw)
    dt[1:] = (raw[1:] - raw[:-1]) / (np.abs(t0) + 10.0)
    return np.concatenate([raw, ratios, rel_t0 + 2.0 * dt], axis=-1).astype(np.float32)


def _resample_trajectory(arr: np.ndarray, target_len: int = 64) -> np.ndarray:
    """Linearly resample a (T, 4) recording onto exactly `target_len` evenly spaced steps."""
    t = len(arr)
    if t == target_len:
        return arr.astype(np.float32)
    src_x = np.linspace(0.0, 1.0, num=t, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    out = np.stack([np.interp(dst_x, src_x, arr[:, c]) for c in range(arr.shape[1])], axis=-1)
    return out.astype(np.float32)


def _extract_windows_from_series(
    arr: np.ndarray,
    window_len: int = 64,
    max_windows: int = 12,
    downsample: int = 1,
) -> list[np.ndarray]:
    """Extract full-trajectory and long-span views (preserving onset ramp AND plateau!).

    Unlike short mid-recording slices (which dropped t=0..8% and missed onset kinetics),
    view 0 ALWAYS covers 100% of the recording [0..T] resampled to `window_len`, and
    additional views cover long overlapping 65%-85% spans across the recording.
    """
    t = len(arr)
    if t < 16:
        return []
    views: list[np.ndarray] = [_window_to_12ch(_resample_trajectory(arr, window_len))]
    if max_windows <= 1 or t < 48:
        return views

    # Add up to (max_windows - 1) long-span views covering 70% of the recording each
    n_extra = max_windows - 1
    span = max(window_len, int(t * 0.70))
    if span >= t:
        return views
    starts = np.linspace(0, t - span, num=n_extra, dtype=int).tolist()
    for s in starts:
        seg = arr[s : s + span]
        views.append(_window_to_12ch(_resample_trajectory(seg, window_len)))
    return views


def load_gcms_space(
    root: Path,
    pca_dim: int = 48,
) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    """Load 50×460 GC-MS vectors, center across the 50 foods, PCA-project & L2-normalize."""
    gcms_csv = root / "gcms_processed" / "gcms_food_vectors.csv"
    foods: list[str] = []
    vecs: list[list[float]] = []
    with gcms_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        _header = next(reader)
        for row in reader:
            if not row:
                continue
            foods.append(row[0].strip().lower())
            vecs.append([float(x) for x in row[1:]])

    mat = np.asarray(vecs, dtype=np.float32)  # (50, 460)
    # Center & standardize across the 50 foods so cosine similarity captures discriminative chemistry!
    mu = mat.mean(axis=0, keepdims=True)
    sd = mat.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-7, 1.0, sd)
    mat_z = (mat - mu) / sd

    n_comp = min(pca_dim, mat_z.shape[0] - 1, mat_z.shape[1])
    mat_pca = PCA(n_components=n_comp, random_state=42).fit_transform(mat_z).astype(np.float32)
    norms = np.linalg.norm(mat_pca, axis=1, keepdims=True) + 1e-6
    mat_unit = (mat_pca / norms).astype(np.float32)

    food_to_gcms = {foods[i]: mat_unit[i] for i in range(len(foods))}
    return foods, food_to_gcms, mat_unit


@dataclass
class SmellNetSplit:
    # Unified arrays for one subset (base_train, base_test, mix_train, mix_test_seen, mix_test_unseen)
    x: np.ndarray            # (N, 64, 12) standardized MOX windows
    gcms: np.ndarray         # (N, gcms_dim) target L2-normalized GC-MS vector
    base_label: np.ndarray   # (N,) int64 in [0..49] for single foods, -1 for mixtures
    mix_ratios: np.ndarray   # (N, 12) float32 soft distribution over 12 mixture odorants (sum=1 if valid, 0 if non-mix base food)
    has_mix: np.ndarray      # (N,) bool: whether mix_ratios is valid
    meta: list[dict[str, Any]]


@dataclass
class PreparedSmellNet:
    food_names: list[str]                   # 50 canonical food names
    food_to_idx: dict[str, int]
    food_to_gcms: dict[str, np.ndarray]     # unit GC-MS vector per food
    gcms_matrix: np.ndarray                 # (50, gcms_dim)
    standardizer: ChannelStandardizer
    # Splits
    base_train: SmellNetSplit
    base_test: SmellNetSplit
    mix_train_seen: SmellNetSplit
    mix_test_seen: SmellNetSplit
    mix_test_unseen: SmellNetSplit


def _load_mixture_index(index_csv: Path, split_root: Path) -> list[tuple[Path, np.ndarray, str]]:
    """Map index CSV rows to actual downloaded files under split_root."""
    # Build filename lookup under split_root
    file_lookup = {p.name: p for p in split_root.rglob("*.csv")}
    label_cols = [f"label_{o}" for o in MIXTURE_ODORANTS]
    entries = []
    with index_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = Path(row["filepath"]).name
            if fname not in file_lookup:
                continue
            ratios = np.asarray([float(row[c]) for c in label_cols], dtype=np.float32)
            s = float(ratios.sum())
            if s <= 0:
                continue
            ratios = ratios / s
            mix_name = file_lookup[fname].name.split(".")[0].lower()
            entries.append((file_lookup[fname], ratios, mix_name))
    return entries


def prepare_smellnet(
    window_len: int = 64,
    gcms_pca_dim: int = 48,
    max_base_train_per_food: int = 45,
    max_base_test_per_food: int = 10,
    max_mix_train_windows: int = 2200,
    max_mix_test_seen_windows: int = 400,
    max_mix_test_unseen_windows: int = 450,
    cache_dir: str | None = None,
) -> PreparedSmellNet:
    root = download_smellnet_subset(cache_dir=cache_dir)
    food_names, food_to_gcms, gcms_matrix = load_gcms_space(root, pca_dim=gcms_pca_dim)
    food_to_idx = {f: i for i, f in enumerate(food_names)}
    mix_to_base_idx = [food_to_idx[ODORANT_TO_BASE_FOOD[o]] for o in MIXTURE_ODORANTS]
    mix_gcms_basis = np.stack([food_to_gcms[ODORANT_TO_BASE_FOOD[o]] for o in MIXTURE_ODORANTS], axis=0)  # (12, D)

    def build_base_split(subdir: str, max_per_food: int) -> SmellNetSplit:
        xs, gs, bls, mrs, hms, metas = [], [], [], [], [], []
        base_dir = root / "base_data" / subdir
        for food in food_names:
            fdir = base_dir / food
            if not fdir.exists():
                continue
            csvs = sorted(fdir.glob("*.csv"))
            per_file = max(1, (max_per_food + len(csvs) - 1) // max(1, len(csvs)))
            collected = 0
            for cp in csvs:
                arr = _read_mox_4ch(cp)
                wins = _extract_windows_from_series(arr, window_len=window_len, max_windows=per_file, downsample=1)
                for w in wins:
                    if collected >= max_per_food:
                        break
                    xs.append(w)
                    gs.append(food_to_gcms[food])
                    bls.append(food_to_idx[food])
                    # Also populate 12-d mixture ratio if this food is one of the 12 mixture odorants!
                    r12 = np.zeros(len(MIXTURE_ODORANTS), dtype=np.float32)
                    has_m = False
                    for mi, o in enumerate(MIXTURE_ODORANTS):
                        if ODORANT_TO_BASE_FOOD[o] == food:
                            r12[mi] = 1.0
                            has_m = True
                    mrs.append(r12)
                    hms.append(has_m)
                    metas.append(
                        {
                            "source": f"base_{subdir}",
                            "file": cp.name,
                            "food": food,
                            "display_name": pretty_food_name(food),
                            "category": FOOD_TO_CATEGORY.get(food, "unknown"),
                            "is_mixture": False,
                            "is_nut_allergen": food in TREE_NUT_ALLERGENS,
                            "is_held_out_food": food in HELD_OUT_BASE_FOODS,
                            "composition_text": pretty_food_name(food),
                            "ingredients": [food],
                            "ratios": {pretty_food_name(food): 1.0},
                        }
                    )
                    collected += 1
        return SmellNetSplit(
            x=np.stack(xs, axis=0),
            gcms=np.stack(gs, axis=0),
            base_label=np.asarray(bls, dtype=np.int64),
            mix_ratios=np.stack(mrs, axis=0),
            has_mix=np.asarray(hms, dtype=bool),
            meta=metas,
        )

    def build_mix_split(index_name: str, folder_name: str, max_total: int) -> SmellNetSplit:
        entries = _load_mixture_index(root / "mixture_data" / index_name, root / "mixture_data" / folder_name)
        # Group by mixture directory name so every single mixture is evenly represented!
        by_mix: dict[str, list[tuple[Path, np.ndarray, str]]] = {}
        for item in entries:
            by_mix.setdefault(item[2], []).append(item)

        n_mixes = max(1, len(by_mix))
        per_mix = max(2, max_total // n_mixes)
        xs, gs, bls, mrs, hms, metas = [], [], [], [], [], []

        for mix_name in sorted(by_mix.keys()):
            items = by_mix[mix_name]
            per_file = max(1, (per_mix + len(items) - 1) // len(items))
            collected = 0
            for cp, ratios, _ in items:
                if collected >= per_mix:
                    break
                arr = _read_mox_4ch(cp)
                # mixture_data is sampled at 10Hz (~900 rows = 90s); downsample 4x -> ~225 steps (~2.5Hz)
                wins = _extract_windows_from_series(arr, window_len=window_len, max_windows=per_file, downsample=4)
                # Ratio-weighted GC-MS target vector (L2-normalized on unit chemical sphere!)
                g_mix = ratios @ mix_gcms_basis
                g_mix = g_mix / (np.linalg.norm(g_mix) + 1e-6)
                active_ing = [
                    ODORANT_TO_BASE_FOOD[MIXTURE_ODORANTS[i]]
                    for i in range(len(MIXTURE_ODORANTS))
                    if ratios[i] >= 0.05
                ]
                active_ratios = {
                    pretty_food_name(MIXTURE_ODORANTS[i]): round(float(ratios[i]), 3)
                    for i in range(len(MIXTURE_ODORANTS))
                    if ratios[i] >= 0.05
                }
                dom_idx = mix_to_base_idx[int(np.argmax(ratios))]
                comp_text = format_mixture_description(ratios)
                is_allergen = any(ing in TREE_NUT_ALLERGENS for ing in active_ing)

                for w in wins:
                    if collected >= per_mix:
                        break
                    xs.append(w)
                    gs.append(g_mix.astype(np.float32))
                    bls.append(dom_idx if len(active_ing) == 1 else -1)
                    mrs.append(ratios)
                    hms.append(True)
                    metas.append(
                        {
                            "source": folder_name,
                            "file": cp.name,
                            "mix_name": mix_name,
                            "food": comp_text,
                            "display_name": comp_text,
                            "category": "mixture",
                            "is_mixture": len(active_ing) > 1,
                            "is_nut_allergen": is_allergen,
                            "is_held_out_food": False,
                            "composition_text": comp_text,
                            "ingredients": active_ing,
                            "ratios": active_ratios,
                        }
                    )
                    collected += 1

        return SmellNetSplit(
            x=np.stack(xs, axis=0),
            gcms=np.stack(gs, axis=0),
            base_label=np.asarray(bls, dtype=np.int64),
            mix_ratios=np.stack(mrs, axis=0),
            has_mix=np.asarray(hms, dtype=bool),
            meta=metas,
        )

    base_tr = build_base_split("training", max_base_train_per_food)
    base_te = build_base_split("testing", max_base_test_per_food)
    mix_tr = build_mix_split("train_index_seen.csv", "training_seen", max_mix_train_windows)
    mix_ts = build_mix_split("test_index_seen.csv", "test_seen", max_mix_test_seen_windows)
    mix_tu = build_mix_split("test_index_unseen.csv", "test_unseen", max_mix_test_unseen_windows)

    # Leak-free domain-aligned standardization:
    # SmellNet base_data (~101-200 MOX baseline) and mixture_data (~570-780 baseline) come from
    # different sensor baseline calibrations. Fit base standardizer on base_train ONLY and
    # mixture standardizer on mix_train_seen ONLY so both domains share a unified zero-mean unit-var space!
    std_base = ChannelStandardizer.fit(base_tr.x)
    std_mix = ChannelStandardizer.fit(mix_tr.x)
    for sp in (base_tr, base_te):
        sp.x = std_base.transform(sp.x)
    for sp in (mix_tr, mix_ts, mix_tu):
        sp.x = std_mix.transform(sp.x)

    return PreparedSmellNet(
        food_names=food_names,
        food_to_idx=food_to_idx,
        food_to_gcms=food_to_gcms,
        gcms_matrix=gcms_matrix,
        standardizer=std_mix,
        base_train=base_tr,
        base_test=base_te,
        mix_train_seen=mix_tr,
        mix_test_seen=mix_ts,
        mix_test_unseen=mix_tu,
    )


class SmellNetWindowDataset(Dataset):
    """Unified Stage 1 PyTorch dataset combining base_train + mix_train_seen."""

    def __init__(
        self,
        splits: list[SmellNetSplit],
        exclude_held_out: bool = False,
        augment: bool = False,
        noise_std: float = 0.04,
    ):
        xs, gs, bls, mrs, hms = [], [], [], [], []
        self.meta: list[dict[str, Any]] = []
        for sp in splits:
            for i in range(len(sp.x)):
                if exclude_held_out and sp.meta[i].get("is_held_out_food", False):
                    continue
                xs.append(sp.x[i])
                gs.append(sp.gcms[i])
                bls.append(sp.base_label[i])
                mrs.append(sp.mix_ratios[i])
                hms.append(sp.has_mix[i])
                self.meta.append(sp.meta[i])
        self.x = np.stack(xs, axis=0)
        self.gcms = np.stack(gs, axis=0)
        self.base_label = np.asarray(bls, dtype=np.int64)
        self.mix_ratios = np.stack(mrs, axis=0)
        self.has_mix = np.asarray(hms, dtype=bool)
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = torch.from_numpy(self.x[idx].copy())
        if self.augment:
            # Additive white sensor noise
            x = x + torch.randn_like(x) * self.noise_std
            # Multiplicative gain drift
            scale = 1.0 + (torch.rand(1, x.shape[-1]) - 0.5) * 0.16
            x = x * scale
            # Additive per-channel baseline DC drift (critical for unseen-session MOX generalization!)
            drift = torch.randn(1, x.shape[-1]) * 0.35
            drift[:, 4:] *= 0.25  # smaller drift on already-normalized relative channels
            x = x + drift
        return {
            "x": x,
            "gcms": torch.from_numpy(self.gcms[idx]),
            "base_label": torch.tensor(self.base_label[idx], dtype=torch.long),
            "mix_ratios": torch.from_numpy(self.mix_ratios[idx]),
            "has_mix": torch.tensor(bool(self.has_mix[idx]), dtype=torch.bool),
            "index": torch.tensor(idx, dtype=torch.long),
        }
