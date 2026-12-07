"""Raw Cyranose 320 e-nose time-series preprocessing and normalization.

Supports two leak-free representations:
1. ScentLM Raw Kinetics (`[T=32, C=64]`):
   - Concatenates baseline tail + active sample normalized by baseline mean:
     r_t = (x_t - mu_base) / (|mu_base| + eps)
   - Appends temporal first derivative (adsorption/desorption kinetics)
   - Standardized per channel using strictly training-split mean/std.
2. Official COIP Raw Format (`[T=28, C=32]`):
   - Exact Columbia CV Lab convention: concat(baseline_raw[:14], sample_raw[:14]),
     z-scored per sensor using training-split statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _resample_2d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a (T, C) array along time axis to (target_len, C)."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((target_len, 32), dtype=np.float32)
    t_orig, c = arr.shape
    if t_orig == target_len:
        return arr.copy()
    if t_orig == 1:
        return np.repeat(arr, target_len, axis=0)
    old_idx = np.linspace(0.0, 1.0, t_orig, dtype=np.float32)
    new_idx = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, c), dtype=np.float32)
    for ch in range(c):
        out[:, ch] = np.interp(new_idx, old_idx, arr[:, ch])
    return out


def _pad_or_trim(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Pad (edge repeat) or trim (T, C) array to exact target_len."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((target_len, 32), dtype=np.float32)
    t = arr.shape[0]
    if t >= target_len:
        return arr[:target_len].copy()
    pad = np.repeat(arr[-1:], target_len - t, axis=0)
    return np.concatenate([arr, pad], axis=0)


def compute_raw_kinetics(
    baseline_raw: np.ndarray,
    sample_raw: np.ndarray,
    seq_len: int = 32,
    use_derivative: bool = True,
    eps: float = 1e-5,
) -> np.ndarray:
    """Compute baseline-normalized fractional resistance trajectory + temporal derivative.

    Uses 1/4 of seq_len for baseline tail (8 steps) and 3/4 for active sample (24 steps)
    so the encoder observes the baseline->sniff transition and full vapor kinetics.
    """
    base = np.asarray(baseline_raw, dtype=np.float32)
    samp = np.asarray(sample_raw, dtype=np.float32)
    if base.ndim != 2 or base.shape[0] == 0:
        base = np.ones((8, 32), dtype=np.float32)
    if samp.ndim != 2 or samp.shape[0] == 0:
        samp = base.copy()

    # Clean NaN/Inf defensively
    base = np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)
    samp = np.nan_to_num(samp, nan=0.0, posinf=0.0, neginf=0.0)

    mu_base = np.mean(base, axis=0, keepdims=True)
    denom = np.abs(mu_base) + eps

    n_base = seq_len // 4
    n_samp = seq_len - n_base

    # View 1: Raw absolute polymer trajectory (preserves ambient/regime chemistry like COIP)
    base_abs = _resample_2d(base, n_base)
    samp_abs = _resample_2d(samp, n_samp)
    abs_traj = np.concatenate([base_abs, samp_abs], axis=0)  # (seq_len, 32)

    # View 2: Drift-invariant fractional resistance response ΔR / R0
    base_rel = _resample_2d((base - mu_base) / denom, n_base)
    samp_rel = _resample_2d((samp - mu_base) / denom, n_samp)
    rel = np.concatenate([base_rel, samp_rel], axis=0)  # (seq_len, 32)
    rel = np.clip(rel, -10.0, 10.0)

    if not use_derivative:
        return rel.astype(np.float32)

    # View 3: Temporal adsorption/desorption kinetics Δt
    dt = np.zeros_like(rel)
    dt[1:] = rel[1:] - rel[:-1]
    return np.concatenate([abs_traj, rel, dt], axis=-1).astype(np.float32)  # (seq_len, 96)


def compute_coip_raw(baseline_raw: np.ndarray, sample_raw: np.ndarray) -> np.ndarray:
    """Exact COIP paper input: concat(baseline_raw[:14], sample_raw[:14]) -> (28, 32)."""
    base = np.nan_to_num(np.asarray(baseline_raw, dtype=np.float32), nan=0.0)
    samp = np.nan_to_num(np.asarray(sample_raw, dtype=np.float32), nan=0.0)
    b14 = _pad_or_trim(base, 14)
    s14 = _pad_or_trim(samp, 14)
    return np.concatenate([b14, s14], axis=0).astype(np.float32)


@dataclass
class ChannelStandardizer:
    """Leak-free per-channel mean/std standardizer fit strictly on training data."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 1e-5) -> "ChannelStandardizer":
        """Fit over all axes except the last channel axis."""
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

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ChannelStandardizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
        )
