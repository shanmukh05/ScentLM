"""Official NY Smells benchmark baselines + pretrained COIP linear probe loader."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download


# Official published linear-probe results from cvlab/new-york-smells-coip (split_objectlevel)
OFFICIAL_COIP_PUBLISHED: list[dict[str, Any]] = [
    {"model": "Chance (Official)", "scene_top1": 12.5, "material_bal": 2.0, "object_bal": 2.0},
    {"model": "COIP MLP (smellprint, paper)", "scene_top1": 32.7, "material_bal": 5.0, "object_bal": 4.8},
    {"model": "COIP MLP (raw, paper)", "scene_top1": 94.2, "material_bal": 10.4, "object_bal": 17.7},
    {"model": "COIP CNN (raw, paper)", "scene_top1": 93.2, "material_bal": 10.1, "object_bal": 18.4},
    {"model": "COIP Transformer (raw, paper)", "scene_top1": 87.4, "material_bal": 14.5, "object_bal": 16.1},
]


class MultiTaskHeads(nn.Module):
    def __init__(self, in_dim: int, num_classes: dict[str, int], dropout: float = 0.2):
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                t: nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, c))
                for t, c in num_classes.items()
            }
        )

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        return {f"logits_{t}": head(h) for t, head in self.heads.items()}


class SmellprintMLP(nn.Module):
    """Classical baseline: MLP on hand-crafted 32-d Cyranose smellprint_vector."""

    def __init__(self, in_dim: int = 32, hidden_dims=(256, 128), dropout: float = 0.2, num_classes=None):
        super().__init__()
        num_classes = num_classes or {"scene": 8, "material": 51, "object": 49}
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers)
        self.heads = MultiTaskHeads(d, num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(x)
        out = self.heads(h)
        out["features"] = h
        return out


class EnvOnlyMLP(nn.Module):
    """Confounder control: predicts labels using ONLY (temperature, humidity, pid)."""

    def __init__(self, in_dim: int = 3, hidden_dims=(64, 64), dropout: float = 0.1, num_classes=None):
        super().__init__()
        num_classes = num_classes or {"scene": 8, "material": 51, "object": 49}
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers)
        self.heads = MultiTaskHeads(d, num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(x)
        out = self.heads(h)
        out["features"] = h
        return out


class RawCNNClassifier(nn.Module):
    """End-to-end supervised 1D-CNN on raw e-nose sequences [B, T, C]."""

    def __init__(self, in_channels: int = 64, channels=(64, 128, 256), dropout: float = 0.25, num_classes=None):
        super().__init__()
        num_classes = num_classes or {"scene": 8, "material": 51, "object": 49}
        blocks: list[nn.Module] = []
        c_in = in_channels
        for c_out in channels:
            blocks += [
                nn.Conv1d(c_in, c_out, kernel_size=5, padding=2),
                nn.BatchNorm1d(c_out),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            c_in = c_out
        self.conv = nn.Sequential(*blocks)
        self.heads = MultiTaskHeads(c_in * 2, num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.conv(x.transpose(1, 2))  # [B, C, T]
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        out = self.heads(feat)
        out["features"] = feat
        return out


class RawTransformerClassifier(nn.Module):
    """End-to-end supervised pre-norm Transformer on raw e-nose sequences [B, T, C]."""

    def __init__(
        self,
        in_channels: int = 64,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        max_len: int = 64,
        num_classes=None,
    ):
        super().__init__()
        num_classes = num_classes or {"scene": 8, "material": 51, "object": 49}
        self.in_proj = nn.Sequential(nn.Linear(in_channels, d_model), nn.LayerNorm(d_model))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.heads = MultiTaskHeads(d_model, num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, t, _ = x.shape
        h = self.in_proj(x)
        cls = self.cls_token.expand(b, 1, -1)
        h = torch.cat([cls, h], dim=1) + self.pos_emb[:, : t + 1, :]
        h = self.norm(self.encoder(h)[:, 0])
        out = self.heads(h)
        out["features"] = h
        return out


class _COIPPositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 32, max_len: int = 32):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class COIPSmellTransformer(nn.Module):
    """Exact architecture matching cvlab/new-york-smells-coip transformer/model.pth."""

    def __init__(self, embed_dim: int = 128, d_model: int = 32, n_heads: int = 4, n_layers: int = 6, dim_ff: int = 128):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_encoding = _COIPPositionalEncoding(d_model, max_len=32)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=0.1,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_ln = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, embed_dim)

    def forward(self, x: torch.Tensor, return_penultimate: bool = False) -> torch.Tensor:
        cls = self.cls_token.expand(x.size(0), 1, -1)
        h = self.pos_encoding(torch.cat([cls, x], dim=1))
        h = self.out_ln(self.encoder(h)[:, 0])
        if return_penultimate:
            return F.normalize(h, p=2, dim=1)
        return F.normalize(self.output_proj(h), p=2, dim=1)


def load_pretrained_coip_transformer(
    repo_id: str = "cvlab/new-york-smells-coip",
    cache_dir: str | None = None,
) -> COIPSmellTransformer:
    """Download and load frozen olfactory weights from cvlab/new-york-smells-coip."""
    ckpt_path = hf_hub_download(repo_id=repo_id, filename="transformer/model.pth", cache_dir=cache_dir)
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = raw_ckpt.get("model", raw_ckpt.get("model_state_dict", raw_ckpt.get("state_dict", raw_ckpt)))

    smell_state = {}
    for k, v in state.items():
        for prefix in ("smell_encoder.", "module.smell_encoder.", "olfaction_encoder.", "smell.", "module.smell."):
            if k.startswith(prefix):
                smell_state[k[len(prefix) :]] = v
                break
        else:
            # Handle case where ckpt["model"] is already just the smell encoder
            if k.startswith(("cls_token", "pos_encoding.", "encoder.", "out_ln.", "output_proj.")):
                smell_state[k] = v
    model = COIPSmellTransformer()
    missing, unexpected = model.load_state_dict(smell_state, strict=False)
    if len(smell_state) == 0 or len(missing) > 4:
        raise RuntimeError(
            f"Could not match COIP smell_encoder keys. Found {len(smell_state)} keys; "
            f"sample ckpt keys={list(state.keys())[:10]}, missing={missing[:6]}"
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model
