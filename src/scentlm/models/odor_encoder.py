"""Stage 1 Raw Olfactory Temporal Encoder (Multi-Scale 1D-CNN + 2-Layer BiGRU).

Analogous to Thought Transfer's recurrent neural speech encoder:
takes baseline-normalized raw e-nose trajectories [B, T=32, C=64] (32 delta-R/R0
channels + 32 temporal derivative channels) and produces temporal hidden states
H [B, T=32, d_model=256] plus attention-pooled representations for Stage 1
multi-task pretraining (scene, material, object — strictly excluding zero-shot attrs).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.2):
        super().__init__()
        branch_ch = out_channels // 3
        rem_ch = out_channels - 2 * branch_ch
        self.conv3 = nn.Conv1d(in_channels, branch_ch, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_channels, branch_ch, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(in_channels, rem_ch, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(out_channels, out_channels)
        self.skip = (
            nn.Linear(in_channels, out_channels)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        xt = x.transpose(1, 2)  # [B, C, T]
        h = torch.cat([self.conv3(xt), self.conv5(xt), self.conv7(xt)], dim=1)
        h = h.transpose(1, 2)  # [B, T, out_channels]
        h = F.gelu(self.norm(h))
        h = self.dropout(self.proj(h))
        return h + self.skip(x)


class OlfactoryEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 64,
        d_model: int = 256,
        num_gru_layers: int = 2,
        dropout: float = 0.2,
        num_classes: dict[str, int] | None = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model

        self.stem1 = MultiScaleConvBlock(in_channels, d_model, dropout=dropout)
        self.stem2 = MultiScaleConvBlock(d_model, d_model, dropout=dropout)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_gru_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

        # Stage 1 multi-task heads (scene=8, material=51, object=49)
        num_classes = num_classes or {"scene": 8, "material": 51, "object": 49}
        self.heads = nn.ModuleDict(
            {
                task: nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(d_model, n_cls),
                )
                for task, n_cls in num_classes.items()
            }
        )

    def encode_sequence(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return temporal memory H [B, T, d_model] and pooled vector [B, d_model]."""
        h = self.stem1(x)
        h = self.stem2(h)
        gru_out, _ = self.gru(h)
        h = self.out_norm(h + gru_out)

        weights = torch.softmax(self.attn_pool(h), dim=1)  # [B, T, 1]
        pooled = (h * weights).sum(dim=1)  # [B, d_model]
        return h, pooled

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        seq_states, pooled = self.encode_sequence(x)
        out = {"seq_states": seq_states, "pooled": pooled}
        for task, head in self.heads.items():
            out[f"logits_{task}"] = head(pooled)
        return out
