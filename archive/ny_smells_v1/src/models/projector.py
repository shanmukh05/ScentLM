"""Stage 2 Cross-Attention Perceiver Projector (Encoder Memory -> LFM3 Layer L Hidden Space).

Distills variable/fixed temporal olfactory states H [B, T, d_enc] into K learnable
olfactory latent tokens Z [B, K, hidden_size=2048], RMS-norm aligned to the target
LFM3-1.7B layer's residual stream norm to avoid activation-magnitude shock.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceiverCrossAttnBlock(nn.Module):
    def __init__(self, d_latent: int, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_latent)
        self.kv_norm = nn.LayerNorm(d_latent)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_latent,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.self_norm = nn.LayerNorm(d_latent)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_latent,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(d_latent)
        self.ffn = nn.Sequential(
            nn.Linear(d_latent, d_latent * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_latent * 2, d_latent),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = self.q_norm(queries)
        kv = self.kv_norm(memory)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        queries = queries + attn_out

        sq = self.self_norm(queries)
        self_out, _ = self.self_attn(sq, sq, sq, need_weights=False)
        queries = queries + self_out

        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries


class OlfactoryCrossAttentionProjector(nn.Module):
    def __init__(
        self,
        d_encoder: int = 256,
        d_latent: int = 512,
        d_llm: int = 2048,
        num_slots: int = 16,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        target_rms: float = 1.0,
        rms_match_scale: bool = True,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.d_llm = d_llm
        self.rms_match_scale = rms_match_scale

        self.mem_proj = nn.Sequential(
            nn.Linear(d_encoder, d_latent),
            nn.LayerNorm(d_latent),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_latent) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, num_slots, d_latent) * 0.02)
        self.blocks = nn.ModuleList(
            [
                PerceiverCrossAttnBlock(d_latent=d_latent, nhead=num_heads, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_latent)
        self.to_llm = nn.Sequential(
            nn.Linear(d_latent, d_llm),
            nn.GELU(),
            nn.Linear(d_llm, d_llm),
        )
        # Learned positive RMS scale initialized to match Layer L's empirical residual RMS
        init_scale = max(float(target_rms), 0.005)
        self.log_rms_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))

    def set_target_rms(self, target_rms: float) -> None:
        val = max(float(target_rms), 0.005)
        with torch.no_grad():
            self.log_rms_scale.fill_(math.log(val))

    def forward(self, seq_states: torch.Tensor) -> torch.Tensor:
        """Map encoder memory [B, T, d_encoder] -> LFM3 hidden vectors [B, K, d_llm]."""
        b, t, _ = seq_states.shape
        mem = self.mem_proj(seq_states) + self.pos_emb[:, :t, :]
        q = self.queries.expand(b, -1, -1)
        for blk in self.blocks:
            q = blk(q, mem)
        z = self.to_llm(self.out_norm(q))  # [B, K, d_llm]

        if self.rms_match_scale:
            rms = z.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            scale = torch.exp(self.log_rms_scale).clamp(0.005, 50.0)
            z = (z / rms) * scale
        return z
