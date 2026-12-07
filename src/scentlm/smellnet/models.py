"""Ultra-compact (~1.95M params) Chemistry-Grounded Scent Adapter for SmellNet + LFM3-1.7B.

Architecture:
1. `SmellNetGCMSEncoder` (~0.36M params):
   - Multi-scale 1D-CNN (k=3, 5, 9) + residual temporal conv + 2-layer BiGRU (d=128)
   - Stage 1 heads:
     * `gcms_head`: predicts L2-normalized 48-d centered GC-MS chemical vector
     * `base_head`: 50-way single-food classification
     * `mix_head`:  12-odorant mixture ratio distribution
2. `CompactPerceiverProjector` (~1.58M params):
   - Cross-attends K=8 learnable odor queries over the 64 temporal encoder states
     PLUS the predicted GC-MS chemical token (65 memory tokens total)
   - Bottleneck up-projection (192 -> 320 -> 2048) + Layer-L RMS norm alignment
   - Total trainable adapter (Encoder + Projector) ~ 1.95M params (~0.11% of LFM3-1.7B)!
3. Baselines for Stage 1 comparison:
   - `RawMLPBaseline`: simple summary-stats MLP on 4-ch MOX features
   - `ScentFormerStyleBaseline`: Transformer encoder without GC-MS alignment
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmellNetGCMSEncoder(nn.Module):
    """Compact MOX temporal encoder aligned to SmellNet's GC-MS chemical space."""

    def __init__(
        self,
        in_channels: int = 12,
        d_model: int = 128,
        gru_layers: int = 2,
        gcms_dim: int = 48,
        num_base_foods: int = 50,
        num_mix_odorants: int = 12,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = d_model
        self.gcms_dim = gcms_dim

        # Multi-scale temporal stem (short transient, medium slope, longer steady drift)
        c_branch = 48
        self.conv3 = nn.Conv1d(in_channels, c_branch, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_channels, c_branch, kernel_size=5, padding=2)
        self.conv9 = nn.Conv1d(in_channels, c_branch, kernel_size=9, padding=4)
        self.stem_proj = nn.Sequential(
            nn.Conv1d(c_branch * 3, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Residual depthwise-separable-style temporal block
        self.res_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
        )
        self.post_conv_norm = nn.LayerNorm(d_model)

        # Compact 2-layer BiGRU
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(d_model)

        # Attention pooling for global odor summary
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

        # Stage 1 multi-task supervision heads
        self.gcms_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, gcms_dim),
        )
        self.base_head = nn.Linear(d_model, num_base_foods)
        self.mix_head = nn.Linear(d_model, num_mix_odorants)

    def encode_sequence(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, T, C] -> (seq_states [B, T, d_model], pooled [B, d_model])."""
        xt = x.transpose(1, 2)  # [B, C, T]
        h = torch.cat([F.gelu(self.conv3(xt)), F.gelu(self.conv5(xt)), F.gelu(self.conv9(xt))], dim=1)
        h = self.stem_proj(h)
        h = F.gelu(h + self.res_conv(h))
        h = self.post_conv_norm(h.transpose(1, 2))  # [B, T, d_model]
        seq, _ = self.gru(h)
        seq = self.out_norm(seq + h)

        weights = torch.softmax(self.attn_pool(seq), dim=1)  # [B, T, 1]
        pooled = (seq * weights).sum(dim=1)
        return seq, pooled

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        seq, pooled = self.encode_sequence(x)
        gcms_raw = self.gcms_head(pooled)
        gcms_pred = F.normalize(gcms_raw, dim=-1, eps=1e-6)
        return {
            "seq_states": seq,
            "pooled": pooled,
            "gcms_pred": gcms_pred,
            "base_logits": self.base_head(pooled),
            "mix_logits": self.mix_head(pooled),
        }


class _CompactPerceiverBlock(nn.Module):
    def __init__(self, d_latent: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.q_norm1 = nn.LayerNorm(d_latent)
        self.kv_norm = nn.LayerNorm(d_latent)
        self.cross_attn = nn.MultiheadAttention(d_latent, nhead, dropout=dropout, batch_first=True)

        self.q_norm2 = nn.LayerNorm(d_latent)
        self.self_attn = nn.MultiheadAttention(d_latent, nhead, dropout=dropout, batch_first=True)

        self.q_norm3 = nn.LayerNorm(d_latent)
        self.ffn = nn.Sequential(
            nn.Linear(d_latent, d_latent * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_latent * 2, d_latent),
            nn.Dropout(dropout),
        )

    def forward(self, latents: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = self.q_norm1(latents)
        kv = self.kv_norm(memory)
        latents = latents + self.cross_attn(q, kv, kv, need_weights=False)[0]
        q2 = self.q_norm2(latents)
        latents = latents + self.self_attn(q2, q2, q2, need_weights=False)[0]
        latents = latents + self.ffn(self.q_norm3(latents))
        return latents


class CompactPerceiverProjector(nn.Module):
    """~1.58M-param Perceiver projector mapping MOX + GC-MS latents -> Layer-L LFM3 space."""

    def __init__(
        self,
        d_in: int = 128,
        gcms_dim: int = 48,
        num_slots: int = 8,
        d_latent: int = 192,
        nhead: int = 4,
        num_layers: int = 2,
        bottleneck: int = 320,
        d_llm: int = 2048,
        target_rms: float = 0.06,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.d_llm = d_llm

        self.mem_proj = nn.Sequential(nn.Linear(d_in, d_latent), nn.LayerNorm(d_latent))
        self.gcms_tok_proj = nn.Sequential(nn.Linear(gcms_dim, d_latent), nn.LayerNorm(d_latent))
        self.queries = nn.Parameter(torch.randn(1, num_slots, d_latent) * (1.0 / math.sqrt(d_latent)))
        self.blocks = nn.ModuleList(
            [_CompactPerceiverBlock(d_latent=d_latent, nhead=nhead, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_latent),
            nn.Linear(d_latent, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, d_llm),
        )
        # Learnable log-scale calibrated to frozen LFM3 Layer-L residual RMS
        self.log_rms_scale = nn.Parameter(torch.tensor(math.log(max(target_rms, 1e-3)), dtype=torch.float32))

    def set_target_rms(self, rms: float) -> None:
        with torch.no_grad():
            self.log_rms_scale.fill_(math.log(max(float(rms), 1e-3)))

    def forward(self, seq_states: torch.Tensor, gcms_pred: torch.Tensor) -> torch.Tensor:
        """seq_states: [B, T, d_in], gcms_pred: [B, gcms_dim] -> [B, num_slots, d_llm]."""
        bsz = seq_states.shape[0]
        mem = self.mem_proj(seq_states)  # [B, T, d_latent]
        g_tok = self.gcms_tok_proj(gcms_pred).unsqueeze(1)  # [B, 1, d_latent]
        memory = torch.cat([g_tok, mem], dim=1)  # [B, T+1, d_latent]

        latents = self.queries.expand(bsz, -1, -1)
        for blk in self.blocks:
            latents = blk(latents, memory)

        h = self.out_proj(latents)  # [B, K, d_llm]
        # RMS-normalize per token then apply learned Layer-L scale
        rms = h.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        scale = self.log_rms_scale.exp().clamp(min=0.005, max=2.0)
        return (h / rms) * scale


class ScentLM2Adapter(nn.Module):
    """End-to-end ~1.95M-param adapter wrapping Encoder + Compact Perceiver Projector."""

    def __init__(
        self,
        in_channels: int = 12,
        encoder_d_model: int = 128,
        encoder_gru_layers: int = 2,
        gcms_dim: int = 48,
        num_slots: int = 8,
        d_latent: int = 192,
        nhead: int = 4,
        num_layers: int = 2,
        bottleneck: int = 320,
        d_llm: int = 2048,
        target_rms: float = 0.06,
    ):
        super().__init__()
        self.encoder = SmellNetGCMSEncoder(
            in_channels=in_channels,
            d_model=encoder_d_model,
            gru_layers=encoder_gru_layers,
            gcms_dim=gcms_dim,
        )
        self.projector = CompactPerceiverProjector(
            d_in=encoder_d_model,
            gcms_dim=gcms_dim,
            num_slots=num_slots,
            d_latent=d_latent,
            nhead=nhead,
            num_layers=num_layers,
            bottleneck=bottleneck,
            d_llm=d_llm,
            target_rms=target_rms,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        enc_out = self.encoder(x)
        slots = self.projector(enc_out["seq_states"], enc_out["gcms_pred"])
        enc_out["odor_slots"] = slots
        return enc_out

    def count_params(self) -> dict[str, int]:
        enc_p = sum(p.numel() for p in self.encoder.parameters())
        proj_p = sum(p.numel() for p in self.projector.parameters())
        return {
            "encoder_params": enc_p,
            "projector_params": proj_p,
            "total_adapter_params": enc_p + proj_p,
        }


class RawMLPBaseline(nn.Module):
    """Simple summary-statistics MLP baseline on MOX channels (no temporal conv/GC-MS)."""

    def __init__(self, in_channels: int = 12, num_base_foods: int = 50, num_mix_odorants: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels * 4, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.base_head = nn.Linear(128, num_base_foods)
        self.mix_head = nn.Linear(128, num_mix_odorants)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # [B, T, C] -> [mean, std, min, max]
        feats = torch.cat(
            [x.mean(dim=1), x.std(dim=1), x.amin(dim=1), x.amax(dim=1)],
            dim=-1,
        )
        h = self.net(feats)
        return {"base_logits": self.base_head(h), "mix_logits": self.mix_head(h)}
