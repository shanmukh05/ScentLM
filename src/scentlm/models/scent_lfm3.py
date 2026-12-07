"""ScentTransferLFM3: Frozen LiquidAI/LFM3-1.7B with Mid-Layer Olfactory Pre-Hook Injection.

Faithfully adapts Thought Transfer's mid-layer injection to LFM3-1.7B's 24-layer
tri-hybrid stack (`conv`, `sliding_attention`, `full_attention`):
- 100% of LFM3-1.7B weights are frozen (`requires_grad = False`).
- When `injection_layer == 0`, injects K olfactory vectors directly into `inputs_embeds`
  (standard multimodal soft-prompting baseline).
- When `injection_layer in 1..23`, registers a PyTorch `register_forward_pre_hook` on
  `llm.model.layers[injection_layer]` that overwrites the K contiguous placeholder
  token slots during prefill (`hidden_states.shape[1] > 1`) and becomes a no-op during
  single-token KV-cached decoding (`hidden_states.shape[1] == 1`).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from scentlm.models.odor_encoder import OlfactoryEncoder
from scentlm.models.projector import OlfactoryCrossAttentionProjector


class ScentTransferLFM3(nn.Module):
    def __init__(
        self,
        llm: nn.Module,
        tokenizer: Any,
        encoder: OlfactoryEncoder,
        projector: OlfactoryCrossAttentionProjector,
        injection_layer: int = 14,
    ):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.projector = projector
        self.injection_layer = int(injection_layer)

        # Strictly freeze every parameter of LFM3-1.7B
        self.llm.eval()
        for p in self.llm.parameters():
            p.requires_grad = False

        # Runtime hook state (populated strictly within context manager)
        self._pending_z: torch.Tensor | None = None
        self._pending_starts: torch.Tensor | None = None
        self._hook_handle = None
        self._register_hook()

    def _register_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

        # Register pre-hook on layers[0] when L==0 as well, so input_ids + use_cache=False
        # generation works identically across every injection depth L in 0..23.
        target_layer = self.llm.model.layers[self.injection_layer]

        def pre_hook(_module, args):
            if self._pending_z is None or self._pending_starts is None:
                return args
            hidden_states = args[0]
            if hidden_states.shape[1] <= 1:
                return args

            z = self._pending_z.to(device=hidden_states.device, dtype=hidden_states.dtype)
            starts = self._pending_starts
            k = z.shape[1]

            h = hidden_states.clone()
            batch_size = h.shape[0]
            for b in range(batch_size):
                s = int(starts[b].item())
                h[b, s : s + k, :] = z[b]
            return (h, *args[1:])

        self._hook_handle = target_layer.register_forward_pre_hook(pre_hook)

    @contextmanager
    def _injection_context(self, z: torch.Tensor | None, odor_starts: torch.Tensor | None):
        self._pending_z = z
        self._pending_starts = odor_starts
        try:
            yield
        finally:
            self._pending_z = None
            self._pending_starts = None

    def encode_odor(self, raw_odor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run raw e-nose tensor [B, T, 64] -> (seq_states, pooled, z_odor [B, K, 2048])."""
        seq_states, pooled = self.encoder.encode_sequence(raw_odor)
        z_odor = self.projector(seq_states)
        return seq_states, pooled, z_odor

    @torch.no_grad()
    def calibrate_layer_rms(self, sample_input_ids: torch.Tensor) -> float:
        """Measure the empirical residual stream RMS at `injection_layer` on text prompts."""
        captured: list[float] = []
        if self.injection_layer == 0:
            embeds = self.llm.model.embed_tokens(sample_input_ids)
            rms = float(embeds.float().pow(2).mean(dim=-1).sqrt().mean().item())
            self.projector.set_target_rms(rms)
            return rms

        def probe_hook(_module, args):
            h = args[0]
            rms = float(h.float().pow(2).mean(dim=-1).sqrt().mean().item())
            captured.append(rms)
            return args

        handle = self.llm.model.layers[self.injection_layer].register_forward_pre_hook(probe_hook)
        try:
            self.llm(input_ids=sample_input_ids, use_cache=False)
        finally:
            handle.remove()

        rms = captured[0] if captured else 1.0
        self.projector.set_target_rms(rms)
        return rms

    def forward(
        self,
        raw_odor: torch.Tensor | None,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        odor_starts: torch.Tensor | None,
        labels: torch.Tensor | None = None,
        odor_latents_override: torch.Tensor | None = None,
        skip_injection: bool = False,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        use_cache: bool = False,
    ):
        """Run forward pass through frozen LFM3-1.7B with optional olfactory injection."""
        if skip_injection:
            return self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

        if odor_latents_override is not None:
            z_odor = odor_latents_override
        else:
            assert raw_odor is not None, "Either raw_odor or odor_latents_override must be provided"
            _, _, z_odor = self.encode_odor(raw_odor)

        if self.injection_layer == 0:
            # Standard soft-prompt baseline: overwrite embeddings before Layer 0
            embeds = self.llm.model.embed_tokens(input_ids).clone()
            z = z_odor.to(device=embeds.device, dtype=embeds.dtype)
            k = z.shape[1]
            for b in range(embeds.shape[0]):
                s = int(odor_starts[b].item())
                embeds[b, s : s + k, :] = z[b]
            return self.llm(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                labels=labels,
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

        # Mid-layer injection via forward pre-hook on model.model.layers[L]
        with self._injection_context(z_odor, odor_starts):
            return self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

    @torch.no_grad()
    def generate_from_odor(
        self,
        raw_odor: torch.Tensor | None,
        prompt_ids: torch.Tensor,
        odor_start: int,
        max_new_tokens: int = 40,
        odor_latents_override: torch.Tensor | None = None,
        skip_injection: bool = False,
        repetition_penalty: float = 1.0,
    ) -> str:
        """Greedy autoregressive generation for a single prompt + olfactory sample."""
        device = next(self.llm.parameters()).device
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        prompt_ids = prompt_ids.to(device)
        attention_mask = torch.ones_like(prompt_ids, device=device)
        starts = torch.tensor([odor_start], dtype=torch.long, device=device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": False,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if repetition_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty

        # Use use_cache=False for autoregressive decoding on LFM3 + transformers 5.x to bypass
        # Lfm3Model's deprecated past_key_values/cache mismatch; the pre-hook injects cleanly
        # at layers[injection_layer] on every step for all L in 0..23.
        if skip_injection:
            gen = self.llm.generate(
                input_ids=prompt_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
            return self.tokenizer.decode(gen[0, prompt_ids.shape[1] :], skip_special_tokens=True).strip()

        if odor_latents_override is not None:
            z_odor = odor_latents_override
        else:
            assert raw_odor is not None
            if raw_odor.ndim == 2:
                raw_odor = raw_odor.unsqueeze(0)
            _, _, z_odor = self.encode_odor(raw_odor.to(device))

        with self._injection_context(z_odor, starts):
            gen = self.llm.generate(
                input_ids=prompt_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
        return self.tokenizer.decode(gen[0, prompt_ids.shape[1] :], skip_special_tokens=True).strip()

    @torch.no_grad()
    def score_candidates_batched(
        self,
        raw_odor: torch.Tensor | None,
        prompt_ids: list[int],
        odor_start: int,
        candidate_token_ids: list[list[int]],
        odor_latents_override: torch.Tensor | None = None,
        skip_injection: bool = False,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        """Compute exact length-normalized log-likelihood for each candidate answer string.

        Returns 1D tensor of shape [num_candidates] with mean log-prob per candidate token.
        """
        device = next(self.llm.parameters()).device
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        prompt_len = len(prompt_ids)

        z_single = None
        if not skip_injection:
            if odor_latents_override is not None:
                z_single = odor_latents_override
            else:
                assert raw_odor is not None
                if raw_odor.ndim == 2:
                    raw_odor = raw_odor.unsqueeze(0)
                _, _, z_single = self.encode_odor(raw_odor.to(device))

        all_scores: list[float] = []
        for c0 in range(0, len(candidate_token_ids), chunk_size):
            chunk = candidate_token_ids[c0 : c0 + chunk_size]
            seqs = [prompt_ids + cand for cand in chunk]
            max_len = max(len(s) for s in seqs)
            bsz = len(seqs)

            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            for b, s in enumerate(seqs):
                input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[b, : len(s)] = 1

            z_batch = z_single.expand(bsz, -1, -1) if z_single is not None else None
            starts = torch.full((bsz,), odor_start, dtype=torch.long, device=device)

            out = self.forward(
                raw_odor=None,
                input_ids=input_ids,
                attention_mask=attn_mask,
                odor_starts=starts,
                odor_latents_override=z_batch,
                skip_injection=skip_injection,
                use_cache=False,
            )
            # Slice ONLY candidate positions [prompt_len - 1 :] before float32 log_softmax
            # (cuts peak VRAM by ~60x on long prompts like serialized_stats!)
            cand_logits = out.logits[:, prompt_len - 1 :, :].float()
            log_probs = F.log_softmax(cand_logits, dim=-1)

            for b, cand in enumerate(chunk):
                tok_scores = [
                    float(log_probs[b, j, tok_id].item())
                    for j, tok_id in enumerate(cand)
                ]
                all_scores.append(sum(tok_scores) / max(len(tok_scores), 1))

        return torch.tensor(all_scores, dtype=torch.float32)

    @torch.no_grad()
    def logit_lens(
        self,
        raw_odor: torch.Tensor | None,
        prompt_ids: torch.Tensor,
        odor_start: int,
        top_k: int = 5,
        odor_latents_override: torch.Tensor | None = None,
        skip_injection: bool = False,
    ) -> list[dict[str, Any]]:
        """Project residual hidden states after every layer 0..23 onto LFM3's lm_head.

        Reveals the exact depth where raw chemical latents crystallize into English words.
        """
        device = next(self.llm.parameters()).device
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        prompt_ids = prompt_ids.to(device)
        attn_mask = torch.ones_like(prompt_ids, device=device)
        starts = torch.tensor([odor_start], dtype=torch.long, device=device)

        captured_layers: dict[int, torch.Tensor] = {}
        handles = []
        for idx, layer in enumerate(self.llm.model.layers):
            def make_hook(layer_i: int):
                def post_hook(_m, _inp, output):
                    h = output[0] if isinstance(output, tuple) else output
                    captured_layers[layer_i] = h[0, -1, :].detach().clone()
                return post_hook
            handles.append(layer.register_forward_hook(make_hook(idx)))

        try:
            self.forward(
                raw_odor=raw_odor.to(device) if raw_odor is not None else None,
                input_ids=prompt_ids,
                attention_mask=attn_mask,
                odor_starts=starts,
                odor_latents_override=odor_latents_override,
                skip_injection=skip_injection,
                use_cache=False,
            )
        finally:
            for h in handles:
                h.remove()

        norm = self.llm.model.embedding_norm
        lm_head = self.llm.lm_head
        layer_types = list(self.llm.config.layer_types)

        results = []
        for idx in range(len(self.llm.model.layers)):
            h = captured_layers[idx].unsqueeze(0)
            logits = lm_head(norm(h)).float()[0]
            probs = torch.softmax(logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=top_k)
            results.append(
                {
                    "layer": idx,
                    "layer_type": layer_types[idx],
                    "top_tokens": [
                        {
                            "token": self.tokenizer.decode([int(tid)]),
                            "prob": round(float(p), 5),
                        }
                        for p, tid in zip(top_p.tolist(), top_i.tolist())
                    ],
                }
            )
        return results

    def adapter_state_dict(self) -> dict[str, Any]:
        """Save ONLY trainable adapter weights (~33 MB) + metadata (never saves frozen LLM)."""
        return {
            "injection_layer": self.injection_layer,
            "encoder": self.encoder.state_dict(),
            "projector": self.projector.state_dict(),
        }

    def load_adapter_state_dict(self, state: dict[str, Any]) -> None:
        self.encoder.load_state_dict(state["encoder"])
        self.projector.load_state_dict(state["projector"])
        if int(state.get("injection_layer", self.injection_layer)) != self.injection_layer:
            self.injection_layer = int(state["injection_layer"])
            self._register_hook()
