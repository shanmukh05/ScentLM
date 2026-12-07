"""Frozen LiquidAI/LFM3-1.7B wrapper for ScentLM 2.0 (SmellNet, K=8 odor slots).

Uses the exact verified LFM3-1.7B mechanics:
- `use_kernels=False`, `dtype=torch.bfloat16`, 100% frozen LLM weights
- `enable_thinking=False` in chat templates for clean direct answers
- `register_forward_pre_hook` on `llm.model.layers[injection_layer]`
- Automatic Layer-L residual RMS calibration
- `use_cache=False` generation (bypasses transformers 5.x ShortConv cache mismatch)
- Memory-safe candidate-only logit slicing + 24-layer Logit Lens
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from scentlm.smellnet.models import ScentLM2Adapter

LFM3_MODEL_ID = "LiquidAI/LFM3-1.7B"
ODOR_PLACEHOLDER_TOKEN = "."


def load_frozen_lfm3(model_id: str = LFM3_MODEL_ID, device: torch.device | None = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False
    return llm, tokenizer


def build_student_prompt(
    tokenizer: Any,
    question: str,
    num_slots: int = 8,
    system_prompt: str = "You are ScentLM, an olfactory assistant grounded in electronic-nose gas sensor streams. Answer concisely and factually.",
) -> tuple[list[int], int]:
    """Build chat prompt with K contiguous placeholder tokens and return (token_ids, odor_start_idx)."""
    marker = "<<<ODOR_SLOTS>>>"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Electronic-nose signal: [{marker}]\n{question}"},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix, suffix = rendered.split(marker, 1)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    slot_tok = tokenizer.encode(ODOR_PLACEHOLDER_TOKEN, add_special_tokens=False)[0]
    odor_start = len(prefix_ids)
    prompt_ids = prefix_ids + [slot_tok] * num_slots + suffix_ids
    return prompt_ids, odor_start


def build_text_prompt(
    tokenizer: Any,
    context_text: str,
    question: str,
    system_prompt: str = "You are an olfactory food-science assistant. Answer concisely and factually.",
) -> list[int]:
    """Build text-only chat prompt (for Teacher distillation OR Classifier->Text / Serialized baselines)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{context_text}\n{question}"},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


class SmellNetLFM3(nn.Module):
    """Frozen LFM3-1.7B with ~1.90M-param SmellNet GC-MS adapter injected at Layer L."""

    def __init__(
        self,
        llm: nn.Module,
        tokenizer: Any,
        adapter: ScentLM2Adapter,
        injection_layer: int = 12,
    ):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.adapter = adapter
        self.injection_layer = int(injection_layer)

        self.llm.eval()
        for p in self.llm.parameters():
            p.requires_grad = False

        self._pending_z: torch.Tensor | None = None
        self._pending_starts: torch.Tensor | None = None
        self._hook_handle = None
        self._register_hook()

    def _register_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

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
            for b in range(h.shape[0]):
                s = int(starts[b].item())
                h[b, s : s + k, :] = z[b]
            return (h, *args[1:])

        self._hook_handle = target_layer.register_forward_pre_hook(pre_hook)

    @contextmanager
    def _injection_context(self, z: torch.Tensor | None, starts: torch.Tensor | None):
        self._pending_z = z
        self._pending_starts = starts
        try:
            yield
        finally:
            self._pending_z = None
            self._pending_starts = None

    @torch.no_grad()
    def calibrate_layer_rms(self, sample_input_ids: torch.Tensor) -> float:
        captured: list[float] = []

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

        rms = captured[0] if captured else 0.06
        self.adapter.projector.set_target_rms(rms)
        return rms

    def forward_with_odor(
        self,
        raw_odor: torch.Tensor | None,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        odor_starts: torch.Tensor | None,
        odor_slots_override: torch.Tensor | None = None,
        skip_injection: bool = False,
        output_hidden_states: bool = False,
    ) -> tuple[Any, dict[str, torch.Tensor] | None]:
        if skip_injection:
            out = self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=output_hidden_states,
                use_cache=False,
            )
            return out, None

        enc_out = None
        if odor_slots_override is not None:
            z_odor = odor_slots_override
        else:
            assert raw_odor is not None
            enc_out = self.adapter(raw_odor)
            z_odor = enc_out["odor_slots"]

        with self._injection_context(z_odor, odor_starts):
            out = self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=output_hidden_states,
                use_cache=False,
            )
        return out, enc_out

    @torch.no_grad()
    def generate_text(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 48,
        raw_odor: torch.Tensor | None = None,
        odor_start: int | None = None,
        odor_slots_override: torch.Tensor | None = None,
        skip_injection: bool = False,
    ) -> str:
        """Greedy decoding using exact `use_cache=False` workaround for LFM3."""
        device = next(self.llm.parameters()).device
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        mask = torch.ones_like(inp)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": False,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if skip_injection:
            gen = self.llm.generate(input_ids=inp, attention_mask=mask, **gen_kwargs)
            return self.tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=True).strip()

        assert odor_start is not None
        if odor_slots_override is not None:
            z = odor_slots_override
        else:
            assert raw_odor is not None
            if raw_odor.ndim == 2:
                raw_odor = raw_odor.unsqueeze(0)
            z = self.adapter(raw_odor.to(device))["odor_slots"]
        starts = torch.tensor([odor_start], dtype=torch.long, device=device)
        with self._injection_context(z, starts):
            gen = self.llm.generate(input_ids=inp, attention_mask=mask, **gen_kwargs)
        return self.tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=True).strip()

    @torch.no_grad()
    def score_candidates(
        self,
        prompt_ids: list[int],
        candidate_token_ids: list[list[int]],
        raw_odor: torch.Tensor | None = None,
        odor_start: int | None = None,
        odor_slots_override: torch.Tensor | None = None,
        skip_injection: bool = False,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        """Length-normalized candidate log-likelihoods with OOM-safe candidate-only logit slicing."""
        device = next(self.llm.parameters()).device
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        prompt_len = len(prompt_ids)

        z_single = None
        if not skip_injection:
            if odor_slots_override is not None:
                z_single = odor_slots_override
            else:
                assert raw_odor is not None
                if raw_odor.ndim == 2:
                    raw_odor = raw_odor.unsqueeze(0)
                z_single = self.adapter(raw_odor.to(device))["odor_slots"]

        scores = []
        for start in range(0, len(candidate_token_ids), chunk_size):
            chunk = candidate_token_ids[start : start + chunk_size]
            seqs = [prompt_ids + c for c in chunk]
            max_len = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                mask[i, : len(s)] = 1

            if skip_injection:
                out = self.llm(input_ids=inp, attention_mask=mask, use_cache=False)
            else:
                assert odor_start is not None and z_single is not None
                z_rep = z_single.expand(len(seqs), -1, -1)
                starts = torch.full((len(seqs),), odor_start, dtype=torch.long, device=device)
                with self._injection_context(z_rep, starts):
                    out = self.llm(input_ids=inp, attention_mask=mask, use_cache=False)

            # Slice ONLY candidate positions before casting to float32 -> 60x less VRAM!
            cand_logits = out.logits[:, prompt_len - 1 :, :].float()
            log_probs = F.log_softmax(cand_logits, dim=-1)
            for i, c in enumerate(chunk):
                if not c:
                    scores.append(-1e9)
                    continue
                tok_ids = torch.tensor(c, dtype=torch.long, device=device)
                lp = log_probs[i, : len(c), :].gather(-1, tok_ids.unsqueeze(-1)).squeeze(-1)
                scores.append(float(lp.mean().item()))

        return torch.tensor(scores, dtype=torch.float32)

    @torch.no_grad()
    def logit_lens(
        self,
        raw_odor: torch.Tensor,
        prompt_ids: list[int],
        odor_start: int,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Project final prompt hidden state at every LFM3 layer (0..24) through embedding_norm + lm_head."""
        device = next(self.llm.parameters()).device
        if raw_odor.ndim == 2:
            raw_odor = raw_odor.unsqueeze(0)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        mask = torch.ones_like(inp)
        starts = torch.tensor([odor_start], dtype=torch.long, device=device)

        out, _ = self.forward_with_odor(
            raw_odor=raw_odor.to(device),
            input_ids=inp,
            attention_mask=mask,
            odor_starts=starts,
            output_hidden_states=True,
        )
        norm = getattr(self.llm.model, "embedding_norm", None) or getattr(self.llm.model, "norm", None)
        lm_head = self.llm.lm_head
        layer_types = getattr(self.llm.config, "layer_types", [])

        trace = []
        for idx, h in enumerate(out.hidden_states):
            last_h = h[0, -1, :]
            if norm is not None:
                last_h = norm(last_h)
            logits = lm_head(last_h).float()
            probs = torch.softmax(logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=top_k)
            ltype = "embed" if idx == 0 else (layer_types[idx - 1] if idx - 1 < len(layer_types) else "layer")
            trace.append(
                {
                    "layer": idx,
                    "layer_type": ltype,
                    "top_tokens": [
                        {"token": self.tokenizer.decode([int(ti)]).strip() or repr(self.tokenizer.decode([int(ti)])), "prob": round(float(tp), 4)}
                        for tp, ti in zip(top_p.cpu().tolist(), top_i.cpu().tolist())
                    ],
                }
            )
        return trace
