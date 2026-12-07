#!/usr/bin/env python3
"""Generate clean, minimal, publication-grade SVG + 2x PNG blog diagrams in docs/diagrams/."""

from __future__ import annotations

import subprocess
from pathlib import Path


FONT = "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', Roboto, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

LFM3_TYPES = [
    "conv", "conv", "full", "conv", "sliding", "conv",
    "full", "conv", "sliding", "conv", "full", "conv",
    "sliding", "conv", "full", "conv", "sliding", "conv",
    "full", "conv", "sliding", "conv", "full", "conv",
]


def diagram_01_pipeline() -> tuple[str, int, int]:
    W, H = 1280, 500
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#F1F5F9"/>
    </linearGradient>
    <linearGradient id="gEmerald" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#10B981"/>
      <stop offset="100%" stop-color="#059669"/>
    </linearGradient>
    <linearGradient id="gBlue" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#2563EB"/>
    </linearGradient>
    <linearGradient id="gAmber" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F59E0B"/>
      <stop offset="100%" stop-color="#D97706"/>
    </linearGradient>
    <filter id="shadow" x="-10%" y="-10%" width="120%" height="125%">
      <feDropShadow dx="0" dy="6" stdDeviation="10" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <marker id="arrowSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#D97706"/>
    </marker>
  </defs>

  <!-- Canvas -->
  <rect width="{W}" height="{H}" rx="20" fill="url(#bg1)"/>

  <!-- Clean Title -->
  <text x="52" y="54" font-family="{FONT}" font-size="25" font-weight="800" fill="#0F172A">Scent Transfer: Teaching a Frozen LLM to Smell</text>
  <text x="52" y="80" font-family="{FONT}" font-size="14" fill="#64748B">Raw 32-channel electronic-nose signals injected directly into an intermediate layer of LiquidAI/LFM3-1.7B</text>

  <!-- STEP 1: Raw E-Nose -->
  <g filter="url(#shadow)">
    <rect x="52" y="122" width="248" height="295" rx="18" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <rect x="72" y="142" width="76" height="24" rx="12" fill="#E0F2FE"/>
  <text x="110" y="158" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#0369A1">STEP 1</text>
  <text x="72" y="196" font-family="{FONT}" font-size="19" font-weight="700" fill="#0F172A">Raw E-Nose Sniff</text>
  <text x="72" y="218" font-family="{FONT}" font-size="12.5" fill="#64748B">Cyranose 320 · 32 polymer sensors</text>

  <!-- Stylized Mini Waveform Visual -->
  <rect x="72" y="238" width="208" height="102" rx="12" fill="#0F172A"/>
  <line x1="126" y1="246" x2="126" y2="332" stroke="#38BDF8" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.7"/>
  <text x="82" y="256" font-family="{MONO}" font-size="9" fill="#94A3B8">BASE</text>
  <text x="134" y="256" font-family="{MONO}" font-size="9" fill="#38BDF8">ACTIVE SNIFF</text>
  <path d="M 80 302 L 122 301 C 142 300 155 262 182 268 C 208 274 235 280 270 282" fill="none" stroke="#34D399" stroke-width="2.6" stroke-linecap="round"/>
  <path d="M 80 306 L 122 305 C 146 304 162 282 192 288 C 222 294 245 292 270 295" fill="none" stroke="#38BDF8" stroke-width="2.2" stroke-linecap="round" opacity="0.9"/>
  <path d="M 80 310 L 122 311 C 145 312 164 326 196 320 C 224 314 246 312 270 310" fill="none" stroke="#FBBF24" stroke-width="2.0" stroke-linecap="round" opacity="0.85"/>
  <path d="M 80 298 L 122 299 C 144 297 166 274 195 278 C 224 282 246 286 270 288" fill="none" stroke="#A78BFA" stroke-width="1.8" stroke-linecap="round" opacity="0.75"/>

  <text x="72" y="368" font-family="{MONO}" font-size="11.5" font-weight="600" fill="#334155">Dual-View Signal</text>
  <text x="72" y="388" font-family="{FONT}" font-size="12" fill="#64748B">Raw absolute + ΔR/R₀ + Δt</text>

  <!-- STEP 2: Trainable Adapter -->
  <g filter="url(#shadow)">
    <rect x="358" y="122" width="256" height="295" rx="18" fill="#FFFFFF" stroke="#10B981" stroke-width="2"/>
  </g>
  <rect x="378" y="142" width="128" height="24" rx="12" fill="#D1FAE5"/>
  <text x="442" y="158" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#047857">STEP 2 · TRAINABLE</text>
  <text x="378" y="196" font-family="{FONT}" font-size="19" font-weight="700" fill="#0F172A">Olfactory Adapter</text>
  <text x="378" y="218" font-family="{FONT}" font-size="12.5" fill="#64748B">Only ~13M params (~0.75% of LLM)</text>

  <rect x="378" y="238" width="216" height="62" rx="12" fill="#ECFDF5" stroke="#A7F3D0" stroke-width="1.2"/>
  <text x="394" y="264" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#065F46">Stage 1 · Temporal Encoder</text>
  <text x="394" y="284" font-family="{FONT}" font-size="11.5" fill="#047857">Multi-scale 1D-CNN + BiGRU</text>

  <line x1="486" y1="300" x2="486" y2="322" stroke="#059669" stroke-width="2.2" marker-end="url(#arrowSlate)"/>

  <rect x="378" y="326" width="216" height="68" rx="12" fill="#FEF3C7" stroke="#FCD34D" stroke-width="1.5"/>
  <text x="394" y="352" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#92400E">Stage 2 · Perceiver Projector</text>
  <text x="394" y="372" font-family="{FONT}" font-size="11.5" fill="#B45309">Cross-Attn → 16 odor vectors</text>

  <!-- STEP 3: Frozen LFM3-1.7B -->
  <g filter="url(#shadow)">
    <rect x="676" y="122" width="256" height="295" rx="18" fill="#0F172A" stroke="#334155" stroke-width="2"/>
  </g>
  <rect x="696" y="142" width="128" height="24" rx="12" fill="#1E293B" stroke="#38BDF8" stroke-width="1"/>
  <text x="760" y="158" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#38BDF8">STEP 3 · FROZEN</text>
  <text x="696" y="196" font-family="{FONT}" font-size="19" font-weight="700" fill="#F8FAFC">LFM3-1.7B</text>
  <text x="696" y="218" font-family="{FONT}" font-size="12.5" fill="#94A3B8">100% frozen · 24 tri-hybrid layers</text>

  <!-- Mini Layer Stack inside LFM3 card -->
  <rect x="696" y="238" width="216" height="44" rx="10" fill="#1E293B" stroke="#475569"/>
  <text x="804" y="264" text-anchor="middle" font-family="{MONO}" font-size="12" fill="#CBD5E1">Layers 0 … L−1  (Text)</text>

  <rect x="696" y="294" width="216" height="46" rx="10" fill="url(#gAmber)"/>
  <text x="804" y="315" text-anchor="middle" font-family="{MONO}" font-size="12" font-weight="800" fill="#0F172A">HOOK @ LAYER L</text>
  <text x="804" y="331" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="600" fill="#451A03">Injects 16 odor hidden states</text>

  <rect x="696" y="352" width="216" height="44" rx="10" fill="#1D4ED8" fill-opacity="0.35" stroke="#38BDF8" stroke-width="1.4"/>
  <text x="804" y="378" text-anchor="middle" font-family="{MONO}" font-size="12" font-weight="600" fill="#E0F2FE">Layers L … 23  (Fusion)</text>

  <!-- STEP 4: Semantic Reasoning -->
  <g filter="url(#shadow)">
    <rect x="990" y="122" width="238" height="295" rx="18" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <rect x="1010" y="142" width="84" height="24" rx="12" fill="#EDE9FE"/>
  <text x="1052" y="158" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#6D28D9">STEP 4</text>
  <text x="1010" y="196" font-family="{FONT}" font-size="19" font-weight="700" fill="#0F172A">Smell Reasoning</text>
  <text x="1010" y="218" font-family="{FONT}" font-size="12.5" fill="#64748B">No discrete label bottleneck</text>

  <rect x="1010" y="238" width="198" height="68" rx="12" fill="#F8FAFC" stroke="#E2E8F0"/>
  <text x="1024" y="260" font-family="{MONO}" font-size="10" font-weight="700" fill="#0284C7">SUPERVISED BENCHMARKS</text>
  <text x="1024" y="280" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#0F172A">Scene · Material · Object</text>
  <text x="1024" y="296" font-family="{FONT}" font-size="11" fill="#64748B">Matches NY Smells COIP</text>

  <rect x="1010" y="320" width="198" height="76" rx="12" fill="#F5F3FF" stroke="#C4B5FD" stroke-width="1.4"/>
  <text x="1024" y="342" font-family="{MONO}" font-size="10" font-weight="700" fill="#7C3AED">ZERO-SHOT TRANSFER</text>
  <text x="1024" y="362" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#1E1B4B">Indoors? Biotic? Mixture?</text>
  <text x="1024" y="380" font-family="{FONT}" font-size="11" fill="#6D28D9">Never seen in training!</text>

  <!-- Clean Connecting Arrows -->
  <path d="M 300 270 L 350 270" fill="none" stroke="#475569" stroke-width="3" marker-end="url(#arrowSlate)"/>
  <path d="M 594 360 C 638 360 638 317 688 317" fill="none" stroke="#D97706" stroke-width="3.5" marker-end="url(#arrowAmber)"/>
  <path d="M 932 270 L 982 270" fill="none" stroke="#475569" stroke-width="3" marker-end="url(#arrowSlate)"/>

  <!-- Footer Strip -->
  <text x="52" y="464" font-family="{MONO}" font-size="11.5" fill="#64748B">Dataset: cvlab/new-york-smells (6,934 raw recordings)   ·   Compute: Modal NVIDIA L4   ·   Tracking: Weights &amp; Biases</text>
</svg>
"""
    return svg, W, H


def diagram_02_lfm3_hook() -> tuple[str, int, int]:
    W, H = 1320, 680

    # Build the 24 crisp layer pills for LFM3-1.7B (bottom=L0 to top=L23, cleanly below LM Head bar)
    layer_pills = []
    start_y = 578
    step_y = 17.4
    for idx, ltype in enumerate(LFM3_TYPES):
        y = start_y - idx * step_y
        if idx == 14:
            fill, stroke, txt = "#F59E0B", "#B45309", "#0F172A"
            label = f"L14 · FULL ATTENTION  ←  ODOR INJECTION HOOK"
        elif ltype == "full":
            fill, stroke, txt = "#DBEAFE", "#3B82F6", "#1E40AF"
            label = f"L{idx:02d} · Full Attention"
        elif ltype == "sliding":
            fill, stroke, txt = "#EDE9FE", "#8B5CF6", "#5B21B6"
            label = f"L{idx:02d} · Sliding Attn"
        else:
            fill, stroke, txt = "#F1F5F9", "#CBD5E1", "#64748B"
            label = f"L{idx:02d} · ShortConv"

        h = 16.5 if idx == 14 else 14.0
        ry = y - (1.2 if idx == 14 else 0)
        fw = "800" if idx == 14 else ("700" if ltype == "full" else "500")
        layer_pills.append(
            f'<rect x="525" y="{ry:.1f}" width="320" height="{h}" rx="4.5" fill="{fill}" stroke="{stroke}" stroke-width="{2 if idx == 14 else 1}"/>'
            f'<text x="538" y="{ry + h - 3.6:.1f}" font-family="{MONO}" font-size="{10.0 if idx == 14 else 9.0}" font-weight="{fw}" fill="{txt}">{label}</text>'
        )
    layers_svg = "\n  ".join(layer_pills)
    l14_y = start_y - 14 * step_y + 7

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#F1F5F9"/>
    </linearGradient>
    <filter id="sh2" x="-10%" y="-10%" width="120%" height="125%">
      <feDropShadow dx="0" dy="6" stdDeviation="10" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <marker id="arrE" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#059669"/>
    </marker>
    <marker id="arrA" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#D97706"/>
    </marker>
    <marker id="arrB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2563EB"/>
    </marker>
  </defs>

  <rect width="{W}" height="{H}" rx="20" fill="url(#bg2)"/>

  <!-- Title -->
  <text x="48" y="48" font-family="{FONT}" font-size="24" font-weight="800" fill="#0F172A">Where &amp; How the Olfactory Adapter Hooks into LFM3-1.7B</text>
  <text x="48" y="72" font-family="{FONT}" font-size="13.5" fill="#64748B">Forward pre-hook injects 16 odor hidden states directly into LFM3's 24-layer tri-hybrid residual stream (100% frozen LLM)</text>

  <!-- LEFT CARD: Trainable Olfactory Adapter -->
  <g filter="url(#sh2)">
    <rect x="48" y="106" width="350" height="524" rx="18" fill="#FFFFFF" stroke="#10B981" stroke-width="2"/>
  </g>
  <rect x="70" y="126" width="176" height="24" rx="12" fill="#D1FAE5"/>
  <text x="158" y="142" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#047857">TRAINABLE ADAPTER (~13M)</text>

  <!-- Node 1 -->
  <rect x="70" y="170" width="306" height="74" rx="12" fill="#F0F9FF" stroke="#7DD3FC" stroke-width="1.3"/>
  <text x="88" y="198" font-family="{FONT}" font-size="15" font-weight="700" fill="#0C4A6E">1. Raw E-Nose Waveform</text>
  <text x="88" y="222" font-family="{MONO}" font-size="11.5" fill="#0369A1">[B, 32 steps, 96 ch]  (Abs + ΔR/R₀ + Δt)</text>

  <line x1="223" y1="244" x2="223" y2="274" stroke="#059669" stroke-width="2.5" marker-end="url(#arrE)"/>

  <!-- Node 2 -->
  <rect x="70" y="280" width="306" height="80" rx="12" fill="#ECFDF5" stroke="#6EE7B7" stroke-width="1.3"/>
  <text x="88" y="308" font-family="{FONT}" font-size="15" font-weight="700" fill="#064E3B">2. Temporal Odor Encoder</text>
  <text x="88" y="330" font-family="{FONT}" font-size="12.5" fill="#047857">Multi-scale 1D-CNN + 2-Layer BiGRU</text>
  <text x="88" y="348" font-family="{MONO}" font-size="11" fill="#059669">Memory H ∈ ℝ^(B × 32 × 256)</text>

  <line x1="223" y1="360" x2="223" y2="390" stroke="#059669" stroke-width="2.5" marker-end="url(#arrE)"/>

  <!-- Node 3 -->
  <rect x="70" y="396" width="306" height="86" rx="12" fill="#ECFDF5" stroke="#10B981" stroke-width="1.6"/>
  <text x="88" y="424" font-family="{FONT}" font-size="15" font-weight="700" fill="#064E3B">3. Perceiver Cross-Attention</text>
  <text x="88" y="446" font-family="{FONT}" font-size="12.5" fill="#047857">16 learnable odor queries attend to H</text>
  <text x="88" y="465" font-family="{MONO}" font-size="11" fill="#059669">Projects to [B, 16, 2048]</text>

  <line x1="223" y1="482" x2="223" y2="512" stroke="#D97706" stroke-width="2.5" marker-end="url(#arrA)"/>

  <!-- Node 4 -->
  <rect x="70" y="518" width="306" height="86" rx="12" fill="#FEF3C7" stroke="#F59E0B" stroke-width="2"/>
  <text x="88" y="546" font-family="{FONT}" font-size="15" font-weight="700" fill="#78350F">4. Layer-L RMS Scaling</text>
  <text x="88" y="568" font-family="{FONT}" font-size="12.5" fill="#92400E">Matches frozen residual stream norm</text>
  <text x="88" y="587" font-family="{MONO}" font-size="11" font-weight="700" fill="#B45309">e.g. target_rms(L14) = 0.080</text>

  <!-- CENTER CARD: Frozen LFM3-1.7B 24-Layer Tri-Hybrid Stack -->
  <g filter="url(#sh2)">
    <rect x="495" y="106" width="380" height="524" rx="18" fill="#FFFFFF" stroke="#475569" stroke-width="2"/>
  </g>
  <text x="525" y="128" font-family="{MONO}" font-size="11.5" font-weight="700" fill="#334155">FROZEN LFM3-1.7B (24 LAYERS · BOTTOM → TOP)</text>

  <!-- 24 Layer Stack -->
  {layers_svg}

  <!-- Input token strip at bottom -->
  <rect x="525" y="601" width="320" height="22" rx="6" fill="#0F172A"/>
  <text x="685" y="616" text-anchor="middle" font-family="{MONO}" font-size="10" fill="#E2E8F0">Prompt: [User] [16 odor slots] [Question?] ↑</text>

  <!-- Output token bar at top -->
  <rect x="525" y="138" width="320" height="22" rx="6" fill="#0F172A"/>
  <text x="685" y="153" text-anchor="middle" font-family="{MONO}" font-size="10" font-weight="700" fill="#34D399">↑ LM Head → "Scene: dining hall · Material: bread"</text>

  <!-- Dramatic Curved Injection Arrow from Adapter Node 4 -> Layer 14 -->
  <path d="M 376 560 C 452 560 442 {l14_y:.1f} 517 {l14_y:.1f}" fill="none" stroke="#D97706" stroke-width="4" marker-end="url(#arrA)"/>
  <rect x="394" y="424" width="114" height="36" rx="8" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.5"/>
  <text x="451" y="440" text-anchor="middle" font-family="{MONO}" font-size="10" font-weight="700" fill="#92400E">Pre-Hook</text>
  <text x="451" y="453" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="#B45309">[B, 16, 2048]</text>

  <!-- RIGHT COLUMN: 3 Crisp Explanatory Cards -->
  <!-- Card A: How the Hook Works -->
  <g filter="url(#sh2)">
    <rect x="920" y="106" width="352" height="176" rx="18" fill="#FFFFFF" stroke="#F59E0B" stroke-width="1.8"/>
  </g>
  <text x="944" y="138" font-family="{FONT}" font-size="16" font-weight="700" fill="#0F172A">Inside the Pre-Hook</text>
  <rect x="944" y="152" width="304" height="72" rx="10" fill="#0F172A"/>
  <text x="958" y="175" font-family="{MONO}" font-size="11.5" fill="#94A3B8"># Prefill only (seq_len &gt; 1)</text>
  <text x="958" y="194" font-family="{MONO}" font-size="11.5" fill="#FBBF24">h = hidden_states.clone()</text>
  <text x="958" y="213" font-family="{MONO}" font-size="11.5" fill="#34D399">h[:, start:start+16] = z_odor</text>
  <text x="944" y="246" font-family="{FONT}" font-size="12.5" fill="#475569">During decode (seq_len = 1), the hook is a</text>
  <text x="944" y="264" font-family="{FONT}" font-size="12.5" fill="#475569">no-op — KV cache retains the smell vectors.</text>

  <!-- Card B: Why Tri-Hybrid Depth Matters -->
  <g filter="url(#sh2)">
    <rect x="920" y="302" width="352" height="164" rx="18" fill="#FFFFFF" stroke="#3B82F6" stroke-width="1.8"/>
  </g>
  <text x="944" y="334" font-family="{FONT}" font-size="16" font-weight="700" fill="#0F172A">Why Injection Depth Matters</text>

  <circle cx="954" cy="364" r="6" fill="#CBD5E1" stroke="#64748B"/>
  <text x="970" y="368" font-family="{FONT}" font-size="13" fill="#334155"><tspan font-weight="700">ShortConv (k=7):</tspan> local 7-token reach only</text>

  <circle cx="954" cy="396" r="6" fill="#DDD6FE" stroke="#7C3AED"/>
  <text x="970" y="400" font-family="{FONT}" font-size="13" fill="#334155"><tspan font-weight="700">Sliding Attn:</tspan> medium-range token mixing</text>

  <circle cx="954" cy="428" r="6" fill="#BFDBFE" stroke="#2563EB"/>
  <text x="970" y="432" font-family="{FONT}" font-size="13" fill="#0F172A"><tspan font-weight="700" fill="#1D4ED8">Full Attention:</tspan> global cross-modal hubs!</text>
  <text x="970" y="451" font-family="{FONT}" font-size="11.5" fill="#64748B">Answer tokens attend straight back to odor slots.</text>

  <!-- Card C: Frozen Guarantee -->
  <g filter="url(#sh2)">
    <rect x="920" y="486" width="352" height="144" rx="18" fill="#0F172A" stroke="#334155" stroke-width="1.5"/>
  </g>
  <text x="944" y="518" font-family="{FONT}" font-size="16" font-weight="700" fill="#F8FAFC">Zero LLM Fine-Tuning</text>
  <text x="944" y="544" font-family="{FONT}" font-size="13" fill="#CBD5E1">• All 1.73B LFM3 weights stay frozen</text>
  <text x="944" y="568" font-family="{FONT}" font-size="13" fill="#CBD5E1">• Gradients flow back through L23 → L</text>
  <text x="944" y="592" font-family="{FONT}" font-size="13" fill="#34D399">• Preserves 100% of world knowledge</text>
  <text x="944" y="614" font-family="{FONT}" font-size="12" fill="#94A3B8">  for zero-shot reasoning on unseen prompts</text>

  <!-- Connector from L14 to Card A -->
  <path d="M 845 {l14_y:.1f} C 885 {l14_y:.1f} 885 190 912 190" fill="none" stroke="#F59E0B" stroke-width="2.2" stroke-dasharray="5 4" marker-end="url(#arrA)"/>
</svg>
"""
    return svg, W, H


def diagram_03_firewall() -> tuple[str, int, int]:
    W, H = 1280, 480
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg3" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#F1F5F9"/>
    </linearGradient>
    <filter id="sh3" x="-10%" y="-10%" width="120%" height="125%">
      <feDropShadow dx="0" dy="6" stdDeviation="10" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#475569"/>
    </marker>
  </defs>

  <rect width="{W}" height="{H}" rx="20" fill="url(#bg3)"/>

  <text x="52" y="52" font-family="{FONT}" font-size="24" font-weight="800" fill="#0F172A">Evaluation &amp; Zero-Shot Verification Protocol</text>
  <text x="52" y="76" font-family="{FONT}" font-size="13.5" fill="#64748B">How we prove LFM3-1.7B genuinely reads raw chemistry rather than guessing from text priors</text>

  <!-- LEFT: Training Labels Only -->
  <g filter="url(#sh3)">
    <rect x="52" y="114" width="320" height="314" rx="18" fill="#FFFFFF" stroke="#059669" stroke-width="2"/>
  </g>
  <rect x="74" y="136" width="150" height="24" rx="12" fill="#D1FAE5"/>
  <text x="149" y="152" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#047857">TRAINING ONLY SEES</text>
  <text x="74" y="190" font-family="{FONT}" font-size="18" font-weight="700" fill="#0F172A">3 Supervised Targets</text>

  <rect x="74" y="212" width="276" height="52" rx="12" fill="#ECFDF5" stroke="#A7F3D0"/>
  <text x="92" y="236" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#065F46">Scene (8 classes)</text>
  <text x="92" y="254" font-family="{FONT}" font-size="11.5" fill="#047857">dining hall, library, outdoors…</text>

  <rect x="74" y="276" width="276" height="52" rx="12" fill="#ECFDF5" stroke="#A7F3D0"/>
  <text x="92" y="300" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#065F46">Material (51 classes)</text>
  <text x="92" y="318" font-family="{FONT}" font-size="11.5" fill="#047857">steel, timber, foliage, bread…</text>

  <rect x="74" y="340" width="276" height="52" rx="12" fill="#ECFDF5" stroke="#A7F3D0"/>
  <text x="92" y="364" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#065F46">Object (49 classes)</text>
  <text x="92" y="382" font-family="{FONT}" font-size="11.5" fill="#047857">coffee/tea, pizza, book, shrub…</text>

  <!-- CENTER: Zero-Shot Firewall Divider -->
  <line x1="432" y1="110" x2="432" y2="434" stroke="#DC2626" stroke-width="3" stroke-dasharray="9 7"/>
  <rect x="380" y="244" width="104" height="48" rx="10" fill="#FEE2E2" stroke="#DC2626" stroke-width="2"/>
  <text x="432" y="264" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="800" fill="#991B1B">ZERO-SHOT</text>
  <text x="432" y="280" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="800" fill="#991B1B">FIREWALL</text>

  <!-- RIGHT: 3 Clean Verification Pillars -->
  <!-- Pillar 1 -->
  <g filter="url(#sh3)">
    <rect x="506" y="114" width="722" height="92" rx="16" fill="#FFFFFF" stroke="#3B82F6" stroke-width="1.8"/>
  </g>
  <rect x="528" y="132" width="150" height="24" rx="12" fill="#DBEAFE"/>
  <text x="603" y="148" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="#1D4ED8">1 · PAPER BENCHMARKS</text>
  <text x="528" y="184" font-family="{FONT}" font-size="14.5" font-weight="600" fill="#0F172A">Compare apples-to-apples against Smellprint MLP, Raw CNN, Raw Transformer &amp; Official COIP</text>

  <!-- Pillar 2 -->
  <g filter="url(#sh3)">
    <rect x="506" y="224" width="722" height="96" rx="16" fill="#FFFFFF" stroke="#8B5CF6" stroke-width="1.8"/>
  </g>
  <rect x="528" y="242" width="218" height="24" rx="12" fill="#EDE9FE"/>
  <text x="637" y="258" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="#6D28D9">2 · BLIND ZERO-SHOT TRANSFER</text>
  <text x="528" y="290" font-family="{FONT}" font-size="14" font-weight="600" fill="#0F172A">Held-out labels never trained on:  Indoors/Outdoors · Biotic/Abiotic · Composition · Form</text>
  <text x="528" y="309" font-family="{FONT}" font-size="12" fill="#64748B">Plus Logit Lens emergence (L0 → L23) and Latent Scent Mixing between two NYC smells</text>

  <!-- Pillar 3 -->
  <g filter="url(#sh3)">
    <rect x="506" y="338" width="722" height="90" rx="16" fill="#FEF2F2" stroke="#EF4444" stroke-width="1.8"/>
  </g>
  <rect x="528" y="356" width="174" height="24" rx="12" fill="#FEE2E2"/>
  <text x="615" y="372" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="#B91C1C">3 · SANITY KILL-SWITCHES</text>
  <text x="528" y="406" font-family="{FONT}" font-size="14.5" font-weight="600" fill="#7F1D1D">Shuffled-Smell · Text-Only Prior · Serialized Numbers · Env-Only (Temp/RH/PID) · Session Drift</text>
</svg>
"""
    return svg, W, H


def svg_to_png_chrome(svg_path: Path, png_path: Path, width: int, height: int):
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    html_wrap = svg_path.with_suffix(".tmp.html")
    html_wrap.write_text(
        f"""<!doctype html><html><body style="margin:0;padding:0;background:transparent;overflow:hidden;">
        {svg_path.read_text()}
        </body></html>"""
    )
    try:
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={width},{height}",
                f"--screenshot={png_path}",
                f"file://{html_wrap}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        html_wrap.unlink(missing_ok=True)


def main():
    out_dir = Path(__file__).resolve().parents[1] / "docs" / "diagrams"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("01_end_to_end_pipeline", diagram_01_pipeline),
        ("02_lfm3_adapter_injection", diagram_02_lfm3_hook),
        ("03_training_and_benchmark_flow", diagram_03_firewall),
    ]
    for stem, builder in specs:
        svg_str, w, h = builder()
        svg_p = out_dir / f"{stem}.svg"
        png_p = out_dir / f"{stem}.png"
        svg_p.write_text(svg_str)
        svg_to_png_chrome(svg_p, png_p, w, h)
        print(f"Generated clean blog diagram: {svg_p.name} + {png_p.name} ({w}x{h} @2x)")


if __name__ == "__main__":
    main()
