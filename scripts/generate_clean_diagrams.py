#!/usr/bin/env python3
"""Generate clean, minimal, publication-grade SVG + 2x PNG blog diagrams for ScentLM 2.0 (SmellNet)."""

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
    """Clean 4-step end-to-end ScentLM 2.0 pipeline (1.90M adapter + GC-MS + Frozen LFM3-1.7B)."""
    W, H = 1280, 500
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#F1F5F9"/>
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

  <rect width="{W}" height="{H}" rx="20" fill="url(#bg1)"/>

  <!-- Title -->
  <text x="52" y="54" font-family="{FONT}" font-size="25" font-weight="800" fill="#0F172A">ScentLM 2.0: Chemistry-Grounded Scent Transfer into Frozen LFM3-1.7B</text>
  <text x="52" y="80" font-family="{FONT}" font-size="14" fill="#64748B">Raw 4-channel SmellNet MOX streams aligned to GC-MS molecular space and injected via a 1.90M-param adapter (0.11% of LLM)</text>

  <!-- STEP 1: Raw MOX -->
  <g filter="url(#shadow)">
    <rect x="52" y="120" width="248" height="304" rx="18" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <rect x="72" y="140" width="76" height="24" rx="12" fill="#E0F2FE"/>
  <text x="110" y="156" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#0369A1">STEP 1</text>
  <text x="72" y="194" font-family="{FONT}" font-size="19" font-weight="700" fill="#0F172A">Raw MOX E-Nose</text>
  <text x="72" y="216" font-family="{FONT}" font-size="12.5" fill="#64748B">SmellNet · 4 shared gas channels</text>

  <rect x="72" y="236" width="208" height="104" rx="12" fill="#0F172A"/>
  <text x="84" y="256" font-family="{MONO}" font-size="9.5" fill="#38BDF8">NO2</text>
  <text x="122" y="256" font-family="{MONO}" font-size="9.5" fill="#FBBF24">C2H5OH</text>
  <text x="180" y="256" font-family="{MONO}" font-size="9.5" fill="#34D399">VOC</text>
  <text x="218" y="256" font-family="{MONO}" font-size="9.5" fill="#F87171">CO</text>
  <path d="M 82 314 C 110 310 135 270 175 276 C 210 282 240 278 270 272" fill="none" stroke="#38BDF8" stroke-width="2.4" stroke-linecap="round"/>
  <path d="M 82 320 C 118 318 148 286 184 292 C 218 298 242 290 270 286" fill="none" stroke="#FBBF24" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M 82 308 C 112 296 144 266 180 268 C 216 270 245 264 270 262" fill="none" stroke="#34D399" stroke-width="2.4" stroke-linecap="round"/>
  <path d="M 82 324 C 122 322 155 304 190 306 C 224 308 248 298 270 296" fill="none" stroke="#F87171" stroke-width="2.0" stroke-linecap="round"/>

  <text x="72" y="368" font-family="{MONO}" font-size="11.5" font-weight="600" fill="#334155">64 × 12 Temporal Window</text>
  <text x="72" y="388" font-family="{FONT}" font-size="12" fill="#64748B">4 raw + 4 local dev + 4 Δt</text>
  <text x="72" y="406" font-family="{FONT}" font-size="11.5" fill="#94A3B8">50 foods · 53 seen · 30 unseen mixes</text>

  <!-- STEP 2: Ultra-Compact 1.90M Adapter -->
  <g filter="url(#shadow)">
    <rect x="356" y="120" width="260" height="304" rx="18" fill="#FFFFFF" stroke="#10B981" stroke-width="2"/>
  </g>
  <rect x="376" y="140" width="136" height="24" rx="12" fill="#D1FAE5"/>
  <text x="444" y="156" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#047857">STEP 2 · TRAINABLE</text>
  <text x="376" y="194" font-family="{FONT}" font-size="19" font-weight="700" fill="#0F172A">1.90M Scent Adapter</text>
  <text x="376" y="216" font-family="{FONT}" font-size="12.5" fill="#64748B">Only 0.11% of LFM3 (~6.8× smaller)</text>

  <rect x="376" y="236" width="220" height="72" rx="12" fill="#ECFDF5" stroke="#A7F3D0" stroke-width="1.3"/>
  <text x="392" y="261" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#065F46">Stage 1 · GC-MS Encoder</text>
  <text x="392" y="280" font-family="{FONT}" font-size="11.5" fill="#047857">0.25M CNN+BiGRU → 48-d GC-MS</text>
  <text x="392" y="297" font-family="{MONO}" font-size="10.5" fill="#059669">base + ratio-weighted mixtures</text>

  <line x1="486" y1="308" x2="486" y2="328" stroke="#059669" stroke-width="2.2" marker-end="url(#arrowSlate)"/>

  <rect x="376" y="332" width="220" height="72" rx="12" fill="#FEF3C7" stroke="#FCD34D" stroke-width="1.5"/>
  <text x="392" y="357" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#92400E">Stage 2 · Compact Perceiver</text>
  <text x="392" y="376" font-family="{FONT}" font-size="11.5" fill="#B45309">1.65M · Cross-Attn (MOX + GC-MS)</text>
  <text x="392" y="393" font-family="{MONO}" font-size="10.5" fill="#D97706">→ K = 8 odor slots (d = 2048)</text>

  <!-- STEP 3: Frozen LFM3-1.7B -->
  <g filter="url(#shadow)">
    <rect x="676" y="120" width="256" height="304" rx="18" fill="#0F172A" stroke="#334155" stroke-width="2"/>
  </g>
  <rect x="696" y="140" width="128" height="24" rx="12" fill="#1E293B" stroke="#38BDF8" stroke-width="1"/>
  <text x="760" y="156" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#38BDF8">STEP 3 · FROZEN</text>
  <text x="696" y="194" font-family="{FONT}" font-size="19" font-weight="700" fill="#F8FAFC">LFM3-1.7B</text>
  <text x="696" y="216" font-family="{FONT}" font-size="12.5" fill="#94A3B8">100% frozen · 24 tri-hybrid layers</text>

  <rect x="696" y="236" width="216" height="44" rx="10" fill="#1E293B" stroke="#475569"/>
  <text x="804" y="262" text-anchor="middle" font-family="{MONO}" font-size="12" fill="#CBD5E1">Layers 0 … L−1  (Text)</text>

  <rect x="696" y="294" width="216" height="50" rx="10" fill="url(#gAmber)"/>
  <text x="804" y="316" text-anchor="middle" font-family="{MONO}" font-size="12" font-weight="800" fill="#0F172A">PRE-HOOK @ LAYER L</text>
  <text x="804" y="334" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="600" fill="#451A03">Injects 8 RMS-matched odor vectors</text>

  <rect x="696" y="358" width="216" height="46" rx="10" fill="#1D4ED8" fill-opacity="0.35" stroke="#38BDF8" stroke-width="1.4"/>
  <text x="804" y="385" text-anchor="middle" font-family="{MONO}" font-size="12" font-weight="600" fill="#E0F2FE">Layers L … 23  (Reasoning)</text>

  <!-- STEP 4: Zero-Shot Capabilities -->
  <g filter="url(#shadow)">
    <rect x="990" y="120" width="238" height="304" rx="18" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <rect x="1010" y="140" width="106" height="24" rx="12" fill="#EDE9FE"/>
  <text x="1063" y="156" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#6D28D9">ZERO-SHOT</text>
  <text x="1010" y="194" font-family="{FONT}" font-size="19" font-weight="700" fill="#0F172A">Olfactory Output</text>
  <text x="1010" y="216" font-family="{FONT}" font-size="12.5" fill="#64748B">Unseen mixes &amp; held-out foods</text>

  <rect x="1010" y="236" width="198" height="44" rx="10" fill="#FEF2F2" stroke="#FECACA"/>
  <text x="1024" y="256" font-family="{FONT}" font-size="12" font-weight="700" fill="#991B1B">Tree-Nut Allergen Safety</text>
  <text x="1024" y="272" font-family="{FONT}" font-size="10.5" fill="#B91C1C">20% almond · unseen cashew</text>

  <rect x="1010" y="292" width="198" height="44" rx="10" fill="#F0FDF4" stroke="#BBF7D0"/>
  <text x="1024" y="312" font-family="{FONT}" font-size="12" font-weight="700" fill="#166534">5-Way Category &amp; Mix ID</text>
  <text x="1024" y="328" font-family="{FONT}" font-size="10.5" fill="#15803D">Nut · Spice · Herb · Fruit · Veg</text>

  <rect x="1010" y="348" width="198" height="56" rx="10" fill="#F8FAFC" stroke="#CBD5E1"/>
  <text x="1024" y="368" font-family="{FONT}" font-size="12" font-weight="700" fill="#0F172A">Edge JSON Tool Calling</text>
  <text x="1024" y="385" font-family="{MONO}" font-size="9.5" fill="#334155">{{"tool":"allergen_alert",</text>
  <text x="1024" y="397" font-family="{MONO}" font-size="9.5" fill="#059669"> "nut_detected": true}}</text>

  <!-- Arrows -->
  <line x1="300" y1="272" x2="348" y2="272" stroke="#475569" stroke-width="2.8" marker-end="url(#arrowSlate)"/>
  <path d="M 616 368 C 646 368 646 319 668 319" fill="none" stroke="#D97706" stroke-width="3" marker-end="url(#arrowAmber)"/>
  <line x1="932" y1="272" x2="982" y2="272" stroke="#475569" stroke-width="2.8" marker-end="url(#arrowSlate)"/>

  <!-- Footer Strip -->
  <text x="52" y="468" font-family="{FONT}" font-size="12.5" fill="#64748B">Strictly held out from both stages: cashew, allspice, dill, lemon, broccoli + 30 unseen mixture combinations</text>
</svg>"""
    return svg, W, H


def diagram_02_kl_and_lfm3() -> tuple[str, int, int]:
    """Zero-Template Teacher-Student KL Distillation + 24-layer LFM3 tri-hybrid injection map."""
    W, H = 1280, 560
    # Build 24-layer bar at bottom
    layer_bars = []
    bar_x0 = 76
    bar_w = 42
    gap = 5
    colors = {"conv": "#64748B", "sliding": "#3B82F6", "full": "#8B5CF6"}
    for i, lt in enumerate(LFM3_TYPES):
        x = bar_x0 + i * (bar_w + gap)
        is_hook = i in (2, 12)
        fill = "#F59E0B" if is_hook else colors[lt]
        stroke = "#0F172A" if is_hook else "none"
        sw = "2.2" if is_hook else "0"
        layer_bars.append(
            f'<rect x="{x}" y="446" width="{bar_w}" height="48" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{x + bar_w/2}" y="467" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#FFFFFF">L{i:02d}</text>'
            f'<text x="{x + bar_w/2}" y="484" text-anchor="middle" font-family="{FONT}" font-size="9" fill="#F8FAFC">{lt[:4]}</text>'
        )
        if is_hook:
            layer_bars.append(
                f'<text x="{x + bar_w/2}" y="436" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="800" fill="#B45309">▼ HOOK</text>'
            )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#EFF6FF"/>
    </linearGradient>
    <filter id="sh2" x="-10%" y="-10%" width="120%" height="125%">
      <feDropShadow dx="0" dy="5" stdDeviation="8" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <marker id="arB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2563EB"/>
    </marker>
    <marker id="arE" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#059669"/>
    </marker>
  </defs>

  <rect width="{W}" height="{H}" rx="20" fill="url(#bg2)"/>
  <text x="52" y="50" font-family="{FONT}" font-size="24" font-weight="800" fill="#0F172A">Stage 2: Zero-Template Teacher–Student KL Distillation</text>
  <text x="52" y="76" font-family="{FONT}" font-size="14" fill="#64748B">Frozen LFM3-1.7B teaches itself: no hand-written sensory templates, only soft logit alignment + GC-MS anchor</text>

  <!-- Teacher Card -->
  <g filter="url(#sh2)">
    <rect x="52" y="106" width="540" height="120" rx="16" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.8"/>
  </g>
  <rect x="72" y="122" width="188" height="24" rx="12" fill="#DBEAFE"/>
  <text x="166" y="138" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#1D4ED8">TEACHER · FROZEN LFM3</text>
  <text x="276" y="139" font-family="{MONO}" font-size="11.5" fill="#64748B">torch.no_grad()</text>
  <text x="72" y="172" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#0F172A">Input: Ground-Truth Composition Text</text>
  <text x="72" y="196" font-family="{MONO}" font-size="12.5" fill="#2563EB">"80% orange and 20% almond" + Question</text>
  <text x="72" y="216" font-family="{FONT}" font-size="12" fill="#64748B">Outputs soft next-token distribution p_T(τ = 2.0) on answer tokens</text>

  <!-- Student Card -->
  <g filter="url(#sh2)">
    <rect x="52" y="250" width="540" height="124" rx="16" fill="#FFFFFF" stroke="#10B981" stroke-width="2"/>
  </g>
  <rect x="72" y="266" width="234" height="24" rx="12" fill="#D1FAE5"/>
  <text x="189" y="282" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#047857">STUDENT · SAME FROZEN LFM3</text>
  <text x="322" y="283" font-family="{MONO}" font-size="11.5" font-weight="700" fill="#059669">1.90M adapter trainable</text>
  <text x="72" y="316" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#0F172A">Input: Raw 4-ch MOX Waveform ONLY (Zero Food Text)</text>
  <text x="72" y="340" font-family="{MONO}" font-size="12.5" fill="#047857">[8 Odor Slots injected @ Layer L] + Same Question</text>
  <text x="72" y="360" font-family="{FONT}" font-size="12" fill="#64748B">Gradients flow through frozen LFM3 back ONLY into the 1.90M adapter</text>

  <!-- Loss Card -->
  <g filter="url(#sh2)">
    <rect x="668" y="136" width="560" height="206" rx="18" fill="#0F172A" stroke="#334155" stroke-width="2"/>
  </g>
  <rect x="692" y="158" width="166" height="24" rx="12" fill="#1E293B" stroke="#FBBF24" stroke-width="1"/>
  <text x="775" y="174" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="#FBBF24">DISTILLATION LOSS</text>

  <text x="692" y="218" font-family="{MONO}" font-size="15.5" font-weight="700" fill="#F8FAFC">L = 0.7 · KL(p_T ‖ p_S) · τ²</text>
  <text x="716" y="246" font-family="{MONO}" font-size="15.5" font-weight="700" fill="#38BDF8">+ 0.3 · CE(logits_S, y_T)</text>
  <text x="716" y="274" font-family="{MONO}" font-size="15.5" font-weight="700" fill="#34D399">+ 0.25 · (1 − cos(g_pred, g_GCMS))</text>
  <text x="692" y="314" font-family="{FONT}" font-size="12.5" fill="#94A3B8">Computed strictly on answer tokens (zero VRAM blowup, zero human templates)</text>

  <!-- Arrows into Loss -->
  <path d="M 592 166 C 630 166 630 210 660 210" fill="none" stroke="#2563EB" stroke-width="2.6" marker-end="url(#arB)"/>
  <path d="M 592 312 C 630 312 630 264 660 264" fill="none" stroke="#059669" stroke-width="2.6" marker-end="url(#arE)"/>

  <!-- Bottom 24-layer LFM3 Tri-Hybrid Map -->
  <text x="52" y="416" font-family="{FONT}" font-size="15" font-weight="700" fill="#0F172A">LFM3-1.7B Tri-Hybrid Architecture (24 Layers) — Injection Sites Tested: L02 (Early Full-Attn) &amp; L12 (Mid Sliding-Attn)</text>
  {''.join(layer_bars)}

  <!-- Legend -->
  <rect x="76" y="514" width="14" height="14" rx="3" fill="#64748B"/>
  <text x="98" y="526" font-family="{FONT}" font-size="12" fill="#475569">ShortConv (13 layers)</text>
  <rect x="260" y="514" width="14" height="14" rx="3" fill="#3B82F6"/>
  <text x="282" y="526" font-family="{FONT}" font-size="12" fill="#475569">Sliding Attention W=256 (5 layers)</text>
  <rect x="520" y="514" width="14" height="14" rx="3" fill="#8B5CF6"/>
  <text x="542" y="526" font-family="{FONT}" font-size="12" fill="#475569">Full Attention (6 layers)</text>
  <rect x="730" y="514" width="14" height="14" rx="3" fill="#F59E0B" stroke="#0F172A" stroke-width="1"/>
  <text x="752" y="526" font-family="{FONT}" font-size="12" font-weight="700" fill="#92400E">Scent Injection Hook (L02, L12)</text>
</svg>"""
    return svg, W, H


def diagram_03_showdown() -> tuple[str, int, int]:
    """4-Way Scientific Showdown & Zero-Shot Generalization Protocol."""
    W, H = 1280, 480
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg3" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#F1F5F9"/>
    </linearGradient>
    <filter id="sh3" x="-10%" y="-10%" width="120%" height="125%">
      <feDropShadow dx="0" dy="5" stdDeviation="8" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
  </defs>

  <rect width="{W}" height="{H}" rx="20" fill="url(#bg3)"/>
  <text x="52" y="50" font-family="{FONT}" font-size="24" font-weight="800" fill="#0F172A">Showdown Evaluation: Continuous Scent Injection vs. Text Bridges</text>
  <text x="52" y="76" font-family="{FONT}" font-size="14" fill="#64748B">Every pipeline sees the exact same blind test windows and is evaluated with the exact same frozen LFM3-1.7B backbone</text>

  <!-- Left Column: 4 Pipelines -->
  <text x="52" y="114" font-family="{MONO}" font-size="12" font-weight="700" fill="#475569">4 COMPETING PIPELINES</text>

  <g filter="url(#sh3)">
    <rect x="52" y="128" width="540" height="72" rx="14" fill="#ECFDF5" stroke="#10B981" stroke-width="2"/>
  </g>
  <text x="72" y="156" font-family="{FONT}" font-size="15.5" font-weight="800" fill="#065F46">1. ScentLM 2.0 (Mid-Layer Continuous Injection)</text>
  <text x="72" y="180" font-family="{FONT}" font-size="12.5" fill="#047857">Raw MOX → 1.90M GC-MS + Perceiver → 8 hidden vectors @ LFM3 Layer L</text>

  <g filter="url(#sh3)">
    <rect x="52" y="214" width="540" height="72" rx="14" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.8"/>
  </g>
  <text x="72" y="242" font-family="{FONT}" font-size="15.5" font-weight="800" fill="#1E3A8A">2. Stage 1 Predictor → Text Label → Frozen LFM3</text>
  <text x="72" y="266" font-family="{FONT}" font-size="12.5" fill="#3B82F6">Hardest practical baseline: discrete top-1 / ratio text prompt into LFM3</text>

  <g filter="url(#sh3)">
    <rect x="52" y="300" width="540" height="68" rx="14" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <text x="72" y="328" font-family="{FONT}" font-size="15" font-weight="700" fill="#334155">3. Raw MOX Numbers in Prompt → Frozen LFM3</text>
  <text x="72" y="350" font-family="{FONT}" font-size="12.5" fill="#64748B">Mean / min / max / Δ of NO2, C2H5OH, VOC, CO serialized as plain text</text>

  <g filter="url(#sh3)">
    <rect x="52" y="382" width="540" height="66" rx="14" fill="#FEF2F2" stroke="#EF4444" stroke-width="1.6"/>
  </g>
  <text x="72" y="409" font-family="{FONT}" font-size="15" font-weight="700" fill="#991B1B">4. Shuffled-Smell Control &amp; Text-Only Prior</text>
  <text x="72" y="431" font-family="{FONT}" font-size="12.5" fill="#B91C1C">Causal kill-switch: injects a mismatched food window or skips injection</text>

  <!-- Right Column: 4 Zero-Shot & Blind Benchmarks -->
  <text x="640" y="114" font-family="{MONO}" font-size="12" font-weight="700" fill="#475569">BLIND &amp; ZERO-SHOT BENCHMARKS</text>

  <g filter="url(#sh3)">
    <rect x="640" y="128" width="588" height="72" rx="14" fill="#FFFFFF" stroke="#F59E0B" stroke-width="1.8"/>
  </g>
  <text x="662" y="156" font-family="{FONT}" font-size="15" font-weight="800" fill="#92400E">A. 30 Unseen Mixtures (Never Trained Together)</text>
  <text x="662" y="180" font-family="{FONT}" font-size="12.5" fill="#78350F">Dominant &amp; active ingredient recall + 20–33% hidden almond allergen F1</text>

  <g filter="url(#sh3)">
    <rect x="640" y="214" width="588" height="72" rx="14" fill="#FFFFFF" stroke="#8B5CF6" stroke-width="1.8"/>
  </g>
  <text x="662" y="242" font-family="{FONT}" font-size="15" font-weight="800" fill="#5B21B6">B. 5 Held-Out Zero-Shot Foods (Unseen in Stages 1 &amp; 2)</text>
  <text x="662" y="266" font-family="{FONT}" font-size="12.5" fill="#6D28D9">cashew · allspice · dill · lemon · broccoli → 5-way category &amp; nut safety</text>

  <g filter="url(#sh3)">
    <rect x="640" y="300" width="588" height="68" rx="14" fill="#FFFFFF" stroke="#0EA5E9" stroke-width="1.6"/>
  </g>
  <text x="662" y="328" font-family="{FONT}" font-size="15" font-weight="700" fill="#0369A1">C. Zero-Shot Edge Tool Calling (allergen_alert JSON)</text>
  <text x="662" y="350" font-family="{FONT}" font-size="12.5" fill="#0284C7">Valid JSON schema rate + exact nut_detected accuracy on unseen odors</text>

  <g filter="url(#sh3)">
    <rect x="640" y="382" width="588" height="66" rx="14" fill="#0F172A" stroke="#334155" stroke-width="1.6"/>
  </g>
  <text x="662" y="409" font-family="{FONT}" font-size="15" font-weight="700" fill="#F8FAFC">D. 45-Way Base Food ID + 24-Layer LFM3 Logit Lens</text>
  <text x="662" y="431" font-family="{FONT}" font-size="12.5" fill="#94A3B8">Traces exact layer where chemical vectors emerge as English food tokens</text>
</svg>"""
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
        ("02_lfm3_adapter_injection", diagram_02_kl_and_lfm3),
        ("03_training_and_benchmark_flow", diagram_03_showdown),
    ]
    for stem, builder in specs:
        svg_str, w, h = builder()
        svg_p = out_dir / f"{stem}.svg"
        png_p = out_dir / f"{stem}.png"
        svg_p.write_text(svg_str)
        svg_to_png_chrome(svg_p, png_p, w, h)
        print(f"Generated clean SmellNet 2.0 blog diagram: {svg_p.name} + {png_p.name} ({w}x{h} @2x)")


if __name__ == "__main__":
    main()
