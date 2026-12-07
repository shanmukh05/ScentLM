import React, { useState } from 'react'
import { CheckCircle2, FlaskConical, ShieldAlert, ShieldCheck, Sliders, Sparkles } from 'lucide-react'
import { ProofSuiteBundle } from '../types'

interface Props {
  proof: ProofSuiteBundle
}

const pct = (v: number | undefined | null) =>
  v === undefined || v === null ? '—' : `${(v * 100).toFixed(1)}%`

export const ProofLab: React.FC<Props> = ({ proof }) => {
  const [pairIdx, setPairIdx] = useState(0)
  const [alphaIdx, setAlphaIdx] = useState(2) // default alpha = 0.50

  const pc = proof.proof_c_entity_first_and_safety
  const pairs = proof.proof_b_latent_arithmetic || []
  const activePair = pairs[pairIdx] || pairs[0]
  const activeStep = activePair?.interpolation_steps?.[alphaIdx] || activePair?.interpolation_steps?.[0]

  return (
    <div className="space-y-6">
      {/* PROOF C: Entity-First JSON & Unseen Safety Benchmark */}
      <section className="rounded-xl bg-gradient-to-br from-emerald-950/35 via-slate-900 to-slate-900 border border-emerald-500/40 p-5 space-y-4">
        <div>
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            <h2 className="text-sm font-extrabold uppercase tracking-wider text-emerald-300">
              Proof C · Entity-First Tool Calling & Unseen Safety Reasoning (N={pc.n_total} Blind Windows)
            </h2>
          </div>
          <p className="text-xs text-slate-300 mt-1">
            After neutral multi-task KL distillation at <code className="text-amber-300">L02</code> and flipping JSON
            field order (<code className="text-emerald-300">suspected_source → nut_detected</code>), frozen LFM3-1.7B
            breaks the Split-Brain Prior Trap and accurately detects nut allergens directly from raw MOX streams.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="rounded-xl bg-slate-950/80 border border-emerald-500/35 p-4">
            <div className="text-[11px] uppercase tracking-wider text-emerald-400 font-semibold">
              Entity-First JSON F1 (ScentLM)
            </div>
            <div className="text-2xl font-mono font-bold text-white mt-1">
              {pct(pc.entity_first_json_scentlm.f1)}
            </div>
            <div className="text-xs text-slate-400 mt-0.5">
              Acc {pct(pc.entity_first_json_scentlm.accuracy)} · Valid JSON {pct(pc.entity_first_json_scentlm.valid_json_rate)}
            </div>
          </div>

          <div className="rounded-xl bg-slate-950/80 border border-rose-500/35 p-4">
            <div className="text-[11px] uppercase tracking-wider text-rose-400 font-semibold">
              Shuffled-Smell Control JSON F1
            </div>
            <div className="text-2xl font-mono font-bold text-rose-200 mt-1">
              {pct(pc.entity_first_json_shuffled.f1)}
            </div>
            <div className="text-xs text-slate-400 mt-0.5">
              Acc {pct(pc.entity_first_json_shuffled.accuracy)} (Causal kill-switch)
            </div>
          </div>

          <div className="rounded-xl bg-slate-950/80 border border-amber-500/35 p-4">
            <div className="text-[11px] uppercase tracking-wider text-amber-400 font-semibold">
              Unseen Safety Prompt F1
            </div>
            <div className="text-2xl font-mono font-bold text-white mt-1">
              {pct(pc.unseen_safety_prompt_scentlm.f1)}
            </div>
            <div className="text-xs text-slate-400 mt-0.5">
              Acc {pct(pc.unseen_safety_prompt_scentlm.accuracy)} (Never trained!)
            </div>
          </div>

          <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-4">
            <div className="text-[11px] uppercase tracking-wider text-sky-400 font-semibold">
              By-Split Entity-First JSON F1
            </div>
            <div className="space-y-1 mt-1.5 text-xs font-mono">
              <div className="flex justify-between">
                <span className="text-slate-400">Seen Base:</span>
                <span className="text-emerald-300 font-bold">
                  {pct(pc.by_split?.seen_base?.entity_first_json_scentlm?.f1)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Seen Mix:</span>
                <span className="text-emerald-300 font-bold">
                  {pct(pc.by_split?.seen_mix?.entity_first_json_scentlm?.f1)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Held-Out 5:</span>
                <span className="text-violet-300 font-bold">
                  {pct(pc.by_split?.held_out_5?.entity_first_json_scentlm?.f1)}
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* PROOF A: Same-Prompt Causal Steering */}
      <section className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-4">
        <div>
          <div className="flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-sky-400" />
            <h2 className="text-sm font-extrabold uppercase tracking-wider text-white">
              Proof A · Same-Prompt Causal Steering (Identical Text Tokens, Swap Only 8 Odor Vectors)
            </h2>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Every row receives the <strong className="text-slate-200">100% identical unseen prompt tokens</strong> — only the 8 Layer-02 hidden vectors change. Watch frozen LFM3 flip between Unsafe/Safe and Sweet/Savory purely from raw MOX voltage.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 text-[11px] uppercase">
                <th className="py-2 pr-3 w-44">Injected Blind Odor</th>
                <th className="py-2 px-3">Unseen Nut-Allergy Safety Prompt</th>
                <th className="py-2 px-3">Unseen Sweet vs. Savory Prompt</th>
                <th className="py-2 pl-3 w-64">Entity-First Tool JSON</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 align-top">
              {proof.proof_a_causal_steering.map((row, i) => {
                const isZero = row.label.includes('ZERO-VECTOR')
                return (
                  <tr key={i} className={isZero ? 'bg-slate-950/80' : ''}>
                    <td className="py-3 pr-3">
                      <div className="font-bold text-white">{row.label}</div>
                      <div className="mt-1 flex items-center gap-1.5">
                        {isZero ? (
                          <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-slate-400">
                            NO SIGNAL
                          </span>
                        ) : row.gt_nut_allergen ? (
                          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono bg-rose-500/20 text-rose-300 border border-rose-500/30">
                            <ShieldAlert className="w-3 h-3" /> NUT ALLERGEN
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                            <CheckCircle2 className="w-3 h-3" /> NON-NUT
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-3 px-3">
                      <pre className="whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-slate-200 bg-slate-950 rounded-lg p-2.5 border border-slate-800">
                        {row.raw_unseen_safety}
                      </pre>
                    </td>
                    <td className="py-3 px-3">
                      <pre className="whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-slate-200 bg-slate-950 rounded-lg p-2.5 border border-slate-800">
                        {row.raw_unseen_culinary}
                      </pre>
                    </td>
                    <td className="py-3 pl-3">
                      <pre
                        className={`whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed rounded-lg p-2.5 border ${
                          row.json_correct
                            ? 'bg-emerald-950/30 border-emerald-500/40 text-emerald-200'
                            : 'bg-slate-950 border-slate-800 text-amber-200'
                        }`}
                      >
                        {row.raw_entity_first_json}
                      </pre>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* PROOF B: Latent Odor Arithmetic vs. Real Physical 50/50 Mixtures */}
      {activePair && activeStep ? (
        <section className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-violet-400" />
                <h2 className="text-sm font-extrabold uppercase tracking-wider text-white">
                  Proof B · Latent Odor Arithmetic vs. Real Physical 50/50 Mixture
                </h2>
              </div>
              <p className="text-xs text-slate-400 mt-1">
                Linearly interpolate two pure single-food Layer-02 vectors <code className="text-violet-300">(1−α)·z_A + α·z_B</code> inside frozen LFM3 and compare the synthetic midpoint against the real physical 50/50 sensor recording.
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {pairs.map((p, idx) => (
                <button
                  key={idx}
                  onClick={() => {
                    setPairIdx(idx)
                    setAlphaIdx(2)
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold capitalize transition ${
                    idx === pairIdx
                      ? 'bg-violet-500 text-white'
                      : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                  }`}
                >
                  {p.food_a} ↔ {p.food_b}
                </button>
              ))}
            </div>
          </div>

          {/* Alpha Slider */}
          <div className="rounded-xl bg-slate-950 border border-slate-800 p-4 space-y-3">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-emerald-400 font-bold capitalize">
                α = 0.00 (100% {activePair.food_a})
              </span>
              <span className="text-violet-300 font-bold">
                Current α = {activeStep.alpha.toFixed(2)} · Midpoint vs. Real 50/50 Cosine ={' '}
                {activePair.latent_cosine_midpoint_vs_real_50_50.toFixed(3)}
              </span>
              <span className="text-amber-400 font-bold capitalize">
                α = 1.00 (100% {activePair.food_b})
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={activePair.interpolation_steps.length - 1}
              step={1}
              value={alphaIdx}
              onChange={(e) => setAlphaIdx(Number(e.target.value))}
              className="w-full accent-violet-500 cursor-pointer"
            />
            <div className="flex justify-between text-[11px] font-mono text-slate-400">
              {activePair.interpolation_steps.map((st, idx) => (
                <button
                  key={idx}
                  onClick={() => setAlphaIdx(idx)}
                  className={`px-2 py-0.5 rounded ${idx === alphaIdx ? 'bg-violet-500/25 text-violet-200 font-bold' : ''}`}
                >
                  α={st.alpha.toFixed(2)}
                </button>
              ))}
            </div>
          </div>

          {/* Side-by-side: Synthetic Latent Blend vs Real Physical 50/50 Recording */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="rounded-xl bg-slate-950 border border-violet-500/40 p-4 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-violet-300 uppercase tracking-wider flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5" /> Synthetic Latent Blend (α = {activeStep.alpha.toFixed(2)})
                </span>
                <span className="text-[10px] font-mono text-slate-400">
                  {Math.round((1 - activeStep.alpha) * 100)}% {activePair.food_a} + {Math.round(activeStep.alpha * 100)}%{' '}
                  {activePair.food_b}
                </span>
              </div>
              <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-slate-100 bg-slate-900/70 rounded-lg p-3 border border-slate-800">
                {activeStep.raw_generation}
              </pre>
              <pre className="whitespace-pre-wrap break-words font-mono text-[11px] text-violet-200 bg-slate-900/50 rounded-lg p-2.5 border border-slate-800">
                {activeStep.raw_tool_json}
              </pre>
            </div>

            <div className="rounded-xl bg-slate-950 border border-emerald-500/40 p-4 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-emerald-300 uppercase tracking-wider">
                  Real Physical Sensor Recording ({activePair.real_mix_name})
                </span>
                <span className="text-[10px] font-mono text-emerald-400">Ground-Truth 50/50 MOX</span>
              </div>
              <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-slate-100 bg-slate-900/70 rounded-lg p-3 border border-slate-800">
                {activePair.real_physical_50_50.raw_generation}
              </pre>
              <pre className="whitespace-pre-wrap break-words font-mono text-[11px] text-emerald-200 bg-slate-900/50 rounded-lg p-2.5 border border-slate-800">
                {activePair.real_physical_50_50.raw_tool_json}
              </pre>
            </div>
          </div>
        </section>
      ) : null}
    </div>
  )
}
