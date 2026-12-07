import React, { useState } from 'react'
import { FlaskConical, Sparkles } from 'lucide-react'
import { InterpolationPair } from '../types'

interface Props {
  pairs: InterpolationPair[]
}

export const SmellMixer: React.FC<Props> = ({ pairs }) => {
  const [pairIdx, setPairIdx] = useState(0)
  const [stepIdx, setStepIdx] = useState(3) // default 50/50 blend

  if (!pairs.length) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center text-slate-400">
        No interpolation pairs loaded yet.
      </div>
    )
  }

  const pair = pairs[Math.min(pairIdx, pairs.length - 1)]
  const step = pair.steps[Math.min(stepIdx, pair.steps.length - 1)]
  const pctB = Math.round(step.alpha * 100)
  const pctA = 100 - pctB

  return (
    <div className="space-y-4">
      {/* Pair Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/80 bg-slate-900/65 p-4 backdrop-blur">
        <div className="flex items-center gap-2.5">
          <FlaskConical className="h-5 w-5 text-emerald-400" />
          <div>
            <h2 className="text-sm font-bold text-slate-100">Smell Alchemy — Latent Scent Mixing</h2>
            <p className="text-xs text-slate-400">
              Linearly interpolate two real NYC odor vectors directly inside LFM3-1.7B&apos;s frozen hidden layer:
              <span className="ml-1 font-mono text-emerald-300">z = (1−α)·z_A + α·z_B</span>
            </p>
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          {pairs.map((p, i) => (
            <button
              key={i}
              onClick={() => {
                setPairIdx(i)
                setStepIdx(Math.floor(p.steps.length / 2))
              }}
              className={`rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                i === pairIdx
                  ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                  : 'border-slate-700 bg-slate-800/80 text-slate-300 hover:border-slate-500'
              }`}
            >
              {p.sample_a.object} ↔ {p.sample_b.object}
            </button>
          ))}
        </div>
      </div>

      {/* Interactive Blend Stage */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: Blend Controls */}
        <div className="space-y-4 rounded-2xl border border-slate-800/80 bg-slate-900/65 p-5 lg:col-span-5">
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl border border-emerald-500/35 bg-emerald-950/35 p-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">
                Smell A · {pctA}%
              </div>
              <div className="mt-1 text-sm font-bold capitalize text-slate-100">{pair.sample_a.object}</div>
              <div className="text-xs text-slate-400">
                {pair.sample_a.material} · {pair.sample_a.scene}
              </div>
              <div className="mt-1 truncate font-mono text-[10px] text-slate-500">{pair.sample_a.location}</div>
            </div>
            <div className="rounded-xl border border-sky-500/35 bg-sky-950/35 p-3 text-right">
              <div className="font-mono text-[10px] uppercase tracking-wider text-sky-400">
                Smell B · {pctB}%
              </div>
              <div className="mt-1 text-sm font-bold capitalize text-slate-100">{pair.sample_b.object}</div>
              <div className="text-xs text-slate-400">
                {pair.sample_b.material} · {pair.sample_b.scene}
              </div>
              <div className="mt-1 truncate font-mono text-[10px] text-slate-500">{pair.sample_b.location}</div>
            </div>
          </div>

          {/* Glowing Mixing Ratio Bar */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-4">
            <div className="mb-2 flex justify-between font-mono text-xs">
              <span className="text-emerald-300">α = {step.alpha.toFixed(2)}</span>
              <span className="text-slate-400">
                {pctA}% {pair.sample_a.material} + {pctB}% {pair.sample_b.material}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={pair.steps.length - 1}
              step={1}
              value={stepIdx}
              onChange={(e) => setStepIdx(Number(e.target.value))}
              className="scent-slider w-full"
            />
            <div className="mt-2 flex justify-between font-mono text-[10px] text-slate-500">
              {pair.steps.map((s, idx) => (
                <button
                  key={idx}
                  onClick={() => setStepIdx(idx)}
                  className={`rounded px-1 py-0.5 ${idx === stepIdx ? 'bg-emerald-500/20 text-emerald-300' : 'hover:text-slate-300'}`}
                >
                  {Math.round(s.alpha * 100)}%
                </button>
              ))}
            </div>
          </div>

          {/* Full Raw Open-Ended Model Output (As-Is) */}
          <div className="rounded-xl border border-violet-500/30 bg-violet-950/20 p-4">
            <div className="mb-2 flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-violet-300">
                <Sparkles className="h-3.5 w-3.5" />
                Full Raw LFM3-1.7B Output (As-Is · Zero-Shot)
              </div>
              <span className="font-mono text-[10px] text-slate-500">verbatim decode</span>
            </div>
            <pre className="whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-black/50 p-3 font-mono text-xs leading-relaxed text-emerald-300">
              {step.open_description}
            </pre>
          </div>
        </div>

        {/* Right: Morphing Probability Bars & Joint Readout */}
        <div className="space-y-4 rounded-2xl border border-slate-800/80 bg-slate-900/65 p-5 lg:col-span-7">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Frozen LFM3-1.7B Material Probability Distribution at α = {step.alpha.toFixed(2)}
            </h3>
            <div className="mt-3 space-y-2.5">
              {step.top5_materials.map((item, i) => (
                <div key={item.label} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium capitalize text-slate-200">
                      {i + 1}. {item.label}
                    </span>
                    <span className="font-mono text-emerald-300">{(item.prob * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-2.5 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-sky-400 transition-all duration-300"
                      style={{ width: `${Math.min(100, item.prob * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-4">
            <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              LFM3 Joint Identification Readout
            </div>
            <div className="mt-1.5 font-mono text-sm text-emerald-300">{step.joint_generation}</div>
          </div>

          {/* Full Trajectory Strip */}
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
            <div className="mb-2 font-mono text-[10px] uppercase tracking-wider text-slate-400">
              Full Latent Interpolation Trajectory (Click any step)
            </div>
            <div className="grid grid-cols-7 gap-1.5">
              {pair.steps.map((s, idx) => (
                <button
                  key={idx}
                  onClick={() => setStepIdx(idx)}
                  className={`rounded-lg border p-2 text-center transition ${
                    idx === stepIdx
                      ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                      : 'border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-600'
                  }`}
                >
                  <div className="font-mono text-[10px]">{Math.round(s.alpha * 100)}%</div>
                  <div className="mt-0.5 truncate text-[10px] font-semibold capitalize text-slate-200">
                    {s.top5_materials[0]?.label}
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
