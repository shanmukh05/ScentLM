import React, { useState } from 'react'
import { SmellNetSample } from '../types'

interface Props {
  layerTypes: string[]
  injectionLayer: number
  samples: SmellNetSample[]
}

const TYPE_COLOR: Record<string, string> = {
  conv: 'bg-slate-700 text-slate-200 border-slate-600',
  sliding: 'bg-blue-600/80 text-white border-blue-400/50',
  full: 'bg-violet-600/80 text-white border-violet-400/50',
}

export const SmellNetBrainLens: React.FC<Props> = ({ layerTypes, injectionLayer, samples }) => {
  const withLens = samples.filter((s) => s.logit_lens && s.logit_lens.length > 0)
  const [selectedId, setSelectedId] = useState(withLens[0]?.id ?? '')
  const active = withLens.find((s) => s.id === selectedId) || withLens[0]

  return (
    <div className="space-y-5">
      {/* 24-layer Tri-Hybrid Brain Slice */}
      <div className="rounded-xl bg-slate-900 border border-slate-800 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h3 className="text-sm font-bold text-white">
              Frozen LiquidAI/LFM3-1.7B Tri-Hybrid Architecture (24 Layers)
            </h3>
            <p className="text-xs text-slate-400">
              100% frozen LLM weights — 8 RMS-matched odor vectors injected via pre-hook at Layer{' '}
              <span className="font-mono font-bold text-amber-400">L{String(injectionLayer).padStart(2, '0')}</span>
            </p>
          </div>
          <div className="flex items-center gap-3 text-[11px] text-slate-300">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded bg-slate-600" /> ShortConv (13)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded bg-blue-500" /> Sliding-Attn (5)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded bg-violet-500" /> Full-Attn (6)
            </span>
            <span className="flex items-center gap-1.5 font-semibold text-amber-300">
              <span className="w-2.5 h-2.5 rounded bg-amber-400" /> Hook @ L{String(injectionLayer).padStart(2, '0')}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-6 sm:grid-cols-12 gap-1.5">
          {layerTypes.map((lt, idx) => {
            const isHook = idx === injectionLayer
            return (
              <div
                key={idx}
                className={`rounded-lg border px-1 py-2 text-center transition ${
                  isHook
                    ? 'bg-amber-500 text-slate-950 border-amber-300 shadow-lg shadow-amber-500/30 ring-2 ring-amber-300/60'
                    : TYPE_COLOR[lt] || 'bg-slate-800 text-slate-300 border-slate-700'
                }`}
              >
                <div className="text-[10px] font-mono font-bold">L{String(idx).padStart(2, '0')}</div>
                <div className="text-[9px] opacity-85 mt-0.5">{isHook ? 'HOOK' : lt.slice(0, 4)}</div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Logit Lens Trace */}
      {active && active.logit_lens ? (
        <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-bold text-white">
                24-Layer Logit Lens — Where Do Raw MOX Signals Become English Food Words?
              </h3>
              <p className="text-xs text-slate-400">
                Projecting the final residual hidden state at every layer through LFM3's frozen{' '}
                <code className="text-sky-300">embedding_norm → lm_head</code>
              </p>
            </div>
            <select
              value={active.id}
              onChange={(e) => setSelectedId(e.target.value)}
              className="rounded-lg bg-slate-950 border border-slate-700 px-3 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-400"
            >
              {withLens.map((s) => (
                <option key={s.id} value={s.id}>
                  [{s.is_held_out_food ? 'HELD-OUT' : s.bucket === 'unseen_mixture' ? 'UNSEEN MIX' : s.category.toUpperCase()}]{' '}
                  {s.display_name}
                </option>
              ))}
            </select>
          </div>

          <div className="rounded-lg bg-slate-950 border border-slate-800 p-3 text-xs flex flex-wrap gap-4">
            <div>
              <span className="text-slate-400">Ground Truth:</span>{' '}
              <span className="font-bold text-white capitalize">{active.display_name}</span>
            </div>
            <div>
              <span className="text-slate-400">Raw ScentLM Output:</span>{' '}
              <span className="font-mono text-emerald-300">{active.raw_outputs.scentlm}</span>
            </div>
          </div>

          <div className="overflow-x-auto">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2">
              {active.logit_lens.map((step) => {
                const isHook = step.layer === injectionLayer
                const top = step.top_tokens[0]
                return (
                  <div
                    key={step.layer}
                    className={`rounded-lg border p-2.5 ${
                      isHook
                        ? 'bg-amber-500/15 border-amber-400/70'
                        : step.layer > injectionLayer
                          ? 'bg-slate-950 border-slate-800'
                          : 'bg-slate-950/50 border-slate-800/50 opacity-70'
                    }`}
                  >
                    <div className="flex items-center justify-between text-[10px] font-mono mb-1.5">
                      <span className={isHook ? 'text-amber-300 font-bold' : 'text-slate-400'}>
                        L{String(step.layer).padStart(2, '0')} · {step.layer_type}
                      </span>
                      <span className="text-emerald-400 font-bold">
                        {top ? `${(top.prob * 100).toFixed(0)}%` : ''}
                      </span>
                    </div>
                    <div className="space-y-1">
                      {step.top_tokens.slice(0, 3).map((t, ti) => (
                        <div key={ti} className="flex items-center justify-between text-[11px]">
                          <span
                            className={`font-mono truncate max-w-[110px] ${
                              ti === 0 ? 'text-white font-semibold' : 'text-slate-400'
                            }`}
                          >
                            {t.token}
                          </span>
                          <span className="font-mono text-[10px] text-slate-400">
                            {(t.prob * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  )
}
