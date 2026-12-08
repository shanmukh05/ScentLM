import React, { useState } from 'react'
import { Layers, Eye } from 'lucide-react'
import { LayerSweepEntry, LogitLensEntry } from '../types'

interface Props {
  sweep: LayerSweepEntry[]
  layerTypes: string[]
  bestLayer: number
  logitLens: LogitLensEntry[]
}

export const SweepAndLens: React.FC<Props> = ({ sweep, layerTypes, bestLayer, logitLens }) => {
  const [sampleIdx, setSampleIdx] = useState(0)
  const [showShuffled, setShowShuffled] = useState(false)

  const W = 820
  const H = 260
  const padL = 44
  const padR = 20
  const padT = 20
  const padB = 34
  const xFor = (l: number) => padL + (l / 23) * (W - padL - padR)
  const yFor = (val: number) => H - padB - (Math.min(100, Math.max(0, val)) / 100) * (H - padT - padB)

  const makePath = (getter: (e: LayerSweepEntry) => number) =>
    sweep.map((e, i) => `${i === 0 ? 'M' : 'L'} ${xFor(e.layer).toFixed(1)} ${yFor(getter(e)).toFixed(1)}`).join(' ')

  const activeLens = logitLens[Math.min(sampleIdx, Math.max(0, logitLens.length - 1))]
  const lensTrack = activeLens ? (showShuffled ? activeLens.shuffled : activeLens.real) : []

  return (
    <div className="space-y-4">
      {/* Tri-Hybrid Layer Sweep Interactive SVG */}
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/65 p-5 backdrop-blur">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-sky-400" />
            <div>
              <h2 className="text-sm font-bold text-slate-100">
                LFM3-1.7B Tri-Hybrid Layer-Injection Sweep (Layers 0 → 23)
              </h2>
              <p className="text-xs text-slate-400">
                Shaded bands distinguish ShortConv (k=7), Sliding Attention (W=256), and Full Attention hubs
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-3 font-mono text-[11px]">
            <span className="flex items-center gap-1.5 text-sky-300">
              <span className="h-2.5 w-2.5 rounded-full bg-sky-400" /> Scene Top-1
            </span>
            <span className="flex items-center gap-1.5 text-emerald-300">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" /> Composite
            </span>
            <span className="flex items-center gap-1.5 text-amber-300">
              <span className="h-2.5 w-2.5 rounded-full bg-amber-400" /> Material Bal.
            </span>
            <span className="flex items-center gap-1.5 text-red-400">
              <span className="h-2.5 w-2.5 rounded-full bg-red-400" /> Shuffled Control
            </span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[640px]">
            {/* Layer type bands */}
            {layerTypes.map((lt, idx) => {
              const fill =
                lt === 'full_attention'
                  ? 'rgba(56, 189, 248, 0.16)'
                  : lt === 'sliding_attention'
                    ? 'rgba(139, 92, 246, 0.14)'
                    : 'rgba(148, 163, 184, 0.06)'
              const bw = (W - padL - padR) / 23
              return (
                <rect
                  key={idx}
                  x={xFor(idx) - bw / 2}
                  y={padT}
                  width={bw * 0.92}
                  height={H - padT - padB}
                  fill={fill}
                  rx={3}
                />
              )
            })}

            {/* Horizontal grid lines */}
            {[0, 25, 50, 75, 100].map((v) => (
              <g key={v}>
                <line x1={padL} x2={W - padR} y1={yFor(v)} y2={yFor(v)} stroke="rgba(148,163,184,0.14)" />
                <text x={padL - 8} y={yFor(v) + 4} textAnchor="end" fill="#64748b" fontSize="10" fontFamily="monospace">
                  {v}%
                </text>
              </g>
            ))}

            {/* Curves */}
            <path d={makePath((e) => e.scene_top1)} fill="none" stroke="#38bdf8" strokeWidth="2.4" />
            <path d={makePath((e) => e.composite)} fill="none" stroke="#10b981" strokeWidth="3" />
            <path d={makePath((e) => e.material_bal)} fill="none" stroke="#fbbf24" strokeWidth="2" />
            <path
              d={makePath((e) => e.shuffled_composite)}
              fill="none"
              stroke="#ef4444"
              strokeWidth="1.8"
              strokeDasharray="5 4"
            />

            {/* Points */}
            {sweep.map((e) => (
              <g key={e.layer}>
                <circle
                  cx={xFor(e.layer)}
                  cy={yFor(e.composite)}
                  r={e.layer === bestLayer ? 6 : 4}
                  fill={e.layer === bestLayer ? '#fbbf24' : '#10b981'}
                  stroke="#0f172a"
                  strokeWidth="1.5"
                />
                <text
                  x={xFor(e.layer)}
                  y={H - 12}
                  textAnchor="middle"
                  fill={e.layer === bestLayer ? '#fbbf24' : '#94a3b8'}
                  fontSize="10"
                  fontFamily="monospace"
                  fontWeight={e.layer === bestLayer ? 'bold' : 'normal'}
                >
                  L{e.layer}
                </text>
              </g>
            ))}
          </svg>
        </div>
      </div>

      {/* Logit Lens Layer-by-Layer Emergence */}
      {activeLens && (
        <div className="rounded-2xl border border-slate-800/80 bg-slate-900/65 p-5 backdrop-blur">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Eye className="h-4 w-4 text-amber-400" />
              <div>
                <h2 className="text-sm font-bold text-slate-100">
                  Logit Lens (Layers 0 → 23): Watching Chemical Vectors Become Words
                </h2>
                <p className="text-xs text-slate-400">
                  Sample: <span className="text-slate-200">{activeLens.object}</span> · True Material:{' '}
                  <span className="font-semibold text-emerald-300">{activeLens.material}</span> ({activeLens.location})
                </p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {logitLens.slice(0, 6).map((s, i) => (
                <button
                  key={s.test_idx}
                  onClick={() => setSampleIdx(i)}
                  className={`rounded-lg border px-2.5 py-1 text-xs capitalize ${
                    i === sampleIdx
                      ? 'border-amber-400 bg-amber-400/20 text-amber-200'
                      : 'border-slate-700 bg-slate-800 text-slate-300'
                  }`}
                >
                  {s.material}
                </button>
              ))}
              <button
                onClick={() => setShowShuffled((v) => !v)}
                className={`rounded-lg border px-2.5 py-1 text-xs font-semibold ${
                  showShuffled
                    ? 'border-red-500 bg-red-500/20 text-red-300'
                    : 'border-slate-700 bg-slate-800 text-slate-300'
                }`}
              >
                {showShuffled ? 'Showing Shuffled' : 'Compare Shuffled'}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2 sm:grid-cols-6 lg:grid-cols-8">
            {lensTrack.map((row) => {
              const top = row.top_tokens[0]
              const isPost = row.layer >= bestLayer
              const isInj = row.layer === bestLayer
              return (
                <div
                  key={row.layer}
                  className={`rounded-xl border p-2.5 font-mono transition ${
                    isInj
                      ? 'border-amber-400 bg-amber-400/15'
                      : isPost
                        ? 'border-emerald-500/35 bg-slate-950/90'
                        : 'border-slate-800/80 bg-slate-950/40 opacity-70'
                  }`}
                >
                  <div className="flex items-center justify-between text-[10px]">
                    <span className={isInj ? 'font-bold text-amber-300' : 'text-slate-400'}>L{row.layer}</span>
                    <span className="text-[9px] text-slate-500">
                      {row.layer_type === 'full_attention' ? 'FULL' : row.layer_type === 'sliding_attention' ? 'SLID' : 'CONV'}
                    </span>
                  </div>
                  <div className="mt-1.5 truncate text-xs font-bold text-slate-100">
                    &lsquo;{top?.token?.trim() || '·'}&rsquo;
                  </div>
                  <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full ${showShuffled ? 'bg-red-400' : 'bg-emerald-400'}`}
                      style={{ width: `${Math.min(100, (top?.prob || 0) * 100)}%` }}
                    />
                  </div>
                  <div className="mt-0.5 text-right text-[10px] text-slate-400">
                    {((top?.prob || 0) * 100).toFixed(1)}%
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
