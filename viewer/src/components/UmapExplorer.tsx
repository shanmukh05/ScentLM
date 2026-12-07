import React, { useMemo, useState } from 'react'
import { Compass } from 'lucide-react'
import { UmapPoint } from '../types'

interface Props {
  points: UmapPoint[]
  onSelectCurated: (testIdx: number) => void
}

const PALETTE = [
  '#34d399', '#38bdf8', '#fbbf24', '#a78bfa',
  '#f472b6', '#fb7185', '#2dd4bf', '#818cf8',
]

export const UmapExplorer: React.FC<Props> = ({ points, onSelectCurated }) => {
  const [colorBy, setColorBy] = useState<'scene' | 'indoor' | 'material_state'>('scene')
  const [hovered, setHovered] = useState<UmapPoint | null>(null)

  const colorMap = useMemo(() => {
    const uniq = Array.from(new Set(points.map((p) => p[colorBy] || 'unknown'))).sort()
    const m = new Map<string, string>()
    uniq.forEach((k, i) => m.set(k, PALETTE[i % PALETTE.length]))
    return m
  }, [points, colorBy])

  const W = 820
  const H = 440
  const pad = 34
  const sx = (x: number) => pad + ((x + 1) / 2) * (W - 2 * pad)
  const sy = (y: number) => H - pad - ((y + 1) / 2) * (H - 2 * pad)

  return (
    <div className="rounded-2xl border border-slate-800/80 bg-slate-900/65 p-5 backdrop-blur">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Compass className="h-4 w-4 text-emerald-400" />
          <div>
            <h2 className="text-sm font-bold text-slate-100">
              NYC Smell Latent Map (2D UMAP of Layer-L Injected Vectors · {points.length} Test Smells)
            </h2>
            <p className="text-xs text-slate-400">
              Hover any NYC recording to inspect; click a bright white-ringed star to sniff it in the Brain Slice Lab
            </p>
          </div>
        </div>
        <div className="flex gap-1.5">
          {(
            [
              ['scene', 'Scene (8)'],
              ['indoor', 'Held-Out Indoor'],
              ['material_state', 'Held-Out Biotic/Abiotic'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              onClick={() => setColorBy(key)}
              className={`rounded-lg border px-2.5 py-1 text-xs font-medium ${
                colorBy === key
                  ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                  : 'border-slate-700 bg-slate-800 text-slate-300'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="relative rounded-xl border border-slate-800 bg-slate-950/90 p-2 lg:col-span-9">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
            {points.map((p) => {
              const c = colorMap.get(p[colorBy] || 'unknown') || '#94a3b8'
              return (
                <circle
                  key={p.test_idx}
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={p.is_curated ? 5.5 : 3}
                  fill={c}
                  fillOpacity={p.is_curated ? 1 : 0.72}
                  stroke={p.is_curated ? '#ffffff' : 'none'}
                  strokeWidth={p.is_curated ? 1.6 : 0}
                  className={p.is_curated ? 'cursor-pointer' : 'cursor-crosshair'}
                  onMouseEnter={() => setHovered(p)}
                  onClick={() => p.is_curated && onSelectCurated(p.test_idx)}
                />
              )
            })}
          </svg>
        </div>

        <div className="flex flex-col justify-between gap-3 lg:col-span-3">
          <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-3.5">
            <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">Legend</div>
            <div className="mt-2 space-y-1.5">
              {Array.from(colorMap.entries()).map(([k, c]) => (
                <div key={k} className="flex items-center gap-2 text-xs text-slate-300">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: c }} />
                  <span className="truncate capitalize">{k}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-3.5">
            <div className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">
              {hovered ? `Sample #${hovered.test_idx}` : 'Hover a point'}
            </div>
            {hovered ? (
              <div className="mt-2 space-y-1 text-xs">
                <div className="font-bold capitalize text-slate-100">{hovered.object}</div>
                <div className="text-slate-300">Material: {hovered.material}</div>
                <div className="text-slate-400">Scene: {hovered.scene}</div>
                <div className="text-slate-400">Location: {hovered.location}</div>
                <div className="pt-1 font-mono text-[10px] text-sky-300">
                  {hovered.indoor} · {hovered.material_state}
                </div>
                {hovered.is_curated && (
                  <button
                    onClick={() => onSelectCurated(hovered.test_idx)}
                    className="mt-2 w-full rounded-lg bg-emerald-500/20 px-2.5 py-1.5 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-400/50 hover:bg-emerald-500/30"
                  >
                    Open in Sniff-oscope →
                  </button>
                )}
              </div>
            ) : (
              <p className="mt-2 text-xs text-slate-500">
                Move cursor over the NYC smell manifold to inspect real chemical clusters.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
