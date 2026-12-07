import React from 'react'
import { SmellNetSample } from '../types'

interface Props {
  samples: SmellNetSample[]
  selectedId: string
  onSelect: (id: string) => void
}

const CAT_COLORS: Record<string, string> = {
  nut: '#F59E0B',
  spice: '#EF4444',
  herb: '#10B981',
  fruit: '#3B82F6',
  vegetable: '#8B5CF6',
  mixture: '#EC4899',
}

export const SmellNetLatentMap: React.FC<Props> = ({ samples, selectedId, onSelect }) => {
  if (!samples.length) return null

  const xs = samples.map((s) => s.latent_2d[0])
  const ys = samples.map((s) => s.latent_2d[1])
  const minX = Math.min(...xs)
  const maxX = Math.max(...xs)
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys)

  const W = 820
  const H = 430
  const pad = 42

  const sx = (v: number) => pad + ((v - minX) / Math.max(1e-5, maxX - minX)) * (W - 2 * pad)
  const sy = (v: number) => H - pad - ((v - minY) / Math.max(1e-5, maxY - minY)) * (H - 2 * pad)

  return (
    <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-white">
            Injected Odor Latent Space (60 Blind SmellNet Windows @ Layer L)
          </h3>
          <p className="text-xs text-slate-400">
            Click any point to inspect its MOX waveform, GC-MS chemical neighbors, and verbatim LFM3 outputs in the Live Blind Lab
          </p>
        </div>
        <div className="flex flex-wrap gap-3 text-[11px] text-slate-300">
          {Object.entries(CAT_COLORS).map(([cat, col]) => (
            <span key={cat} className="flex items-center gap-1.5 capitalize">
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: col }} />
              {cat}
            </span>
          ))}
          <span className="text-amber-300 font-semibold">★ Held-Out Unseen Food</span>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-[430px] bg-slate-950 rounded-xl border border-slate-800">
        {samples.map((s) => {
          const cx = sx(s.latent_2d[0])
          const cy = sy(s.latent_2d[1])
          const col = CAT_COLORS[s.category] || '#94A3B8'
          const isSel = s.id === selectedId
          return (
            <g
              key={s.id}
              className="cursor-pointer"
              onClick={() => onSelect(s.id)}
            >
              {isSel ? (
                <circle cx={cx} cy={cy} r={14} fill="none" stroke="#FFFFFF" strokeWidth="2" opacity="0.9" />
              ) : null}
              <circle
                cx={cx}
                cy={cy}
                r={s.is_held_out_food ? 9 : s.bucket === 'unseen_mixture' ? 7 : 6}
                fill={col}
                stroke={s.is_held_out_food ? '#FEF08A' : s.is_nut_allergen ? '#FFFFFF' : '#0F172A'}
                strokeWidth={s.is_held_out_food ? 2.2 : 1.2}
                opacity="0.92"
              />
              {(s.is_held_out_food || isSel) && (
                <text
                  x={cx + 11}
                  y={cy + 4}
                  fontSize="11"
                  fontWeight="700"
                  fill="#F8FAFC"
                  className="pointer-events-none select-none"
                >
                  {s.is_held_out_food ? `★ ${s.display_name}` : s.display_name}
                </text>
              )}
              <title>
                {`${s.display_name} (${s.bucket}) — GC-MS cos=${s.gcms_cosine_to_gt.toFixed(3)}`}
              </title>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
