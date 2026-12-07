import React, { useEffect, useState } from 'react'
import { Pause, Play } from 'lucide-react'

interface Props {
  mox: {
    NO2: number[]
    C2H5OH: number[]
    VOC: number[]
    CO: number[]
  }
  ratios: Record<string, number>
}

const CHANNELS: { key: keyof Props['mox']; label: string; color: string; desc: string }[] = [
  { key: 'NO2', label: 'NO₂', color: '#38BDF8', desc: 'Nitrogen oxides / spicy volatiles' },
  { key: 'C2H5OH', label: 'C₂H₅OH', color: '#FBBF24', desc: 'Ethanol / fruit esters' },
  { key: 'VOC', label: 'VOC', color: '#34D399', desc: 'Broad volatile organic compounds' },
  { key: 'CO', label: 'CO', color: '#F87171', desc: 'Reducing gases / roasted notes' },
]

export const MoxSniffoscope: React.FC<Props> = ({ mox, ratios }) => {
  const [cursor, setCursor] = useState(31)
  const [playing, setPlaying] = useState(true)

  const nPts = mox.NO2?.length || 32

  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => {
      setCursor((c) => (c + 1) % nPts)
    }, 140)
    return () => window.clearInterval(timer)
  }, [playing, nPts])

  const W = 540
  const H = 175
  const padX = 28
  const padY = 18

  const makePath = (vals: number[]) => {
    if (!vals || vals.length < 2) return ''
    const mu = vals.reduce((a, b) => a + b, 0) / vals.length
    const sd = Math.sqrt(vals.reduce((a, b) => a + (b - mu) ** 2, 0) / vals.length) || 1
    const normed = vals.map((v) => Math.max(-2.6, Math.min(2.6, (v - mu) / sd)))
    return normed
      .map((z, i) => {
        const x = padX + (i / (vals.length - 1)) * (W - 2 * padX)
        const y = H / 2 - (z / 2.8) * (H / 2 - padY)
        return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
      })
      .join(' ')
  }

  const cursorX = padX + (cursor / Math.max(1, nPts - 1)) * (W - 2 * padX)

  return (
    <div className="rounded-xl bg-slate-950 border border-slate-800 p-4 text-slate-100">
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className="text-sm font-semibold tracking-wide text-slate-100">
            4-Channel MOX Gas Sniff-oscope
          </h3>
          <p className="text-xs text-slate-400">
            Raw standardized SmellNet sensor window (NO₂, C₂H₅OH, VOC, CO)
          </p>
        </div>
        <button
          onClick={() => setPlaying((p) => !p)}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 transition"
        >
          {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          {playing ? 'Pause' : 'Play'}
        </button>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-44 bg-slate-900/70 rounded-lg border border-slate-800/80">
        {[-1.5, 0, 1.5].map((lvl) => {
          const y = H / 2 - (lvl / 2.8) * (H / 2 - padY)
          return (
            <line
              key={lvl}
              x1={padX}
              x2={W - padX}
              y1={y}
              y2={y}
              stroke="#334155"
              strokeDasharray="3 4"
              strokeWidth="1"
            />
          )
        })}

        {CHANNELS.map((ch) => (
          <path
            key={ch.key}
            d={makePath(mox[ch.key])}
            fill="none"
            stroke={ch.color}
            strokeWidth="2.2"
            strokeLinecap="round"
            opacity="0.92"
          />
        ))}

        <line
          x1={cursorX}
          x2={cursorX}
          y1={padY / 2}
          y2={H - padY / 2}
          stroke="#F8FAFC"
          strokeWidth="1.2"
          strokeDasharray="4 3"
          opacity="0.7"
        />
      </svg>

      {/* Live readout chips */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-3">
        {CHANNELS.map((ch) => {
          const arr = mox[ch.key] || [0]
          const val = arr[cursor] ?? arr[0] ?? 0
          return (
            <div key={ch.key} className="rounded-lg bg-slate-900 border border-slate-800 px-2.5 py-1.5">
              <div className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: ch.color }} />
                <span className="text-[11px] font-mono font-semibold text-slate-300">{ch.label}</span>
              </div>
              <div className="text-sm font-mono font-bold text-white mt-0.5">{val.toFixed(1)}</div>
            </div>
          )
        })}
      </div>

      {/* Ground-truth ingredient ratio strip */}
      <div className="mt-3 pt-3 border-t border-slate-800/80">
        <div className="text-[11px] uppercase tracking-wider text-slate-400 mb-1.5 font-semibold">
          Ground-Truth Chemical Composition
        </div>
        <div className="flex flex-wrap gap-2">
          {Object.entries(ratios)
            .sort((a, b) => b[1] - a[1])
            .map(([name, frac]) => (
              <div
                key={name}
                className="flex items-center gap-2 rounded-full bg-slate-900 border border-slate-700 px-3 py-1 text-xs"
              >
                <span className="font-semibold text-emerald-300 capitalize">{name}</span>
                <span className="font-mono text-slate-300">{Math.round(frac * 100)}%</span>
              </div>
            ))}
        </div>
      </div>
    </div>
  )
}
