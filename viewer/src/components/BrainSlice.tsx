import React from 'react'
import { Zap, ShieldAlert } from 'lucide-react'
import { LayerSweepEntry } from '../types'

interface Props {
  layerTypes: string[]
  availableLayers: number[]
  selectedLayer: number
  onSelectLayer: (l: number) => void
  scrambled: boolean
  onToggleScrambled: () => void
  sweepStats: LayerSweepEntry[]
}

const TYPE_META: Record<string, { label: string; bg: string; border: string; text: string }> = {
  conv: {
    label: 'ShortConv',
    bg: 'bg-slate-800/70',
    border: 'border-slate-700/70',
    text: 'text-slate-400',
  },
  sliding_attention: {
    label: 'SlidingAttn',
    bg: 'bg-violet-950/60',
    border: 'border-violet-700/50',
    text: 'text-violet-300',
  },
  full_attention: {
    label: 'FullAttn',
    bg: 'bg-sky-950/70',
    border: 'border-sky-600/60',
    text: 'text-sky-300',
  },
}

export const BrainSlice: React.FC<Props> = ({
  layerTypes,
  availableLayers,
  selectedLayer,
  onSelectLayer,
  scrambled,
  onToggleScrambled,
  sweepStats,
}) => {
  const sweepByLayer = new Map(sweepStats.map((s) => [s.layer, s]))
  const currentIdx = Math.max(0, availableLayers.indexOf(selectedLayer))
  const currentStat = sweepByLayer.get(selectedLayer)

  return (
    <div className="flex h-full flex-col rounded-2xl border border-slate-800/80 bg-slate-900/65 p-4 backdrop-blur">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            LFM3-1.7B Brain Slice (24 Layers)
          </h3>
          <p className="text-[11px] text-slate-400">100% Frozen · Pre-Hook Injection Explorer</p>
        </div>
        <button
          onClick={onToggleScrambled}
          className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
            scrambled
              ? 'border-red-500 bg-red-500/20 text-red-300 shadow-[0_0_16px_rgba(239,68,68,0.4)]'
              : 'border-slate-700 bg-slate-800/90 text-slate-300 hover:border-red-500/60 hover:text-red-300'
          }`}
        >
          <ShieldAlert className="h-3.5 w-3.5" />
          {scrambled ? 'SCRAMBLED ON' : 'Scramble Smell'}
        </button>
      </div>

      {/* Interactive Injection Layer Slider */}
      <div className="mb-3 rounded-xl border border-slate-800 bg-slate-950/80 p-3">
        <div className="mb-1.5 flex items-center justify-between text-xs">
          <span className="font-mono text-slate-400">Injection Hook Depth</span>
          <span className="flex items-center gap-1 font-mono font-bold text-amber-300">
            <Zap className="h-3.5 w-3.5" />
            L{selectedLayer} ({selectedLayer === 0 ? 'embed' : layerTypes[selectedLayer]})
          </span>
        </div>
        <input
          type="range"
          min={0}
          max={Math.max(0, availableLayers.length - 1)}
          step={1}
          value={currentIdx}
          onChange={(e) => onSelectLayer(availableLayers[Number(e.target.value)])}
          className="scent-slider w-full"
        />
        <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-400">
          {availableLayers.map((l) => (
            <button
              key={l}
              onClick={() => onSelectLayer(l)}
              className={`rounded px-1 py-0.5 transition ${
                l === selectedLayer ? 'bg-amber-400/20 font-bold text-amber-300' : 'hover:text-slate-200'
              }`}
            >
              L{l}
            </button>
          ))}
        </div>
        {currentStat && (
          <div className="mt-2 grid grid-cols-3 gap-1.5 border-t border-slate-800 pt-2 text-center font-mono text-[10px]">
            <div className="rounded bg-slate-900 px-1.5 py-1">
              <div className="text-slate-500">Scene T1</div>
              <div className="font-bold text-sky-300">{currentStat.scene_top1.toFixed(1)}%</div>
            </div>
            <div className="rounded bg-slate-900 px-1.5 py-1">
              <div className="text-slate-500">Mat Bal</div>
              <div className="font-bold text-emerald-300">{currentStat.material_bal.toFixed(1)}%</div>
            </div>
            <div className="rounded bg-slate-900 px-1.5 py-1">
              <div className="text-slate-500">Obj Bal</div>
              <div className="font-bold text-violet-300">{currentStat.object_bal.toFixed(1)}%</div>
            </div>
          </div>
        )}
      </div>

      {/* 24-Layer Tri-Hybrid Stack */}
      <div className="flex flex-1 flex-col gap-1 overflow-y-auto pr-0.5">
        {layerTypes.map((ltype, idx) => {
          const meta = TYPE_META[ltype] || TYPE_META.conv
          const isTarget = idx === selectedLayer
          const isPost = idx >= selectedLayer
          const isSelectable = availableLayers.includes(idx)
          const st = sweepByLayer.get(idx)

          return (
            <button
              key={idx}
              disabled={!isSelectable}
              onClick={() => isSelectable && onSelectLayer(idx)}
              className={`group flex items-center justify-between rounded-md border px-2 py-1 text-left font-mono text-[10px] transition ${
                isTarget
                  ? scrambled
                    ? 'border-red-400 bg-red-500/25 text-red-100 shadow-[0_0_16px_rgba(239,68,68,0.45)]'
                    : 'border-amber-400 bg-amber-400/20 text-amber-100 shadow-[0_0_16px_rgba(251,191,36,0.38)]'
                  : `${meta.bg} ${meta.border} ${meta.text} ${
                      isSelectable ? 'cursor-pointer hover:border-emerald-400/60' : 'cursor-default opacity-65'
                    }`
              }`}
            >
              <div className="flex items-center gap-2">
                <span className="w-6 font-bold">L{String(idx).padStart(2, '0')}</span>
                <span>{meta.label}</span>
              </div>
              <div className="flex items-center gap-2">
                {isTarget && (
                  <span className="rounded bg-amber-400/30 px-1.5 py-0.2 text-[9px] font-bold uppercase text-amber-200">
                    {scrambled ? '⚡ SCRAMBLED' : '⚡ ODOR HOOK'}
                  </span>
                )}
                {!isTarget && isPost && ltype === 'full_attention' && (
                  <span className="text-[9px] text-emerald-400/90">● reads odor KV</span>
                )}
                {st && <span className="text-[10px] text-slate-300">{st.composite.toFixed(0)}%</span>}
              </div>
            </button>
          )
        })}
      </div>
    </div>
  )
}
