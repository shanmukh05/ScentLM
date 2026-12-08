import React, { useEffect, useRef, useState } from 'react'
import { Play, Pause, Activity } from 'lucide-react'

interface Props {
  waveform: number[][] // [32, 32]
  scrambled: boolean
  title: string
  env: { temperature: number; humidity: number; pid: number }
}

const CHANNEL_COLORS = Array.from({ length: 32 }, (_, i) => {
  const hue = Math.round((i / 32) * 240 + 145) % 360
  return `hsl(${hue}, 88%, 62%)`
})

export const Sniffoscope: React.FC<Props> = ({ waveform, scrambled, title, env }) => {
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const radarCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const [playing, setPlaying] = useState(true)
  const [step, setStep] = useState(24)

  // Reset playhead when sample changes
  useEffect(() => {
    setStep(0)
    setPlaying(true)
  }, [waveform, scrambled])

  useEffect(() => {
    if (!playing) return
    const id = window.setInterval(() => {
      setStep((s) => (s + 1) % 32)
    }, 95)
    return () => window.clearInterval(id)
  }, [playing])

  // Draw 32-channel waveform oscilloscope
  useEffect(() => {
    const canvas = waveCanvasRef.current
    if (!canvas || !waveform?.length) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = window.devicePixelRatio || 1
    const W = canvas.clientWidth
    const H = canvas.clientHeight
    canvas.width = W * dpr
    canvas.height = H * dpr
    ctx.scale(dpr, dpr)

    ctx.clearRect(0, 0, W, H)

    // Subtle grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)'
    ctx.lineWidth = 1
    for (let g = 1; g < 4; g++) {
      const y = (H / 4) * g
      ctx.beginPath()
      ctx.moveTo(0, y)
      ctx.lineTo(W, y)
      ctx.stroke()
    }

    // Baseline -> Active sniff divider at t = 7.5
    const splitX = (7.5 / 31) * W
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)'
    ctx.setLineDash([4, 4])
    ctx.beginPath()
    ctx.moveTo(splitX, 0)
    ctx.lineTo(splitX, H)
    ctx.stroke()
    ctx.setLineDash([])

    // Find scale
    let maxAbs = 0.5
    for (const row of waveform) {
      for (const v of row) {
        if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v)
      }
    }
    const yScale = (H * 0.42) / maxAbs
    const midY = H * 0.5

    // Draw 32 polymer channels
    const nSteps = waveform.length
    for (let ch = 0; ch < 32; ch++) {
      const permCh = scrambled ? (ch * 13 + 7) % 32 : ch
      ctx.beginPath()
      ctx.strokeStyle = scrambled ? 'rgba(239, 68, 68, 0.55)' : CHANNEL_COLORS[ch]
      ctx.lineWidth = ch % 4 === 0 ? 1.5 : 0.9
      ctx.globalAlpha = 0.72
      for (let t = 0; t < nSteps; t++) {
        const x = (t / (nSteps - 1)) * W
        const rawV = waveform[t]?.[permCh] ?? 0
        const v = scrambled ? rawV * ((t % 2 === 0 ? 1 : -1) * 0.9) : rawV
        const y = midY - v * yScale
        if (t === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      }
      ctx.stroke()
    }
    ctx.globalAlpha = 1

    // Glowing Playhead
    const px = (step / 31) * W
    const grad = ctx.createLinearGradient(px - 18, 0, px + 4, 0)
    grad.addColorStop(0, 'rgba(16, 185, 129, 0)')
    grad.addColorStop(1, scrambled ? 'rgba(239, 68, 68, 0.35)' : 'rgba(16, 185, 129, 0.35)')
    ctx.fillStyle = grad
    ctx.fillRect(px - 18, 0, 22, H)

    ctx.strokeStyle = scrambled ? '#ef4444' : '#34d399'
    ctx.lineWidth = 2
    ctx.beginPath()
    ctx.moveTo(px, 0)
    ctx.lineTo(px, H)
    ctx.stroke()
  }, [waveform, step, scrambled])

  // Draw 32-spoke Cyranose Chemical Radar at current time step
  useEffect(() => {
    const canvas = radarCanvasRef.current
    if (!canvas || !waveform?.length) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = window.devicePixelRatio || 1
    const W = canvas.clientWidth
    const H = canvas.clientHeight
    canvas.width = W * dpr
    canvas.height = H * dpr
    ctx.scale(dpr, dpr)
    ctx.clearRect(0, 0, W, H)

    const cx = W / 2
    const cy = H / 2
    const R = Math.min(W, H) * 0.42

    // Concentric rings
    for (let ring = 1; ring <= 3; ring++) {
      ctx.beginPath()
      ctx.arc(cx, cy, (R / 3) * ring, 0, Math.PI * 2)
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)'
      ctx.lineWidth = 1
      ctx.stroke()
    }

    const row = waveform[Math.min(step, waveform.length - 1)] || []
    let maxAbs = 0.6
    for (const r of waveform) for (const v of r) if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v)

    ctx.beginPath()
    for (let ch = 0; ch < 32; ch++) {
      const permCh = scrambled ? (ch * 13 + 7) % 32 : ch
      const angle = (ch / 32) * Math.PI * 2 - Math.PI / 2
      const norm = Math.tanh((row[permCh] ?? 0) / (maxAbs * 0.7))
      const radius = R * (0.52 + 0.44 * norm)
      const x = cx + Math.cos(angle) * radius
      const y = cy + Math.sin(angle) * radius
      if (ch === 0) ctx.moveTo(x, y)
      else ctx.lineTo(x, y)
    }
    ctx.closePath()
    ctx.fillStyle = scrambled ? 'rgba(239, 68, 68, 0.20)' : 'rgba(16, 185, 129, 0.22)'
    ctx.fill()
    ctx.strokeStyle = scrambled ? '#f87171' : '#34d399'
    ctx.lineWidth = 2
    ctx.stroke()

    // Glowing sensor tips
    for (let ch = 0; ch < 32; ch += 2) {
      const permCh = scrambled ? (ch * 13 + 7) % 32 : ch
      const angle = (ch / 32) * Math.PI * 2 - Math.PI / 2
      const norm = Math.tanh((row[permCh] ?? 0) / (maxAbs * 0.7))
      const radius = R * (0.52 + 0.44 * norm)
      ctx.beginPath()
      ctx.arc(cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius, 2.3, 0, Math.PI * 2)
      ctx.fillStyle = scrambled ? '#ef4444' : CHANNEL_COLORS[ch]
      ctx.fill()
    }
  }, [waveform, step, scrambled])

  return (
    <div className="rounded-2xl border border-slate-800/80 bg-slate-900/65 p-4 backdrop-blur">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className={`h-4 w-4 ${scrambled ? 'text-red-400' : 'text-emerald-400'}`} />
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            32-Channel Cyranose Sniff-oscope
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded-md bg-slate-800/90 px-2 py-0.5 font-mono text-[11px] text-slate-300">
            t={step < 8 ? `BASE ${step}` : `SNIFF +${step - 7}`}
          </span>
          <button
            onClick={() => setPlaying((p) => !p)}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-emerald-500/50 hover:text-emerald-300"
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {playing ? 'Pause' : 'Sniff'}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-12">
        <div className="relative sm:col-span-8">
          <canvas ref={waveCanvasRef} className="h-44 w-full rounded-xl bg-slate-950/90 ring-1 ring-slate-800" />
          <div className="pointer-events-none absolute left-2 top-2 flex gap-2 text-[10px] font-mono">
            <span className="rounded bg-slate-900/85 px-1.5 py-0.5 text-slate-400">BASELINE (0..7)</span>
            <span className="rounded bg-slate-900/85 px-1.5 py-0.5 text-sky-400">ACTIVE SNIFF (8..31)</span>
          </div>
        </div>
        <div className="relative flex flex-col items-center justify-center sm:col-span-4">
          <canvas ref={radarCanvasRef} className="h-44 w-full rounded-xl bg-slate-950/90 ring-1 ring-slate-800" />
          <span className="pointer-events-none absolute bottom-2 text-[10px] font-mono text-slate-400">
            32-Polymer Fingerprint
          </span>
        </div>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span className="truncate font-medium text-slate-200">{title}</span>
        <div className="flex gap-3 font-mono text-[11px]">
          <span>Temp: {env.temperature}°C</span>
          <span>RH: {env.humidity}%</span>
          <span>VOC PID: {env.pid}</span>
        </div>
      </div>
    </div>
  )
}
