import React, { useEffect, useState } from 'react'
import {
  Activity,
  FlaskConical,
  Layers,
  BarChart3,
  Compass,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  Film,
} from 'lucide-react'
import { DemoBundle } from './types'
import { Sniffoscope } from './components/Sniffoscope'
import { BrainSlice } from './components/BrainSlice'
import { SmellMixer } from './components/SmellMixer'
import { SweepAndLens } from './components/SweepAndLens'
import { BenchmarksView } from './components/BenchmarksView'
import { UmapExplorer } from './components/UmapExplorer'

type Tab = 'lab' | 'mixer' | 'sweep' | 'benchmarks' | 'umap'

export default function App() {
  const [bundle, setBundle] = useState<DemoBundle | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tab, setTab] = useState<Tab>('lab')
  const [sampleIdx, setSampleIdx] = useState(0)
  const [sceneFilter, setSceneFilter] = useState<string>('all')
  const [selectedLayer, setSelectedLayer] = useState(14)
  const [scrambled, setScrambled] = useState(false)
  const [cinemaMode, setCinemaMode] = useState(false)
  const [descMode, setDescMode] = useState<'rich' | 'open'>('rich')

  useEffect(() => {
    fetch('/data/demo_bundle.json')
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading /data/demo_bundle.json`)
        return r.json()
      })
      .then((d: DemoBundle) => {
        setBundle(d)
        setSelectedLayer(d.meta.best_layer)
      })
      .catch((e) => setError(String(e)))
  }, [])

  if (error) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6">
        <div className="max-w-lg rounded-2xl border border-red-500/40 bg-slate-900 p-6 text-center">
          <h1 className="text-lg font-bold text-red-300">Demo Data Bundle Not Found</h1>
          <p className="mt-2 text-sm text-slate-400">{error}</p>
          <p className="mt-3 font-mono text-xs text-slate-300">
            Run: uv run python scripts/analysis/04_export_viewer_bundle.py
          </p>
        </div>
      </div>
    )
  }

  if (!bundle) {
    return (
      <div className="flex min-h-screen items-center justify-center font-mono text-sm text-emerald-400">
        Loading ScentLM Digital Nose Lab...
      </div>
    )
  }

  const allScenes = Array.from(new Set(bundle.curated_samples.map((s) => s.ground_truth.scene))).sort()
  const filteredSamples =
    sceneFilter === 'all'
      ? bundle.curated_samples
      : bundle.curated_samples.filter((s) => s.ground_truth.scene === sceneFilter)

  const sample = bundle.curated_samples[Math.min(sampleIdx, bundle.curated_samples.length - 1)]
  const layerKey = String(selectedLayer)
  const layerPred = sample.by_layer[layerKey] || Object.values(sample.by_layer)[0]

  const displayedTop5 = scrambled ? sample.shuffled.top5_materials : layerPred.top5_materials
  const displayedGen = scrambled ? sample.shuffled.joint_generation : layerPred.joint_generation
  const displayedIndoor = scrambled ? sample.shuffled.indoor : sample.zero_shot_answers.indoor
  const displayedState = scrambled ? sample.shuffled.material_state : sample.zero_shot_answers.material_state

  const indoorMatch = displayedIndoor.toLowerCase().includes(sample.ground_truth.indoor.toLowerCase())
  const stateMatch = displayedState.toLowerCase().includes(sample.ground_truth.material_state.toLowerCase())

  return (
    <div className={`mx-auto px-4 py-4 ${cinemaMode ? 'max-w-[1440px]' : 'max-w-[1560px]'}`}>
      {/* Header Bar */}
      <header className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/90 bg-slate-900/75 px-4 py-3 backdrop-blur">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-400 to-sky-500 font-mono text-sm font-black text-slate-950 shadow-lg shadow-emerald-500/20">
            S3
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-extrabold tracking-tight text-white">
                ScentLM <span className="font-normal text-slate-400">// Digital Nose Lab</span>
              </h1>
              <span className="rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                LFM3-1.7B · 100% FROZEN
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Mid-layer olfactory injection of raw 32-ch Cyranose 320 waveforms (New York Smells)
            </p>
          </div>
        </div>

        {/* Nav Tabs */}
        <nav className="flex flex-wrap items-center gap-1.5">
          {(
            [
              ['lab', 'Sniff & Brain Slice', Activity],
              ['mixer', 'Smell Alchemy', FlaskConical],
              ['sweep', 'Layer Sweep & Lens', Layers],
              ['benchmarks', 'Benchmarks & Zero-Shot', BarChart3],
              ['umap', 'NYC Smell Map', Compass],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={`flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                tab === id
                  ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/50'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}

          <button
            onClick={() => setCinemaMode((c) => !c)}
            title="Toggle X-Demo compact framing"
            className={`ml-1 flex items-center gap-1 rounded-xl border px-2.5 py-1.5 font-mono text-[11px] ${
              cinemaMode
                ? 'border-amber-400 bg-amber-400/20 text-amber-200'
                : 'border-slate-700 bg-slate-800/70 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Film className="h-3.5 w-3.5" />
            X-Demo
          </button>
        </nav>
      </header>

      {/* TAB 1: Hero Sniff-oscope + LFM3 Brain Slice + Blind Zero-Shot Readout */}
      {tab === 'lab' && (
        <div className="space-y-4">
          {/* Scene Filter Pills + Curated Diverse NYC Sample Strip */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-slate-500">
                Filter Scene ({filteredSamples.length}/{bundle.curated_samples.length}):
              </span>
              <button
                onClick={() => setSceneFilter('all')}
                className={`rounded-lg border px-2 py-0.5 font-mono text-[10px] transition ${
                  sceneFilter === 'all'
                    ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                    : 'border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200'
                }`}
              >
                All ({bundle.curated_samples.length})
              </button>
              {allScenes.map((sc) => {
                const cnt = bundle.curated_samples.filter((s) => s.ground_truth.scene === sc).length
                return (
                  <button
                    key={sc}
                    onClick={() => {
                      setSceneFilter(sc)
                      const firstIdx = bundle.curated_samples.findIndex((s) => s.ground_truth.scene === sc)
                      if (firstIdx >= 0) setSampleIdx(firstIdx)
                    }}
                    className={`rounded-lg border px-2 py-0.5 font-mono text-[10px] capitalize transition ${
                      sceneFilter === sc
                        ? 'border-sky-400 bg-sky-500/20 text-sky-200'
                        : 'border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {sc} ({cnt})
                  </button>
                )
              })}
            </div>
            <div className="flex gap-2 overflow-x-auto pb-1">
              {filteredSamples.map((s) => {
                const origIdx = bundle.curated_samples.findIndex((x) => x.test_idx === s.test_idx)
                return (
                  <button
                    key={s.test_idx}
                    onClick={() => setSampleIdx(origIdx)}
                    className={`shrink-0 rounded-xl border px-3 py-2 text-left transition ${
                      origIdx === sampleIdx
                        ? 'border-emerald-400 bg-emerald-500/15 shadow-[0_0_15px_rgba(16,185,129,0.2)]'
                        : 'border-slate-800 bg-slate-900/70 hover:border-slate-600'
                    }`}
                  >
                    <div className="text-xs font-bold capitalize text-slate-100">{s.ground_truth.object}</div>
                    <div className="font-mono text-[10px] text-slate-400">
                      {s.ground_truth.material} · {s.ground_truth.scene}
                    </div>
                  </button>
                )
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Left Column: Sniff-oscope + Ground Truth + Zero-Shot */}
            <div className="space-y-4 lg:col-span-5">
              <Sniffoscope
                waveform={sample.waveform}
                scrambled={scrambled}
                title={`${sample.ground_truth.object} (${sample.ground_truth.object_label}) — ${sample.location}`}
                env={sample.env}
              />

              {/* Blind Zero-Shot Semantic Transfer Panel */}
              <div className="rounded-2xl border border-violet-500/30 bg-slate-900/70 p-4 backdrop-blur">
                <div className="mb-3 flex items-center justify-between">
                  <div className="flex items-center gap-1.5">
                    <Sparkles className="h-4 w-4 text-violet-400" />
                    <span className="text-xs font-bold uppercase tracking-wider text-violet-200">
                      Blind Zero-Shot Probes (Never Trained On)
                    </span>
                  </div>
                  <span className="font-mono text-[10px] text-slate-400">Layer L{bundle.meta.best_layer}</span>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-3">
                    <div className="font-mono text-[10px] text-slate-400">Q: Indoors or Outdoors?</div>
                    <div className="mt-1 flex items-center justify-between">
                      <span className={`text-sm font-bold capitalize ${scrambled ? 'text-red-300' : 'text-emerald-300'}`}>
                        {displayedIndoor}
                      </span>
                      {indoorMatch ? (
                        <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                      ) : (
                        <AlertTriangle className="h-4 w-4 text-amber-400" />
                      )}
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                      Truth: {sample.ground_truth.indoor}
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-3">
                    <div className="font-mono text-[10px] text-slate-400">Q: Biotic or Abiotic?</div>
                    <div className="mt-1 flex items-center justify-between">
                      <span className={`text-sm font-bold capitalize ${scrambled ? 'text-red-300' : 'text-sky-300'}`}>
                        {displayedState}
                      </span>
                      {stateMatch ? (
                        <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                      ) : (
                        <AlertTriangle className="h-4 w-4 text-amber-400" />
                      )}
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                      Truth: {sample.ground_truth.material_state}
                    </div>
                  </div>
                </div>

                <div className="mt-2.5 space-y-1.5 rounded-xl border border-slate-800 bg-slate-950/90 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px]">
                    <span className="font-semibold text-violet-300">
                      {scrambled ? 'RAW OUTPUT (SHUFFLED CONTROL)' : 'RAW MODEL OUTPUT (AS-IS · ZERO-SHOT)'}
                    </span>
                    {!scrambled && sample.zero_shot_answers.rich_assistant_analysis && (
                      <div className="flex gap-1">
                        <button
                          onClick={() => setDescMode('rich')}
                          className={`rounded px-1.5 py-0.5 ${
                            descMode === 'rich' ? 'bg-emerald-500/25 text-emerald-300' : 'bg-slate-800 text-slate-400'
                          }`}
                        >
                          Rich Analysis
                        </button>
                        <button
                          onClick={() => setDescMode('open')}
                          className={`rounded px-1.5 py-0.5 ${
                            descMode === 'open' ? 'bg-emerald-500/25 text-emerald-300' : 'bg-slate-800 text-slate-400'
                          }`}
                        >
                          Short Desc
                        </button>
                      </div>
                    )}
                  </div>
                  <div className="font-mono text-[10px] text-slate-500">
                    {descMode === 'rich' && sample.zero_shot_answers.rich_assistant_analysis && !scrambled
                      ? `> <odor ×16 @ L${bundle.meta.best_layer}> Imagine you are an AI assistant with a digital nose. Describe in 2-3 detailed sentences what you smell...`
                      : `> <odor ×16 @ L${bundle.meta.best_layer}> Describe what you smell from this olfactory trace in 1-2 vivid sentences...`}
                  </div>
                  <pre
                    className={`whitespace-pre-wrap break-words rounded-lg border border-slate-800/90 bg-black/50 p-2.5 font-mono text-xs leading-relaxed ${
                      scrambled ? 'text-red-300' : 'text-emerald-300'
                    }`}
                  >
                    {scrambled
                      ? sample.shuffled.open_description || sample.shuffled.joint_generation
                      : descMode === 'rich' && sample.zero_shot_answers.rich_assistant_analysis
                        ? sample.zero_shot_answers.rich_assistant_analysis
                        : sample.zero_shot_answers.open_description}
                  </pre>
                </div>
              </div>
            </div>

            {/* Center Column: Interactive 24-Layer Brain Slice */}
            <div className="lg:col-span-3">
              <BrainSlice
                layerTypes={bundle.meta.layer_types}
                availableLayers={bundle.meta.viewer_layers}
                selectedLayer={selectedLayer}
                onSelectLayer={setSelectedLayer}
                scrambled={scrambled}
                onToggleScrambled={() => setScrambled((s) => !s)}
                sweepStats={bundle.layer_sweep}
              />
            </div>

            {/* Right Column: Live Frozen LFM3-1.7B Output */}
            <div className="space-y-4 lg:col-span-4">
              <div
                className={`rounded-2xl border p-4 backdrop-blur transition ${
                  scrambled
                    ? 'border-red-500/50 bg-red-950/20'
                    : 'border-slate-800/80 bg-slate-900/65'
                }`}
              >
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-300">
                    Frozen LFM3-1.7B Decode
                  </span>
                  <span
                    className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-bold ${
                      scrambled ? 'bg-red-500/20 text-red-300' : 'bg-emerald-500/20 text-emerald-300'
                    }`}
                  >
                    {scrambled ? 'SHUFFLED CONTROL' : `INJECTED @ L${selectedLayer}`}
                  </span>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-3.5 font-mono text-xs leading-relaxed">
                  <div className="text-slate-500">&gt; Prompt: &lt;odor ×16&gt; Identify scene, material &amp; object.</div>
                  <div className={`mt-2 text-sm font-semibold ${scrambled ? 'text-red-300' : 'text-emerald-300'}`}>
                    {displayedGen}
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-3 gap-2 rounded-xl border border-slate-800/80 bg-slate-950/60 p-2.5 text-center">
                  <div>
                    <div className="font-mono text-[10px] text-slate-500">True Scene</div>
                    <div className="truncate text-xs font-semibold capitalize text-slate-200">
                      {sample.ground_truth.scene}
                    </div>
                  </div>
                  <div>
                    <div className="font-mono text-[10px] text-slate-500">True Material</div>
                    <div className="truncate text-xs font-semibold capitalize text-emerald-300">
                      {sample.ground_truth.material}
                    </div>
                  </div>
                  <div>
                    <div className="font-mono text-[10px] text-slate-500">True Object</div>
                    <div className="truncate text-xs font-semibold capitalize text-sky-300">
                      {sample.ground_truth.object}
                    </div>
                  </div>
                </div>
              </div>

              {/* Top-5 Material Probabilities */}
              <div className="rounded-2xl border border-slate-800/80 bg-slate-900/65 p-4 backdrop-blur">
                <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Top-5 Material Probabilities (51-Class Closed Set)
                </h3>
                <div className="space-y-2.5">
                  {displayedTop5.map((item) => {
                    const isTruth = item.label.toLowerCase() === sample.ground_truth.material.toLowerCase()
                    return (
                      <div key={item.label} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className={`font-medium capitalize ${isTruth ? 'font-bold text-emerald-300' : 'text-slate-200'}`}>
                            {item.label} {isTruth && '✓'}
                          </span>
                          <span className="font-mono text-slate-300">{(item.prob * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              scrambled
                                ? 'bg-red-400'
                                : isTruth
                                  ? 'bg-emerald-400'
                                  : 'bg-sky-500/80'
                            }`}
                            style={{ width: `${Math.min(100, item.prob * 100)}%` }}
                          />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>

              {/* Top-3 Scene Probabilities */}
              {!scrambled && (
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/65 p-4 backdrop-blur">
                  <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Top-3 Scene Probabilities (8-Class)
                  </h3>
                  <div className="space-y-2">
                    {layerPred.top3_scenes.map((s) => (
                      <div key={s.label} className="flex items-center gap-2 text-xs">
                        <span className="w-28 truncate capitalize text-slate-300">{s.label}</span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className="h-full rounded-full bg-violet-400"
                            style={{ width: `${Math.min(100, s.prob * 100)}%` }}
                          />
                        </div>
                        <span className="w-11 text-right font-mono text-[11px] text-slate-400">
                          {(s.prob * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {tab === 'mixer' && <SmellMixer pairs={bundle.interpolations} />}
      {tab === 'sweep' && (
        <SweepAndLens
          sweep={bundle.layer_sweep}
          layerTypes={bundle.meta.layer_types}
          bestLayer={bundle.meta.best_layer}
          logitLens={bundle.logit_lens}
        />
      )}
      {tab === 'benchmarks' && <BenchmarksView bundle={bundle} />}
      {tab === 'umap' && (
        <UmapExplorer
          points={bundle.umap_points}
          onSelectCurated={(testIdx) => {
            const found = bundle.curated_samples.findIndex((s) => s.test_idx === testIdx)
            if (found >= 0) {
              setSampleIdx(found)
              setTab('lab')
            }
          }}
        />
      )}
    </div>
  )
}
