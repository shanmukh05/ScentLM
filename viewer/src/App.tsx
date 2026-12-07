import React, { useEffect, useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Brain,
  CheckCircle2,
  FlaskConical,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
} from 'lucide-react'
import { SmellNetBundle, SmellNetSample } from './types'
import { MoxSniffoscope } from './components/MoxSniffoscope'
import { ProofLab } from './components/ProofLab'
import { ShowdownBenchmarks } from './components/ShowdownBenchmarks'
import { SmellNetBrainLens } from './components/SmellNetBrainLens'
import { SmellNetLatentMap } from './components/SmellNetLatentMap'

type Tab = 'lab' | 'proofs' | 'brain' | 'benchmarks' | 'latent'
type BucketFilter = 'all' | 'unseen_mixture' | 'held_out_food' | 'allergen' | 'seen_mixture' | 'base'

const BUCKET_BADGE: Record<string, { label: string; cls: string }> = {
  held_out_food: { label: 'HELD-OUT', cls: 'bg-violet-500/20 text-violet-300 border-violet-400/40' },
  unseen_mixture: { label: 'UNSEEN MIX', cls: 'bg-amber-500/20 text-amber-300 border-amber-400/40' },
  seen_mixture: { label: 'SEEN MIX', cls: 'bg-sky-500/20 text-sky-300 border-sky-400/40' },
}

export default function App() {
  const [bundle, setBundle] = useState<SmellNetBundle | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tab, setTab] = useState<Tab>('lab')
  const [activeLayerKey, setActiveLayerKey] = useState<string>('L12')
  const [filter, setFilter] = useState<BucketFilter>('all')
  const [query, setQuery] = useState('')
  const [selectedId, setSelectedId] = useState<string>('smell_00')

  useEffect(() => {
    fetch('/data/smellnet_bundle.json')
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.json()
      })
      .then((data: SmellNetBundle) => {
        setBundle(data)
        const bestK = data.meta.best_layer_key || Object.keys(data.gallery_by_layer)[0]
        setActiveLayerKey(bestK)
        const firstShowcase =
          data.gallery_by_layer[bestK]?.samples.find((s) => s.is_held_out_food && s.is_nut_allergen) ||
          data.gallery_by_layer[bestK]?.samples[0]
        if (firstShowcase) setSelectedId(firstShowcase.id)
      })
      .catch((e) => setError(String(e)))
  }, [])

  const samples: SmellNetSample[] = useMemo(() => {
    if (!bundle) return []
    const raw = bundle.gallery_by_layer[activeLayerKey]?.samples || []
    const orderRank = (s: SmellNetSample) => {
      if (s.bucket.startsWith('base_')) return 0
      if (s.bucket === 'seen_mixture') return 1
      if (s.is_held_out_food) return 2
      return 3
    }
    return [...raw].sort((a, b) => orderRank(a) - orderRank(b))
  }, [bundle, activeLayerKey])

  const filteredSamples = useMemo(() => {
    return samples.filter((s) => {
      if (filter === 'unseen_mixture' && s.bucket !== 'unseen_mixture') return false
      if (filter === 'held_out_food' && !s.is_held_out_food) return false
      if (filter === 'allergen' && !s.is_nut_allergen) return false
      if (filter === 'seen_mixture' && s.bucket !== 'seen_mixture') return false
      if (filter === 'base' && !s.bucket.startsWith('base_')) return false
      if (query.trim()) {
        const q = query.toLowerCase()
        return (
          s.display_name.toLowerCase().includes(q) ||
          s.category.toLowerCase().includes(q) ||
          s.raw_outputs.scentlm.toLowerCase().includes(q)
        )
      }
      return true
    })
  }, [samples, filter, query])

  const selected: SmellNetSample | undefined = useMemo(
    () => samples.find((s) => s.id === selectedId) || filteredSamples[0] || samples[0],
    [samples, filteredSamples, selectedId],
  )

  if (error) {
    return (
      <div className="min-h-screen bg-slate-950 text-slate-200 flex items-center justify-center p-6">
        <div className="max-w-md rounded-xl bg-slate-900 border border-rose-500/40 p-6 text-center space-y-2">
          <AlertTriangle className="w-8 h-8 text-rose-400 mx-auto" />
          <h1 className="text-lg font-bold">Failed to load SmellNet 2.0 bundle</h1>
          <p className="text-xs text-slate-400 font-mono">{error}</p>
        </div>
      </div>
    )
  }

  if (!bundle || !selected) {
    return (
      <div className="min-h-screen bg-slate-950 text-slate-300 flex items-center justify-center">
        <div className="text-sm font-mono animate-pulse">Loading ScentLM 2.0 (SmellNet + Frozen LFM3-1.7B)...</div>
      </div>
    )
  }

  const layerKeys = Object.keys(bundle.showdown_all_layers).sort()
  const activeLayerNum = bundle.showdown_all_layers[activeLayerKey]?.injection_layer ?? bundle.meta.best_layer
  const paramsM = (bundle.meta.adapter_params.total_adapter_params / 1e6).toFixed(2)

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-emerald-400 to-teal-600 flex items-center justify-center shadow-lg shadow-emerald-500/20">
              <FlaskConical className="w-5 h-5 text-slate-950" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-extrabold tracking-tight text-white">
                  ScentLM 2.0
                </h1>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-emerald-500/15 text-emerald-300 border border-emerald-400/30">
                  {paramsM}M ADAPTER · 0.11% OF LFM3-1.7B
                </span>
                <span className="hidden md:inline-block px-2 py-0.5 rounded-full text-[10px] font-mono bg-slate-800 text-slate-300 border border-slate-700">
                  DeweiFeng/SmellNet · GC-MS + Zero-Template KL
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Raw 4-ch MOX gas streams → GC-MS chemical alignment → mid-layer injection into 100% frozen LiquidAI/LFM3-1.7B
              </p>
            </div>
          </div>

          {/* Layer Selector + Tabs */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center rounded-lg bg-slate-900 border border-slate-800 p-0.5">
              {layerKeys.map((lk) => (
                <button
                  key={lk}
                  onClick={() => setActiveLayerKey(lk)}
                  className={`px-2.5 py-1 rounded-md text-xs font-mono font-semibold transition ${
                    activeLayerKey === lk
                      ? 'bg-amber-500 text-slate-950'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {lk}
                  {lk === bundle.meta.best_layer_key ? ' ★' : ''}
                </button>
              ))}
            </div>

            <nav className="flex items-center rounded-lg bg-slate-900 border border-slate-800 p-0.5">
              {(
                [
                  { id: 'lab', label: 'Live Blind Lab', icon: Activity },
                  ...(bundle.proof_suite ? [{ id: 'proofs', label: 'Modality Proofs', icon: ShieldCheck }] : []),
                  { id: 'benchmarks', label: 'Showdown', icon: BarChart3 },
                  { id: 'brain', label: 'LFM3 Brain & Lens', icon: Brain },
                  { id: 'latent', label: 'Latent Space', icon: Sparkles },
                ] as { id: Tab; label: string; icon: React.ComponentType<any> }[]
              ).map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  onClick={() => setTab(id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition ${
                    tab === id
                      ? 'bg-emerald-500 text-slate-950'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {label}
                </button>
              ))}
            </nav>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-[1440px] mx-auto px-4 sm:px-6 py-5">
        {tab === 'lab' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* Left Sidebar: 60 Diverse Blind Samples */}
            <aside className="lg:col-span-4 xl:col-span-3 rounded-xl bg-slate-900 border border-slate-800 flex flex-col max-h-[calc(100vh-110px)]">
              <div className="p-3 border-b border-slate-800 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-300">
                    Blind Test Gallery ({filteredSamples.length}/{samples.length})
                  </span>
                </div>
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-2.5" />
                  <input
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Filter foods, mixes, raw output..."
                    className="w-full rounded-lg bg-slate-950 border border-slate-800 pl-8 pr-3 py-1.5 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-emerald-400"
                  />
                </div>
                <div className="flex flex-wrap gap-1">
                  {(
                    [
                      ['all', 'All'],
                      ['unseen_mixture', 'Unseen Mix'],
                      ['held_out_food', 'Held-Out 5'],
                      ['allergen', 'Nut Allergens'],
                      ['seen_mixture', 'Seen Mix'],
                      ['base', 'Base Foods'],
                    ] as [BucketFilter, string][]
                  ).map(([fk, lbl]) => (
                    <button
                      key={fk}
                      onClick={() => setFilter(fk)}
                      className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition ${
                        filter === fk
                          ? 'bg-emerald-500 text-slate-950 font-bold'
                          : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <div className="overflow-y-auto divide-y divide-slate-800/70 flex-1">
                {filteredSamples.map((s) => {
                  const isSel = s.id === selected.id
                  const badge = BUCKET_BADGE[s.bucket]
                  return (
                    <button
                      key={s.id}
                      onClick={() => setSelectedId(s.id)}
                      className={`w-full text-left px-3 py-2.5 transition ${
                        isSel ? 'bg-emerald-500/15 border-l-2 border-emerald-400' : 'hover:bg-slate-800/50'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-white capitalize truncate">
                          {s.display_name}
                        </span>
                        {s.is_nut_allergen && (
                          <span className="shrink-0 px-1.5 py-0.5 rounded text-[9px] font-mono font-bold bg-rose-500/20 text-rose-300 border border-rose-500/30">
                            NUT
                          </span>
                        )}
                      </div>
                      <div className="flex items-center justify-between mt-1 gap-1.5">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9px] font-mono border ${
                            badge
                              ? badge.cls
                              : 'bg-slate-800 text-slate-300 border-slate-700 uppercase'
                          }`}
                        >
                          {badge ? badge.label : s.category}
                        </span>
                        <span className="text-[10px] font-mono text-slate-400">
                          GC-MS cos {s.gcms_cosine_to_gt.toFixed(2)}
                        </span>
                      </div>
                    </button>
                  )
                })}
              </div>
            </aside>

            {/* Right Main Stage */}
            <section className="lg:col-span-8 xl:col-span-9 space-y-4">
              {/* Sample Banner */}
              <div className="rounded-xl bg-slate-900 border border-slate-800 p-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-mono text-slate-400">{selected.id}</span>
                    <h2 className="text-lg font-extrabold text-white capitalize">
                      {selected.display_name}
                    </h2>
                    {selected.is_held_out_food && (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-violet-500/20 text-violet-300 border border-violet-400/40">
                        ★ HELD-OUT ZERO-SHOT FOOD (UNSEEN IN STAGES 1 & 2)
                      </span>
                    )}
                    {selected.bucket === 'unseen_mixture' && (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-amber-500/20 text-amber-300 border border-amber-400/40">
                        UNSEEN MIXTURE COMBINATION
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    Source split: <span className="font-mono text-slate-200">{selected.source}</span> · Category:{' '}
                    <span className="capitalize text-slate-200">{selected.category}</span> · GC-MS Cosine to GT:{' '}
                    <span className="font-mono text-emerald-400 font-bold">{selected.gcms_cosine_to_gt.toFixed(3)}</span>
                  </p>
                </div>

                {/* Allergen Ground Truth + Zero-Shot Status Pill */}
                <div
                  className={`flex items-center gap-2.5 rounded-xl px-3.5 py-2 border ${
                    selected.is_nut_allergen
                      ? 'bg-rose-500/15 border-rose-500/40 text-rose-200'
                      : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-200'
                  }`}
                >
                  {selected.is_nut_allergen ? (
                    <ShieldAlert className="w-5 h-5 text-rose-400" />
                  ) : (
                    <ShieldCheck className="w-5 h-5 text-emerald-400" />
                  )}
                  <div className="text-xs">
                    <div className="font-bold">
                      {selected.is_nut_allergen ? 'Contains Tree-Nut Allergen' : 'No Tree-Nut Allergen'}
                    </div>
                    <div className="font-mono text-[11px] opacity-85">
                      Zero-Shot P(Nut=Yes): {(selected.allergen_yes_prob * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
              </div>

              {/* Row 1: MOX Sniff-oscope + GC-MS Chemical Neighborhood */}
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
                <div className="xl:col-span-7">
                  <MoxSniffoscope mox={selected.mox_4ch} ratios={selected.ratios} />
                </div>

                <div className="xl:col-span-5 rounded-xl bg-slate-900 border border-slate-800 p-4 flex flex-col justify-between space-y-4">
                  <div>
                    <h3 className="text-sm font-bold text-white">
                      Stage 1 GC-MS Chemical Space Match
                    </h3>
                    <p className="text-xs text-slate-400 mb-3">
                      Top-5 nearest foods in SmellNet's 48-d centered mass-spectrometry space
                    </p>
                    <div className="space-y-2">
                      {selected.gcms_top5_neighbors.map((nb, i) => (
                        <div key={i} className="space-y-0.5">
                          <div className="flex justify-between text-xs">
                            <span className="font-medium text-slate-200 capitalize">
                              {i + 1}. {nb.food}{' '}
                              <span className="text-[10px] text-slate-500">({nb.category})</span>
                            </span>
                            <span className="font-mono text-emerald-400">{nb.cosine.toFixed(3)}</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                            <div
                              className="h-full rounded-full bg-emerald-400"
                              style={{ width: `${Math.max(4, Math.min(100, Math.max(0, nb.cosine) * 100))}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Zero-Shot 5-Way Category Distribution */}
                  <div className="pt-3 border-t border-slate-800">
                    <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold mb-2">
                      Zero-Shot 5-Way Category (Frozen LFM3)
                    </div>
                    <div className="grid grid-cols-5 gap-1.5">
                      {Object.entries(selected.category_probs).map(([cat, prob]) => (
                        <div key={cat} className="rounded-lg bg-slate-950 border border-slate-800 p-1.5 text-center">
                          <div className="text-[10px] capitalize text-slate-400">{cat}</div>
                          <div className="text-xs font-mono font-bold text-white mt-0.5">
                            {(prob * 100).toFixed(0)}%
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              {/* Row 2: Primary ScentLM 2.0 Raw Output + Entity-First JSON Side-by-Side Above the Fold */}
              <div className="space-y-3">
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
                  <div className="xl:col-span-7 rounded-xl bg-slate-900 border-2 border-emerald-500/50 p-4 space-y-2 shadow-lg shadow-emerald-500/5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-extrabold text-emerald-400 uppercase tracking-wider">
                        1. ScentLM 2.0 ({activeLayerKey}) — Raw Output
                      </span>
                      <span className="text-[10px] font-mono text-emerald-300/80 bg-emerald-950/60 border border-emerald-500/30 rounded-full px-2 py-0.5">
                        Zero Food Text · Layer {String(activeLayerNum).padStart(2, '0')}
                      </span>
                    </div>
                    <pre className="whitespace-pre-wrap break-words font-mono text-[12.5px] leading-relaxed text-slate-100 bg-slate-950 rounded-lg p-3 border border-slate-800 min-h-[104px]">
                      {selected.raw_outputs.scentlm}
                    </pre>
                  </div>

                  <div className="xl:col-span-5 rounded-xl bg-slate-900 border border-amber-500/40 p-4 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <div className="flex items-center gap-1.5">
                        <Terminal className="w-3.5 h-3.5 text-amber-400" />
                        <span className="text-xs font-extrabold uppercase tracking-wider text-amber-300">
                          Entity-First Tool JSON
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 text-[10px] font-mono">
                        {selected.raw_outputs.edge_tool_nut_detected === selected.is_nut_allergen ? (
                          <span className="flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-bold">
                            <CheckCircle2 className="w-3 h-3" /> Allergen Match
                          </span>
                        ) : (
                          <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">
                            Pred={String(selected.raw_outputs.edge_tool_nut_detected)} (GT={String(selected.is_nut_allergen)})
                          </span>
                        )}
                      </div>
                    </div>
                    <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-amber-200 bg-slate-950 rounded-lg p-3 border border-slate-800 min-h-[104px]">
                      {selected.raw_outputs.edge_tool_json}
                    </pre>
                  </div>
                </div>

                <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
                  <div className="rounded-xl bg-slate-900 border border-sky-500/35 p-4 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-sky-400 uppercase tracking-wider">
                        2. Stage 1 Cls → Text → LFM3
                      </span>
                      <span className="text-[10px] font-mono text-slate-400">Text-Bridge Baseline</span>
                    </div>
                    <div className="text-[11px] font-mono text-sky-300/80 bg-sky-950/30 rounded px-2 py-1 border border-sky-500/20">
                      Passed in: {selected.stage1_prediction.text_label}
                    </div>
                    <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-slate-200 bg-slate-950 rounded-lg p-3 border border-slate-800">
                      {selected.raw_outputs.classifier_to_text}
                    </pre>
                  </div>

                  <div className="rounded-xl bg-slate-900 border border-rose-500/35 p-4 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-rose-400 uppercase tracking-wider shrink-0">
                        3. Shuffled Control
                      </span>
                      <span className="text-[10px] font-mono text-rose-300 truncate">
                        Injected: {selected.raw_outputs.shuffled_source_food}
                      </span>
                    </div>
                    <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-rose-100/90 bg-slate-950 rounded-lg p-3 border border-slate-800">
                      {selected.raw_outputs.shuffled_control}
                    </pre>
                  </div>
                </div>
              </div>
            </section>
          </div>
        )}

        {tab === 'proofs' && bundle.proof_suite && (
          <ProofLab proof={bundle.proof_suite} />
        )}

        {tab === 'benchmarks' && (
          <ShowdownBenchmarks bundle={bundle} activeLayerKey={activeLayerKey} />
        )}

        {tab === 'brain' && (
          <SmellNetBrainLens
            layerTypes={bundle.meta.layer_types}
            injectionLayer={activeLayerNum}
            samples={samples}
          />
        )}

        {tab === 'latent' && (
          <SmellNetLatentMap
            samples={samples}
            selectedId={selected.id}
            onSelect={(id) => {
              setSelectedId(id)
              setTab('lab')
            }}
          />
        )}
      </main>
    </div>
  )
}
