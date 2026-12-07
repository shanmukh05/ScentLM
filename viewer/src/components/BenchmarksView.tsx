import React from 'react'
import { BarChart3, Sparkles } from 'lucide-react'
import { DemoBundle } from '../types'

interface Props {
  bundle: DemoBundle
}

const ATTR_LABEL: Record<string, string> = {
  indoor: 'Indoor vs. Outdoor',
  material_state: 'Biotic vs. Abiotic',
  material_composition: 'Material Composition',
  material_form: 'Material Physical Form',
}

export const BenchmarksView: React.FC<Props> = ({ bundle }) => {
  const objB = bundle.benchmarks.split_objectlevel || {}
  const fe = bundle.benchmarks.full_eval || {}
  const bestL = bundle.meta.best_layer
  const l0 = bundle.layer_sweep.find((x) => x.layer === 0)

  const rows: { name: string; tag: string; scene: number; mat: number; obj: number; highlight?: boolean }[] = [
    { name: 'Chance (Official)', tag: 'Ref', scene: 12.5, mat: 2.0, obj: 2.0 },
    { name: 'COIP Smellprint (Paper)', tag: 'Paper', scene: 32.7, mat: 5.0, obj: 4.8 },
    { name: 'COIP CNN Raw (Paper)', tag: 'Paper', scene: 93.2, mat: 10.1, obj: 18.4 },
    { name: 'COIP Transformer Raw (Paper)', tag: 'Paper', scene: 87.4, mat: 14.5, obj: 16.1 },
  ]
  if (objB.smellprint_mlp) {
    rows.push({
      name: 'Smellprint MLP (Ours)',
      tag: 'Baseline',
      scene: objB.smellprint_mlp.scene.top1,
      mat: objB.smellprint_mlp.material.bal_acc,
      obj: objB.smellprint_mlp.object.bal_acc,
    })
  }
  if (objB.env_only_mlp) {
    rows.push({
      name: 'Env-Only MLP (Confounder)',
      tag: 'Control',
      scene: objB.env_only_mlp.scene.top1,
      mat: objB.env_only_mlp.material.bal_acc,
      obj: objB.env_only_mlp.object.bal_acc,
    })
  }
  if (objB.raw_cnn) {
    rows.push({
      name: 'Raw 1D-CNN (Ours)',
      tag: 'Baseline',
      scene: objB.raw_cnn.scene.top1,
      mat: objB.raw_cnn.material.bal_acc,
      obj: objB.raw_cnn.object.bal_acc,
    })
  }
  if (objB.raw_transformer) {
    rows.push({
      name: 'Raw Transformer (Ours)',
      tag: 'Baseline',
      scene: objB.raw_transformer.scene.top1,
      mat: objB.raw_transformer.material.bal_acc,
      obj: objB.raw_transformer.object.bal_acc,
    })
  }
  if (fe.lfm3_text_only) {
    rows.push({
      name: 'Frozen LFM3 Text-Only',
      tag: 'Control',
      scene: fe.lfm3_text_only.scene.top1,
      mat: fe.lfm3_text_only.material.bal_acc,
      obj: fe.lfm3_text_only.object.bal_acc,
    })
  }
  if (fe.scentlm_shuffled) {
    rows.push({
      name: 'ScentLM Shuffled-Smell',
      tag: 'Control',
      scene: fe.scentlm_shuffled.scene.top1,
      mat: fe.scentlm_shuffled.material.bal_acc,
      obj: fe.scentlm_shuffled.object.bal_acc,
    })
  }
  if (fe.lfm3_serialized_stats) {
    rows.push({
      name: 'LFM3 Serialized-Stats Text',
      tag: 'Control',
      scene: fe.lfm3_serialized_stats.scene.top1,
      mat: fe.lfm3_serialized_stats.material.bal_acc,
      obj: fe.lfm3_serialized_stats.object.bal_acc,
    })
  }
  if (l0) {
    rows.push({
      name: 'ScentLM L0 (Soft-Prompt)',
      tag: 'Ours',
      scene: l0.scene_top1,
      mat: l0.material_bal,
      obj: l0.object_bal,
    })
  }
  if (fe.scentlm_real) {
    rows.push({
      name: `ScentLM L${bestL} (Frozen LFM3-1.7B)`,
      tag: 'Ours',
      scene: fe.scentlm_real.scene.top1,
      mat: fe.scentlm_real.material.bal_acc,
      obj: fe.scentlm_real.object.bal_acc,
      highlight: true,
    })
  }

  return (
    <div className="space-y-4">
      {/* Quantitative Zero-Shot Semantic Transfer Cards */}
      <div className="rounded-2xl border border-emerald-500/30 bg-slate-900/70 p-5 backdrop-blur">
        <div className="mb-4 flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-emerald-400" />
          <div>
            <h2 className="text-sm font-bold text-slate-100">
              Quantitative Zero-Shot Semantic Transfer (Strictly Held-Out Attributes)
            </h2>
            <p className="text-xs text-slate-400">
              Attributes never shown in Stage 1 or Stage 2 training — proves chemical vectors enter LFM3&apos;s semantic space
            </p>
          </div>
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
          {Object.entries(bundle.zero_shot_transfer).map(([attr, data]) => {
            const real = data.modes.real?.bal_acc ?? 0
            const shuf = data.modes.shuffled?.bal_acc ?? 0
            const txt = data.modes.text_only?.bal_acc ?? 0
            const gain = real - shuf
            return (
              <div key={attr} className="rounded-xl border border-slate-800 bg-slate-950/85 p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-200">{ATTR_LABEL[attr] || attr}</span>
                  <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
                    +{gain.toFixed(1)} pp
                  </span>
                </div>
                <div className="mt-1 font-mono text-[10px] text-slate-500">
                  {data.classes.length} classes · Chance {data.chance_bal_acc}%
                </div>
                <div className="mt-3 space-y-2">
                  {[
                    { label: `ScentLM L${bestL}`, val: real, color: 'bg-emerald-400' },
                    { label: 'Shuffled', val: shuf, color: 'bg-red-400' },
                    { label: 'Text-Only', val: txt, color: 'bg-slate-500' },
                  ].map((b) => (
                    <div key={b.label}>
                      <div className="flex justify-between font-mono text-[10px]">
                        <span className="text-slate-400">{b.label}</span>
                        <span className="text-slate-200">{b.val.toFixed(1)}%</span>
                      </div>
                      <div className="mt-0.5 h-1.5 overflow-hidden rounded-full bg-slate-800">
                        <div className={`h-full rounded-full ${b.color}`} style={{ width: `${Math.min(100, b.val)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Master Benchmark Table */}
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/65 p-5 backdrop-blur">
        <div className="mb-3 flex items-center gap-2">
          <BarChart3 className="h-4 w-4 text-sky-400" />
          <h2 className="text-sm font-bold text-slate-100">
            Official `cvlab/new-york-smells` Benchmarks (`split_objectlevel`)
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 font-mono text-[11px] uppercase text-slate-400">
              <tr>
                <th className="py-2.5 pr-4">Model</th>
                <th className="py-2.5 pr-4">Track</th>
                <th className="py-2.5 pr-4 text-right">Scene (8) Top-1</th>
                <th className="py-2.5 pr-4 text-right">Material (51) Bal.</th>
                <th className="py-2.5 pr-4 text-right">Object (49) Bal.</th>
                <th className="py-2.5 text-right">Composite</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {rows.map((r) => {
                const comp = (r.scene + r.mat + r.obj) / 3
                return (
                  <tr
                    key={r.name}
                    className={
                      r.highlight
                        ? 'bg-emerald-500/15 font-semibold text-emerald-100'
                        : 'text-slate-300 hover:bg-slate-800/40'
                    }
                  >
                    <td className="py-2.5 pr-4">{r.name}</td>
                    <td className="py-2.5 pr-4">
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                          r.tag === 'Ours'
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : r.tag === 'Control'
                              ? 'bg-red-500/20 text-red-300'
                              : r.tag === 'Paper'
                                ? 'bg-sky-500/20 text-sky-300'
                                : 'bg-slate-800 text-slate-400'
                        }`}
                      >
                        {r.tag}
                      </span>
                    </td>
                    <td className="py-2.5 pr-4 text-right font-mono">{r.scene.toFixed(1)}%</td>
                    <td className="py-2.5 pr-4 text-right font-mono">{r.mat.toFixed(1)}%</td>
                    <td className="py-2.5 pr-4 text-right font-mono">{r.obj.toFixed(1)}%</td>
                    <td className="py-2.5 text-right font-mono font-bold">{comp.toFixed(1)}%</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
