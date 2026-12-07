import React from 'react'
import { SmellNetBundle } from '../types'

interface Props {
  bundle: SmellNetBundle
  activeLayerKey: string
}

const pct = (v: number | undefined | null) =>
  v === undefined || v === null ? '—' : `${(v * 100).toFixed(1)}%`

const BarRow: React.FC<{ label: string; value: number; color: string; sub?: string }> = ({
  label,
  value,
  color,
  sub,
}) => (
  <div className="space-y-1">
    <div className="flex justify-between text-xs">
      <span className="font-medium text-slate-200">{label}</span>
      <span className="font-mono font-bold text-white">
        {(value * 100).toFixed(1)}%
        {sub ? <span className="text-slate-400 font-normal ml-1.5">{sub}</span> : null}
      </span>
    </div>
    <div className="h-2.5 w-full rounded-full bg-slate-800 overflow-hidden">
      <div
        className="h-full rounded-full transition-all duration-500"
        style={{ width: `${Math.max(2, Math.min(100, value * 100))}%`, backgroundColor: color }}
      />
    </div>
  </div>
)

export const ShowdownBenchmarks: React.FC<Props> = ({ bundle, activeLayerKey }) => {
  const show = bundle.showdown_all_layers[activeLayerKey]
  const s1 = bundle.stage1
  if (!show) return null

  const methods = [
    { key: 'scentlm', label: `ScentLM 2.0 (${activeLayerKey})`, color: '#10B981' },
    { key: 'classifier_to_text', label: 'Stage 1 Predictor → Text → LFM3', color: '#3B82F6' },
    { key: 'serialized_mox', label: 'Raw MOX Stats → Text → LFM3', color: '#64748B' },
    { key: 'shuffled', label: 'Shuffled-Smell Causal Control', color: '#EF4444' },
    { key: 'text_only', label: 'Text-Only Prior (No Sensor)', color: '#94A3B8' },
  ]

  const params = bundle.meta.adapter_params

  return (
    <div className="space-y-6">
      {/* Top KPI Row */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="rounded-xl bg-slate-900 border border-emerald-500/30 p-4">
          <div className="text-[11px] uppercase tracking-wider text-emerald-400 font-semibold">
            Trainable Adapter
          </div>
          <div className="text-2xl font-mono font-bold text-white mt-1">
            {(params.total_adapter_params / 1e6).toFixed(2)}M
          </div>
          <div className="text-xs text-slate-400 mt-0.5">
            0.11% of frozen LFM3-1.7B (~6.8× smaller than v1)
          </div>
        </div>
        <div className="rounded-xl bg-slate-900 border border-slate-800 p-4">
          <div className="text-[11px] uppercase tracking-wider text-sky-400 font-semibold">
            45-Food Base Top-1
          </div>
          <div className="text-2xl font-mono font-bold text-white mt-1">
            {pct(show.seen_base_45.scentlm_top1)}
          </div>
          <div className="text-xs text-slate-400 mt-0.5">
            Cls→Text: {pct(show.seen_base_45.classifier_to_text_top1)} · Shuffled: {pct(show.seen_base_45.shuffled_top1)}
          </div>
        </div>
        <div className="rounded-xl bg-slate-900 border border-slate-800 p-4">
          <div className="text-[11px] uppercase tracking-wider text-violet-400 font-semibold">
            5 Held-Out Foods Cat
          </div>
          <div className="text-2xl font-mono font-bold text-white mt-1">
            {pct(show.held_out_5_unseen_foods.category_acc.scentlm)}
          </div>
          <div className="text-xs text-slate-400 mt-0.5">
            Unseen in Stages 1 & 2 (Chance 20%)
          </div>
        </div>
        <div className="rounded-xl bg-slate-900 border border-slate-800 p-4">
          <div className="text-[11px] uppercase tracking-wider text-amber-400 font-semibold">
            Unseen Mix Allergen F1
          </div>
          <div className="text-2xl font-mono font-bold text-white mt-1">
            {pct(show.unseen_mixtures.allergen_safety.scentlm?.f1)}
          </div>
          <div className="text-xs text-slate-400 mt-0.5">
            Cls→Text: {pct(show.unseen_mixtures.allergen_safety.classifier_to_text?.f1)}
          </div>
        </div>
        <div className="rounded-xl bg-slate-900 border border-slate-800 p-4">
          <div className="text-[11px] uppercase tracking-wider text-rose-400 font-semibold">
            Zero-Shot Tool JSON Acc
          </div>
          <div className="text-2xl font-mono font-bold text-white mt-1">
            {pct(show.edge_json_tool_calling.scentlm_exact_allergen_acc)}
          </div>
          <div className="text-xs text-slate-400 mt-0.5">
            Valid JSON: {pct(show.edge_json_tool_calling.scentlm_valid_json_rate)}
          </div>
        </div>
      </div>

      {/* Free-Form Semantic Audit & Split-Brain Prior Trap Callout */}
      {bundle.freeform_audit_by_layer?.[activeLayerKey] ? (
        <div className="rounded-xl bg-gradient-to-br from-emerald-950/40 via-slate-900 to-slate-900 border border-emerald-500/35 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-emerald-300">
                Free-Form Semantic Audit vs. The "Split-Brain Prior Trap" ({activeLayerKey})
              </h3>
              <p className="text-xs text-slate-300 mt-0.5">
                On never-trained 1-token Yes/No prompts, frozen LFM3 defaults to its text prior (even emitting{' '}
                <code className="text-amber-300">"nut_detected": false, "suspected_source": "almond"</code>!). In
                free-form generation, ScentLM 2.0's continuous GC-MS injection shines — especially on held-out{' '}
                <strong className="text-white">cashew → walnut/nut</strong>:
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {[
              {
                title: 'Seen Mixtures (10 Blind)',
                metric: 'Exact Ingredient / Nut F1',
                sc: `${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_mixtures?.scentlm?.exact_ing_rate)} / ${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_mixtures?.scentlm?.nut_f1)}`,
                cls: `${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_mixtures?.classifier_to_text?.exact_ing_rate)} / ${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_mixtures?.classifier_to_text?.nut_f1)}`,
                sh: `${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_mixtures?.shuffled_control?.exact_ing_rate)} / ${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_mixtures?.shuffled_control?.nut_f1)}`,
              },
              {
                title: 'Held-Out 5 Unseen Foods (Cashew Nut F1)',
                metric: 'Zero-Shot Nut Allergen F1',
                sc: pct(bundle.freeform_audit_by_layer[activeLayerKey].held_out_5_foods?.scentlm?.nut_f1),
                cls: pct(bundle.freeform_audit_by_layer[activeLayerKey].held_out_5_foods?.classifier_to_text?.nut_f1),
                sh: pct(bundle.freeform_audit_by_layer[activeLayerKey].held_out_5_foods?.shuffled_control?.nut_f1),
              },
              {
                title: 'Seen Base Foods (20 Blind)',
                metric: 'Category / Nut F1',
                sc: `${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_base_foods?.scentlm?.category_rate)} / ${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_base_foods?.scentlm?.nut_f1)}`,
                cls: `${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_base_foods?.classifier_to_text?.category_rate)} / ${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_base_foods?.classifier_to_text?.nut_f1)}`,
                sh: `${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_base_foods?.shuffled_control?.category_rate)} / ${pct(bundle.freeform_audit_by_layer[activeLayerKey].seen_base_foods?.shuffled_control?.nut_f1)}`,
              },
            ].map((card) => (
              <div key={card.title} className="rounded-lg bg-slate-950/80 border border-slate-800 p-3.5 space-y-1.5">
                <div className="text-xs font-bold text-white">{card.title}</div>
                <div className="text-[11px] text-slate-400">{card.metric}</div>
                <div className="flex justify-between text-xs pt-1">
                  <span className="text-emerald-400 font-semibold">ScentLM 2.0</span>
                  <span className="font-mono font-bold text-emerald-300">{card.sc}</span>
                </div>
                <div className="flex justify-between text-xs">
                  <span className="text-sky-400">Cls → Text</span>
                  <span className="font-mono text-sky-300">{card.cls}</span>
                </div>
                <div className="flex justify-between text-xs">
                  <span className="text-rose-400">Shuffled</span>
                  <span className="font-mono text-rose-300">{card.sh}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {/* Head-to-Head Visual Bars */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-3.5">
          <div>
            <h3 className="text-sm font-bold text-white">
              30 Unseen Mixtures — Zero-Shot Tree-Nut Allergen F1
            </h3>
            <p className="text-xs text-slate-400">
              Never-trained combinations containing 20–33% almond (e.g. almond20_coriander80) vs non-nut mixtures
            </p>
          </div>
          {methods.map((m) => (
            <BarRow
              key={m.key}
              label={m.label}
              value={show.unseen_mixtures.allergen_safety[m.key]?.f1 ?? 0}
              color={m.color}
              sub={`(Acc ${pct(show.unseen_mixtures.allergen_safety[m.key]?.accuracy)})`}
            />
          ))}
        </div>

        <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-3.5">
          <div>
            <h3 className="text-sm font-bold text-white">
              5 Completely Held-Out Foods — Zero-Shot 5-Way Category Accuracy
            </h3>
            <p className="text-xs text-slate-400">
              cashew, allspice, dill, lemon, broccoli — excluded from BOTH Stage 1 & Stage 2!
            </p>
          </div>
          {methods.map((m) => (
            <BarRow
              key={m.key}
              label={m.label}
              value={show.held_out_5_unseen_foods.category_acc[m.key] ?? 0}
              color={m.color}
            />
          ))}
        </div>

        <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-3.5">
          <div>
            <h3 className="text-sm font-bold text-white">
              30 Unseen Mixtures — Active Ingredient Recall (Top-k)
            </h3>
            <p className="text-xs text-slate-400">
              Fraction of true ingredients (≥10% ratio) surfaced by frozen LFM3 candidate scoring
            </p>
          </div>
          {methods.map((m) => (
            <BarRow
              key={m.key}
              label={m.label}
              value={show.unseen_mixtures.ingredient_recall[m.key] ?? 0}
              color={m.color}
            />
          ))}
        </div>

        <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-3.5">
          <div>
            <h3 className="text-sm font-bold text-white">
              Per-Food Breakdown: 5 Held-Out Zero-Shot Foods
            </h3>
            <p className="text-xs text-slate-400">
              ScentLM 2.0 vs. Stage 1 Predictor → Text on never-before-seen foods
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2">Food</th>
                  <th className="py-2">True Cat</th>
                  <th className="py-2 text-right">ScentLM Cat</th>
                  <th className="py-2 text-right">Cls→Txt Cat</th>
                  <th className="py-2 text-right">ScentLM Allergen</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {Object.entries(show.held_out_5_unseen_foods.per_food).map(([food, d]) => (
                  <tr key={food}>
                    <td className="py-2 font-semibold text-white capitalize">{food}</td>
                    <td className="py-2 text-slate-300 capitalize">{d.category}</td>
                    <td className="py-2 text-right font-mono text-emerald-400 font-bold">
                      {pct(d.scentlm_cat_acc)}
                    </td>
                    <td className="py-2 text-right font-mono text-sky-400">
                      {pct(d.classifier_to_text_cat_acc)}
                    </td>
                    <td className="py-2 text-right font-mono text-amber-300 font-bold">
                      {pct(d.scentlm_allergen_acc)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Stage 1 + Layer Comparison Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl bg-slate-900 border border-slate-800 p-5">
          <h3 className="text-sm font-bold text-white mb-3">
            Stage 1 MOX → GC-MS Chemical Alignment vs. Baselines
          </h3>
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2">Encoder</th>
                <th className="py-2 text-right">Base45 Top-1</th>
                <th className="py-2 text-right">Seen Mix Rec</th>
                <th className="py-2 text-right">Unseen Mix Rec</th>
                <th className="py-2 text-right">GC-MS Cos</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              <tr>
                <td className="py-2 font-semibold text-emerald-400">SmellNet GC-MS (0.25M)</td>
                <td className="py-2 text-right font-mono text-white">
                  {pct(s1.gcms_encoder?.base_test_seen_45?.base_top1)}
                </td>
                <td className="py-2 text-right font-mono text-white">
                  {pct(s1.gcms_encoder?.mix_test_seen?.mix_ingredient_recall)}
                </td>
                <td className="py-2 text-right font-mono text-white">
                  {pct(s1.gcms_encoder?.mix_test_unseen?.mix_ingredient_recall)}
                </td>
                <td className="py-2 text-right font-mono text-amber-300">
                  {(s1.gcms_encoder?.mix_test_unseen?.gcms_cosine ?? 0).toFixed(3)}
                </td>
              </tr>
              <tr>
                <td className="py-2 text-slate-300">Raw MLP Baseline (0.05M)</td>
                <td className="py-2 text-right font-mono text-slate-300">
                  {pct(s1.raw_mlp_baseline?.base_test_seen_45?.base_top1)}
                </td>
                <td className="py-2 text-right font-mono text-slate-300">
                  {pct(s1.raw_mlp_baseline?.mix_test_seen?.mix_ingredient_recall)}
                </td>
                <td className="py-2 text-right font-mono text-slate-300">
                  {pct(s1.raw_mlp_baseline?.mix_test_unseen?.mix_ingredient_recall)}
                </td>
                <td className="py-2 text-right font-mono text-slate-500">—</td>
              </tr>
              <tr>
                <td className="py-2 text-slate-400">ScentFormer Paper Ref (50-cls)</td>
                <td className="py-2 text-right font-mono text-slate-400">63.3%</td>
                <td className="py-2 text-right font-mono text-slate-400">50.2% (@0.1)</td>
                <td className="py-2 text-right font-mono text-slate-500">—</td>
                <td className="py-2 text-right font-mono text-slate-500">—</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="rounded-xl bg-slate-900 border border-slate-800 p-5">
          <h3 className="text-sm font-bold text-white mb-3">
            Injection Depth Sweep: Early Full-Attn (L02) vs. Mid Sliding-Attn (L12)
          </h3>
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2">Layer</th>
                <th className="py-2 text-right">Base45</th>
                <th className="py-2 text-right">Held-5 Cat</th>
                <th className="py-2 text-right">Unseen Allergen F1</th>
                <th className="py-2 text-right">Tool JSON Acc</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {Object.entries(bundle.showdown_all_layers).map(([lk, m]) => (
                <tr key={lk} className={lk === activeLayerKey ? 'bg-emerald-500/10' : ''}>
                  <td className="py-2 font-mono font-bold text-white">
                    {lk} {lk === bundle.meta.best_layer_key ? '★' : ''}
                  </td>
                  <td className="py-2 text-right font-mono text-white">
                    {pct(m.seen_base_45.scentlm_top1)}
                  </td>
                  <td className="py-2 text-right font-mono text-white">
                    {pct(m.held_out_5_unseen_foods.category_acc.scentlm)}
                  </td>
                  <td className="py-2 text-right font-mono text-emerald-400 font-bold">
                    {pct(m.unseen_mixtures.allergen_safety.scentlm?.f1)}
                  </td>
                  <td className="py-2 text-right font-mono text-amber-300 font-bold">
                    {pct(m.edge_json_tool_calling.scentlm_exact_allergen_acc)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
