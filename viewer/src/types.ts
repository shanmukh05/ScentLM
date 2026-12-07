export interface ProbItem {
  label: string
  prob: number
}

export interface LayerPrediction {
  top5_materials: ProbItem[]
  top3_scenes: ProbItem[]
  joint_generation: string
}

export interface CuratedSample {
  test_idx: number
  global_id: string
  location: string
  session: string
  ground_truth: {
    scene: string
    material: string
    object: string
    object_label: string
    indoor: string
    material_state: string
    material_composition: string
    material_form: string
  }
  env: {
    temperature: number
    humidity: number
    pid: number
  }
  waveform: number[][] // [32, 32]
  by_layer: Record<string, LayerPrediction>
  shuffled: {
    top5_materials: ProbItem[]
    joint_generation: string
    open_description?: string
    indoor: string
    material_state: string
  }
  zero_shot_answers: {
    indoor: string
    material_state: string
    material_composition: string
    open_description: string
    rich_assistant_analysis?: string
  }
}

export interface LayerSweepEntry {
  layer: number
  layer_type: string
  best_val_loss: number
  scene_top1: number
  material_bal: number
  object_bal: number
  composite: number
  shuffled_composite: number
}

export interface LogitLensEntry {
  test_idx: number
  location: string
  scene: string
  material: string
  object: string
  real: { layer: number; layer_type: string; top_tokens: { token: string; prob: number }[] }[]
  shuffled: { layer: number; layer_type: string; top_tokens: { token: string; prob: number }[] }[]
}

export interface InterpolationPair {
  sample_a: { test_idx: number; location: string; scene: string; material: string; object: string }
  sample_b: { test_idx: number; location: string; scene: string; material: string; object: string }
  steps: {
    alpha: number
    top5_materials: ProbItem[]
    joint_generation: string
    open_description: string
  }[]
}

export interface UmapPoint {
  test_idx: number
  x: number
  y: number
  scene: string
  material: string
  object: string
  location: string
  indoor: string
  material_state: string
  is_curated: boolean
}

export interface ZeroShotAttr {
  num_samples: number
  classes: string[]
  chance_bal_acc: number
  modes: Record<string, { top1: number; bal_acc: number; macro_f1: number }>
}

export interface DemoBundle {
  meta: {
    model_id: string
    dataset_id: string
    best_layer: number
    viewer_layers: number[]
    layer_types: string[]
    num_test_samples: number
  }
  benchmarks: {
    official_paper_reference: { model: string; scene_top1: number; material_bal: number; object_bal: number }[]
    split_objectlevel: Record<string, any>
    split_session: Record<string, any>
    full_eval: Record<string, any>
  }
  layer_sweep: LayerSweepEntry[]
  zero_shot_transfer: Record<string, ZeroShotAttr>
  logit_lens: LogitLensEntry[]
  interpolations: InterpolationPair[]
  curated_samples: CuratedSample[]
  umap_points: UmapPoint[]
}
