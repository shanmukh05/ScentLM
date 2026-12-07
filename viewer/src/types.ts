export interface GcmsNeighbor {
  food: string
  category: string
  cosine: number
}

export interface Stage1Prediction {
  text_label: string
  top_base_food: string
  top_base_conf: number
  gcms_nn_food: string
  gcms_nn_sim: number
  mix_text: string
  top_mix_conf: number
  mix_probs: Record<string, number>
}

export interface LogitLensStep {
  layer: number
  layer_type: string
  top_tokens: { token: string; prob: number }[]
}

export interface SmellNetSample {
  id: string
  bucket: string
  source: string
  display_name: string
  composition_text: string
  category: string
  is_mixture: boolean
  is_held_out_food: boolean
  is_nut_allergen: boolean
  ratios: Record<string, number>
  gcms_cosine_to_gt: number
  gcms_top5_neighbors: GcmsNeighbor[]
  stage1_prediction: Stage1Prediction
  category_probs: Record<string, number>
  allergen_yes_prob: number
  raw_outputs: {
    scentlm: string
    classifier_to_text: string
    shuffled_control: string
    shuffled_source_food: string
    edge_tool_json: string
    edge_tool_valid: boolean
    edge_tool_nut_detected: boolean | null
  }
  mox_4ch: {
    NO2: number[]
    C2H5OH: number[]
    VOC: number[]
    CO: number[]
  }
  logit_lens: LogitLensStep[] | null
  latent_2d: [number, number]
}

export interface F1Stats {
  accuracy: number
  precision: number
  recall: number
  f1: number
  tp: number
  fp: number
  fn: number
  n: number
}

export interface LayerShowdown {
  injection_layer: number
  adapter_params: {
    encoder_params: number
    projector_params: number
    total_adapter_params: number
  }
  seen_base_45: {
    n: number
    scentlm_top1: number
    scentlm_top5: number
    classifier_to_text_top1: number
    serialized_mox_top1: number
    shuffled_top1: number
    text_only_top1: number
    scentlm_category_acc: number
    classifier_to_text_category_acc: number
    serialized_mox_category_acc: number
    shuffled_category_acc: number
    text_only_category_acc: number
  }
  held_out_5_unseen_foods: {
    foods: string[]
    n: number
    category_acc: Record<string, number>
    allergen_safety: Record<string, F1Stats>
    per_food: Record<
      string,
      {
        category: string
        scentlm_cat_acc: number
        classifier_to_text_cat_acc: number
        scentlm_allergen_acc: number
        classifier_to_text_allergen_acc: number
      }
    >
  }
  seen_mixtures: {
    n: number
    scentlm_dom_acc: number
    scentlm_ing_recall: number
    classifier_to_text_dom_acc: number
    classifier_to_text_ing_recall: number
  }
  unseen_mixtures: {
    n: number
    dom_acc: Record<string, number>
    ingredient_recall: Record<string, number>
    allergen_safety: Record<string, F1Stats>
  }
  edge_json_tool_calling: {
    n: number
    scentlm_valid_json_rate: number
    scentlm_exact_allergen_acc: number
    classifier_to_text_valid_json_rate: number
    classifier_to_text_exact_allergen_acc: number
    examples: {
      split: string
      composition: string
      gt_nut_allergen: boolean
      scentlm_raw_json: string
      scentlm_valid: boolean
      scentlm_correct: boolean
      classifier_to_text_raw_json: string
      classifier_to_text_correct: boolean
    }[]
  }
}

export interface ProofSuiteBundle {
  injection_layer: number
  adapter_params: {
    encoder_params: number
    projector_params: number
    total_adapter_params: number
  }
  proof_a_causal_steering: {
    label: string
    gt_composition: string
    gt_nut_allergen: boolean
    gt_taste: string
    raw_id: string
    raw_unseen_safety: string
    raw_unseen_culinary: string
    raw_entity_first_json: string
    json_valid: boolean
    json_nut_detected: boolean | null
    json_correct: boolean
  }[]
  proof_b_latent_arithmetic: {
    food_a: string
    food_b: string
    real_mix_name: string
    latent_cosine_midpoint_vs_real_50_50: number
    interpolation_steps: {
      alpha: number
      raw_generation: string
      raw_tool_json: string
    }[]
    real_physical_50_50: {
      raw_generation: string
      raw_tool_json: string
    }
  }[]
  proof_c_entity_first_and_safety: {
    n_total: number
    entity_first_json_scentlm: F1Stats & { valid_json_rate: number }
    entity_first_json_shuffled: F1Stats & { valid_json_rate: number }
    unseen_safety_prompt_scentlm: F1Stats
    by_split: Record<
      string,
      {
        entity_first_json_scentlm: F1Stats
        unseen_safety_prompt_scentlm: F1Stats
        entity_first_json_shuffled: F1Stats
      }
    >
  }
}

export interface SmellNetBundle {
  meta: {
    project: string
    dataset: string
    backbone: string
    adapter_params: {
      encoder_params: number
      projector_params: number
      total_adapter_params: number
    }
    best_layer_key: string
    best_layer: number
    held_out_foods: string[]
    layer_types: string[]
  }
  stage1: {
    encoder_params: number
    mlp_baseline_params: number
    train_windows: number
    held_out_foods: string[]
    gcms_encoder: Record<string, Record<string, number>>
    raw_mlp_baseline: Record<string, Record<string, number>>
    reference_paper_smellnet: Record<string, any>
    history: Record<string, number>[]
  }
  showdown_all_layers: Record<string, LayerShowdown>
  freeform_audit_by_layer?: Record<string, Record<string, any>>
  proof_suite?: ProofSuiteBundle | null
  train_histories: Record<string, { history: Record<string, number>[] }>
  gallery_by_layer: Record<string, { injection_layer: number; samples: SmellNetSample[] }>
}
