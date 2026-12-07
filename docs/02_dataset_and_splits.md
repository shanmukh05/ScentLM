# 02 · Dataset, Sensor Physics & Leak-Free Splits (`DeweiFeng/SmellNet`)

## Dataset Overview

**`DeweiFeng/SmellNet`** pairs real metal-oxide (MOX) electronic-nose recordings of food aromas with laboratory **Gas Chromatography–Mass Spectrometry (GC-MS)** chemical vectors:

- **Base Foods (`base_data/`):** 50 distinct foods across 5 balanced culinary categories (10 foods each):
  - **Nut (10):** `peanuts`, `cashew`, `chestnuts`, `pistachios`, `almond`, `hazelnut`, `walnuts`, `pecans`, `brazil_nut`, `pili_nut`
  - **Spice (10):** `cumin`, `star_anise`, `nutmeg`, `cloves`, `ginger`, `allspice`, `chervil`, `mustard`, `cinnamon`, `saffron`
  - **Herb (10):** `angelica`, `garlic`, `chives`, `turnip`, `dill`, `mugwort`, `chamomile`, `coriander`, `oregano`, `mint`
  - **Fruit (10):** `kiwi`, `pineapple`, `banana`, `lemon`, `mandarin_orange`, `strawberry`, `apple`, `mango`, `peach`, `pear`
  - **Vegetable (10):** `cauliflower`, `brussel_sprouts`, `broccoli`, `sweet_potato`, `asparagus`, `avocado`, `radish`, `tomato`, `potato`, `cabbage`
- **Mixtures (`mixture_data/`):** Multi-ingredient binary and ternary aroma mixtures over 12 odorants (`peach`, `apple`, `banana`, `orange`, `pear`, `strawberry`, `mango`, `almond`, `clove`, `coriander`, `cumin`, `garlic`) with ground-truth concentration ratios:
  - `training_seen` / `test_seen`: **53** mixture combinations
  - `test_unseen`: **30 brand-new mixture combinations** never seen during training (e.g., `almond20_coriander80`, `almond33_peach33_coriander33`, `almond20_garlic80`, `cumin80_almond20`)
- **GC-MS Chemical Vectors (`gcms_processed/gcms_food_vectors.csv`):** 50 foods × 460 chemical dimensions.

## Sensor Alignment & Domain-Shift Discovery

During EDA, we uncovered a critical real-world sensor physics property in SmellNet:

1. **Channel unification:** `base_data/` logs 6 MOX channels (`NO2, C2H5OH, VOC, CO, Alcohol, LPG`), whereas `mixture_data/` logs 4 channels (`NO2, C2H5CH, VOC, CO`, noting the dataset's `C2H5CH` column spelling). We unify both onto the **4 shared MOX channels** `[NO2, C2H5OH, VOC, CO]`.
2. **Baseline calibration shift between splits:**
   - `base_train` / `base_test` raw means: `[101, 141, 200, 795]`
   - `mix_train_seen` / `mix_test_seen` raw means: `[572, 778, 571, 529]`
   - `mix_test_unseen` raw means: `[718, 831, 731, 595]` (additional session drift!)
3. **Drift-robust 12-channel representation (`[64, 12]`):**
   - Channels `0..3`: Domain-standardized raw MOX (`base_train` stats applied to `base_*`; `mix_train_seen` stats applied to `mix_*` — strictly leak-free!).
   - Channels `4..7`: Per-timestep relative channel share $x_c / (\sum_k |x_k| + 1)$ — invariant to multiplicative sensor drift.
   - Channels `8..11`: Normalized local deviation + temporal first derivative $\Delta_t$.

## GC-MS Molecular Target Construction

Raw 460-d GC-MS rows have high baseline overlap (~0.99 cosine). We therefore:
1. Center and standardize across the 50 foods so cosine similarity reflects **discriminative volatile chemistry**.
2. Project via 48-d PCA and L2-normalize onto the unit hypersphere.
3. For any mixture with ground-truth odorant ratios $r \in \Delta^{11}$, compute its **ratio-weighted chemical target**:
   $$g_{\text{mix}} = \frac{\sum_{i=1}^{12} r_i g_i}{\|\sum_{i=1}^{12} r_i g_i\|_2}$$

## Subsampled Budgets & Strict Zero-Shot Holdouts

To keep training fast and budget-friendly (`~$0.50` on Modal NVIDIA L4) while preserving complete food and mixture diversity:

| Split | Windows (`[64, 12]`) | Role |
|---|---:|---|
| `base_train` | 2,250 (2,025 after holdout) | Stage 1 & Stage 2 training (45 seen foods) |
| `mix_train_seen` | 2,173 | Stage 1 & Stage 2 training (53 seen mixtures) |
| `base_test` (seen 45) | 450 | Blind single-food evaluation |
| **`base_test` (5 held-out foods)** | **50** | **Strictly unseen in BOTH Stage 1 & Stage 2:** `cashew`, `allspice`, `dill`, `lemon`, `broccoli` |
| `mix_test_seen` | 371 | Blind test recordings of seen mixtures |
| **`mix_test_unseen`** | **450** | **30 brand-new unseen mixture combinations** |

None of the 5 held-out foods appear in `MIXTURE_ODORANTS`, guaranteeing **zero leakage** across both single-food and mixture splits.
