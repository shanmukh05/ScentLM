# Raw Verbatim Model Inputs & Outputs (Frozen `LiquidAI/LFM3-1.7B`, Layer `L=12`)

Every string below is printed **byte-for-byte as decoded by `tokenizer.decode(gen[0, prompt_len:], skip_special_tokens=True)`** with zero reformatting, truncation, or paraphrasing.

> Note: `LiquidAI/LFM3-1.7B` uses a thinking-mode chat template, so when the model opens a thinking trace from the prompt, the decoded completion begins directly with its thought text followed by `</think>` and the final answer.

## Sample #1 — `test_idx=254` (`2025-04-28_16-31-35_35_17`)
- **Ground Truth (NOT shown to model):** object=`coffee or tea` (`tea`), material=`glass`, scene=`apartment`, location=`Apartment Setting 1: Kitchen`, indoor=`indoors`, state=`abiotic`, composition=`ceramic`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.06σ · top ch: S30(+0.39), S18(+0.35), S24(+0.36)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: apartment. Material: other food. Object: miscellaneous food.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: paper. Object: book.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
other food or drink
Location: kitchen or pantry</think>Earthy and slightly sour, with a fresh-cut herb aroma.
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `textile` | Shuffled: `textured paper`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `other food`

---

## Sample #2 — `test_idx=264` (`2025-05-15_15-05-00_166_83`)
- **Ground Truth (NOT shown to model):** object=`pizza` (`pizza`), material=`steel`, scene=`dining hall`, location=`Mudd Pizza Shop`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.09σ · top ch: S25(-0.75), S26(-0.69), S24(-0.68)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: dining hall. Material: thermoplastic. Object: packaging or container.
```
- **Raw Output (Shuffled Control):**
```text
Scene: dining hall. Material: thermoplastic. Object: packaging or container.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
dusty building
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `textured paper` | Shuffled: `textured or synthetic material`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal`

---

## Sample #3 — `test_idx=50` (`2025-05-12_19-09-50_121_60`)
- **Ground Truth (NOT shown to model):** object=`plant shrub` (`shrub/bush foliage`), material=`foliage`, scene=`campus outdoors`, location=`Avery Plaza`, indoor=`outdoors`, state=`biotic`, composition=`natural`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.03σ · top ch: S22(+0.68), S26(+0.66), S13(+0.63)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus outdoors. Material: foliage. Object: plant shrub.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: paper. Object: book.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
forest floor after rain</think>Sweet, decaying foliage scent.
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor?` | Shuffled: `outdoor vs indoor`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plant foliage` | Shuffled: `plastic material`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `plant native shrub`

---

## Sample #4 — `test_idx=142` (`2025-05-12_19-09-50_126_63`)
- **Ground Truth (NOT shown to model):** object=`ornamental flower` (`flower`), material=`foliage`, scene=`campus outdoors`, location=`Avery Plaza`, indoor=`outdoors`, state=`biotic`, composition=`natural`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.23σ · top ch: S30(+0.85), S24(+0.83), S10(+0.77)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus outdoors. Material: foliage. Object: plant shrub.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: elastomer. Object: bicycle or vehicle.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
forest floor after rain</think>Sweet, decaying foliage scent.
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `transient request for indoor/outdoor` | Shuffled: `outdoor or indoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plant foliage or shrub bark` | Shuffled: `plants`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `plant native shrub`

---

## Sample #5 — `test_idx=38` (`2025-04-23_09-11-59_151_75`)
- **Ground Truth (NOT shown to model):** object=`book` (`book`), material=`paper`, scene=`library`, location=`Avery Library 2`, indoor=`indoors`, state=`biotic`, composition=`derivative`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.12σ · top ch: S20(-0.94), S13(-0.83), S21(-0.74)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: library. Material: paper. Object: book.
```
- **Raw Output (Shuffled Control):**
```text
Scene: apartment. Material: steel. Object: metal or plastic item.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
library
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `thermoplastic plastic` | Shuffled: `textile or plastic`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal or plastic`

---

## Sample #6 — `test_idx=24` (`2025-04-21_13-31-43_232_116`)
- **Ground Truth (NOT shown to model):** object=`metal fixture` (`metal fixture`), material=`steel`, scene=`campus building`, location=`NWC Building 2`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=0.79σ · top ch: S13(+0.52), S14(+0.28), S21(+0.26)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus building. Material: thermoplastic. Object: plastic or metal fixture.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: steel. Object: outdoor street fixture.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
outdoor street
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor or indoor location?`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `thermoplastic plastic surface` | Shuffled: `brassie or plastic`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal or plastic`

---

## Sample #7 — `test_idx=134` (`2025-04-13_20-30-54_83_41`)
- **Ground Truth (NOT shown to model):** object=`wooden furniture` (`wooden furniture`), material=`steel`, scene=`campus building`, location=`Pupin 2, Mudd`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.45σ · top ch: S6(-1.31), S10(-1.19), S30(-1.14)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus building. Material: steel. Object: metal post or railing.
```
- **Raw Output (Shuffled Control):**
```text
Scene: street/park. Material: steel. Object: metal post or railing.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
forest green surface
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor source?` | Shuffled: `outdoor street/roadway`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `thermoplastic plastic surface` | Shuffled: `tree bark or metal`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal or plastic`

---

## Sample #8 — `test_idx=28` (`2025-05-10_09-22-06_25_12`)
- **Ground Truth (NOT shown to model):** object=`soil or rock` (`soil/earth/dirt`), material=`soil`, scene=`campus outdoors`, location=`Upper Campus West Lawns`, indoor=`outdoors`, state=`biotic`, composition=`natural`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=2.53σ · top ch: S8(+1.74), S26(+1.49), S25(+1.39)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus outdoors. Material: grass. Object: plant shrub.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: thermoplastic. Object: textile or fabric.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
campus outdoors "sweet" scent
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `transit or building` | Shuffled: `outdoor location</think>outdoors`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plant foliage or moss` | Shuffled: `textured paper`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `groundcover or moss`

---

## Sample #9 — `test_idx=18` (`2025-05-12_19-09-50_59_29`)
- **Ground Truth (NOT shown to model):** object=`tree bark or branch` (`tree foliage`), material=`foliage`, scene=`campus outdoors`, location=`Avery Plaza`, indoor=`outdoors`, state=`biotic`, composition=`natural`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=0.82σ · top ch: S17(+0.57), S21(+0.43), S16(+0.41)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus outdoors. Material: foliage. Object: plant shrub.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: thermoplastic. Object: electronic components.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
forest floor after rain</think>woodsy scent of moss and decaying vegetation
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor` | Shuffled: `outdoor or indoor source?`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plant foliage or flower` | Shuffled: `thermoplastic`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `plant native shrub`

---

## Sample #10 — `test_idx=212` (`2025-05-02_10-56-15_25_12`)
- **Ground Truth (NOT shown to model):** object=`fresh produce or bread` (`bread`), material=`bread`, scene=`dining hall`, location=`John Jay Dining Hall (Facility) 2`, indoor=`indoors`, state=`biotic`, composition=`derivative`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=3.05σ · top ch: S8(-2.52), S4(-2.42), S1(-1.86)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: dining hall. Material: thermoplastic. Object: packaged food.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: paper. Object: book.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
dry waste or kitchen odor
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor vs indoor`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `textured paper` | Shuffled: `plastic bottle`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `paper`

---

## Sample #11 — `test_idx=337` (`2025-04-19_14-41-38_52_26`)
- **Ground Truth (NOT shown to model):** object=`cleaning or hygiene product` (`cleaning broom/mop/tool`), material=`thermoplastic`, scene=`campus building`, location=`Mudd Building`, indoor=`indoors`, state=`abiotic`, composition=`polymer`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=0.86σ · top ch: S2(+0.39), S25(-0.36), S21(-0.16)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus building. Material: thermoplastic. Object: plastic or metal fixture.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: steel. Object: metal fixture.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
outdoor area
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor or indoor source`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `textile or plastic surface` | Shuffled: `brassique or plastic surface`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal or plastic`

---

## Sample #12 — `test_idx=296` (`2025-04-12_18-23-49_160_80`)
- **Ground Truth (NOT shown to model):** object=`drinkware or tableware` (`water bottle`), material=`thermoplastic`, scene=`office`, location=`CV Lab Office`, indoor=`indoors`, state=`abiotic`, composition=`polymer`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=0.79σ · top ch: S9(+0.49), S18(+0.26), S14(+0.25)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: office. Material: thermoplastic. Object: packaging or container.
```
- **Raw Output (Shuffled Control):**
```text
Scene: dining hall. Material: glass. Object: packaged pantry food.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
otherwise clean surfaces
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `office` | Shuffled: `outdoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `textile or plastic` | Shuffled: `textured paper`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `paper`

---

## Sample #13 — `test_idx=12` (`2025-04-28_20-01-47_7_3`)
- **Ground Truth (NOT shown to model):** object=`soft upholstered furniture` (`fabric furniture`), material=`cotton`, scene=`apartment`, location=`Apartment Setting 1: Kitchen`, indoor=`indoors`, state=`abiotic`, composition=`polymer`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.12σ · top ch: S9(-0.88), S8(-0.81), S13(-0.77)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: apartment. Material: other food. Object: miscellaneous food.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: other food. Object: fresh fruit or bread.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
Other food or drink
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor location?` | Shuffled: `outdoor or indoor location?`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `apricot fruit or fresh produce` | Shuffled: `textured or fresh produce`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `other food`

---

## Sample #14 — `test_idx=230` (`2025-05-03_11-03-04_77_38`)
- **Ground Truth (NOT shown to model):** object=`glass` (`glass object`), material=`brass`, scene=`campus building`, location=`y`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.10σ · top ch: S25(+0.53), S10(+0.33), S14(+0.25)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus building. Material: steel. Object: electronic components.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: steel. Object: electrical fixture.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
geometric shape
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor source` | Shuffled: `outdoor or indoor location?`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `thermoplastic glass` | Shuffled: `plastic material`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal`

---

## Sample #15 — `test_idx=20` (`2025-04-28_11-05-30_198_99`)
- **Ground Truth (NOT shown to model):** object=`masonry surface` (`surface-stone`), material=`marble`, scene=`apartment`, location=`Apartment Setting 1: Living Room`, indoor=`indoors`, state=`abiotic`, composition=`rock`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.00σ · top ch: S14(-0.37), S1(-0.41), S25(-0.34)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: apartment. Material: plaster. Object: ceramic or stone surface.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: thermoplastic. Object: plastic or metal fixture.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
furniture
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `abiotic` | Shuffled: `textile or plastic surface`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `ceramic`

---

## Sample #16 — `test_idx=300` (`2025-05-13_19-03-19_71_35`)
- **Ground Truth (NOT shown to model):** object=`cardboard box` (`cardboard/paper box`), material=`cardboard`, scene=`office`, location=`Graphics Office`, indoor=`indoors`, state=`biotic`, composition=`derivative`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.67σ · top ch: S8(-1.45), S2(-1.37), S24(-1.34)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: office. Material: paper. Object: loose paper.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: thermoplastic. Object: plastic or metal fixture.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
builds a campus environment  
vibrant, active spaces
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `office` | Shuffled: `outdoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `text file` | Shuffled: `plastic material`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `paper`

---

## Sample #17 — `test_idx=8` (`2025-04-23_09-11-59_38_19`)
- **Ground Truth (NOT shown to model):** object=`printed paper media` (`magazine`), material=`paper`, scene=`library`, location=`Avery Library 2`, indoor=`indoors`, state=`biotic`, composition=`derivative`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=0.64σ · top ch: S30(+0.40), S26(+0.25), S28(+0.24)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: library. Material: paper. Object: book.
```
- **Raw Output (Shuffled Control):**
```text
Scene: street/park. Material: steel. Object: bicycle or vehicle.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
lighting effect
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor venue?` | Shuffled: `outdoor street/roadway`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `thermoplastic plastic` | Shuffled: `biosignature vs abiotic.`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `paper`

---

## Sample #18 — `test_idx=200` (`2025-04-14_18-01-40_27_13`)
- **Ground Truth (NOT shown to model):** object=`bicycle or vehicle` (`bike part (other)`), material=`aluminum`, scene=`campus building`, location=`NWC Building`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.16σ · top ch: S4(+0.95), S1(+0.92), S14(+0.90)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus building. Material: elastomer. Object: bicycle or vehicle.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus outdoors. Material: flower. Object: ornamental flower.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
earth or metal surface after rain
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor surface` | Shuffled: `outdoor or indoor source?`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plants` | Shuffled: `plants`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `ceramic or mineral`

---

## Sample #19 — `test_idx=0` (`2025-05-15_15-05-00_41_20`)
- **Ground Truth (NOT shown to model):** object=`electrical fixture` (`wall switch/panel/plug`), material=`steel`, scene=`dining hall`, location=`Mudd Pizza Shop`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.09σ · top ch: S3(+0.83), S8(+0.81), S10(+0.68)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: dining hall. Material: thermoplastic. Object: food or drink.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus outdoors. Material: foliage. Object: plant shrub.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
truck or building
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor or indoor`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `textured paper` | Shuffled: `plant foliage or shrub bark`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `polymer`

---

## Sample #20 — `test_idx=1` (`2025-05-15_15-05-00_40_20`)
- **Ground Truth (NOT shown to model):** object=`electrical fixture` (`wall switch/panel/plug`), material=`steel`, scene=`dining hall`, location=`Mudd Pizza Shop`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.04σ · top ch: S3(+0.83), S25(+0.66), S10(+0.54)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: dining hall. Material: thermos bottle. Object: food or drink.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus outdoors. Material: foliage. Object: plant shrub.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
Other food
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `transmitted an odor symbol; need to`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `pets or food` | Shuffled: `plant foliage`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal`

---

## Sample #21 — `test_idx=2` (`2025-05-08_19-22-22_49_24`)
- **Ground Truth (NOT shown to model):** object=`appliances` (`kitchen appliance`), material=`steel`, scene=`campus building`, location=`CEPSR`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=2.99σ · top ch: S6(-2.65), S8(-2.34), S9(-2.20)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus building. Material: thermoplastic. Object: appliance or device.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus outdoors. Material: foliage. Object: plant shrub.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
Other food or context?</think>Citrus fruit. Sweet, bright aroma reminiscent of freshly cut lemons.
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `transmitted an odor symbol indicating a plant`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plastic wine` | Shuffled: `plant foliage or flower`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal`

---

## Sample #22 — `test_idx=3` (`2025-05-08_19-22-22_48_24`)
- **Ground Truth (NOT shown to model):** object=`appliances` (`kitchen appliance`), material=`steel`, scene=`campus building`, location=`CEPSR`, indoor=`indoors`, state=`abiotic`, composition=`metal`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=2.42σ · top ch: S8(-1.97), S32(-1.85), S25(-1.83)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus building. Material: thermoplastic. Object: appliance or equipment.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: thermoplastic. Object: food or drink.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
Other food or drink context
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor location` | Shuffled: `outdoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plastic wine` | Shuffled: `plastic material`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `metal`

---

## Sample #23 — `test_idx=4` (`2025-05-10_11-00-52_1_0`)
- **Ground Truth (NOT shown to model):** object=`plant shrub` (`shrub/bush foliage`), material=`tree bark`, scene=`campus outdoors`, location=`Upper Campus West Lawns`, indoor=`outdoors`, state=`biotic`, composition=`derivative`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.78σ · top ch: S6(-1.56), S14(-1.20), S21(-1.15)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus outdoors. Material: grass. Object: soil or rock.
```
- **Raw Output (Shuffled Control):**
```text
Scene: campus building. Material: thermoplastic. Object: food or drink.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
outdoor
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor` | Shuffled: `outdoor location`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plastic surface or concrete` | Shuffled: `plastic material`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `cement`

---

## Sample #24 — `test_idx=5` (`2025-05-10_11-00-52_0_0`)
- **Ground Truth (NOT shown to model):** object=`plant shrub` (`shrub/bush foliage`), material=`tree bark`, scene=`campus outdoors`, location=`Upper Campus West Lawns`, indoor=`outdoors`, state=`biotic`, composition=`derivative`
- **Raw E-Nose Tensor Input:** `[1, 32, 96]` (32×96 raw trace · peak=1.60σ · top ch: S8(-0.89), S6(-0.89), S14(-0.74)) -> 16×2048 vectors injected at `model.model.layers[12]`

### 1. Joint Identification (Trained Prompt)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nSummarize the scene, material, and object category of this odor sample.`
- **Raw Output (Real Smell):**
```text
Scene: campus outdoors. Material: grass. Object: soil or rock.
```
- **Raw Output (Shuffled Control):**
```text
Scene: gym. Material: plastic. Object: shoes or footwear.
```

### 2. Zero-Shot Open Description (Never Trained On)
- **Prompt:** `<odor>[16 injected L=12 vectors]</odor>\nDescribe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`
- **Raw Output (As-Is):**
```text
campus outdoors
```

### 3. Zero-Shot Attribute Probes (Never Trained On)
- **`indoor` prompt:** `Based on this olfactory trace, was the sample collected indoors or outdoors? Answer with one word: indoors or outdoors.`
  - Real: `outdoor or indoor` | Shuffled: `outdoor`
- **`material_state` prompt:** `Based on this olfactory trace, is the source material biotic (living/organic origin) or abiotic (non-living)? Answer with one word: biotic or abiotic.`
  - Real: `plant` | Shuffled: `non-living source material`
- **`material_composition` prompt:** `Based on this olfactory trace, what is the broad material composition (for example: metal, organic, mineral, polymer, ceramic, or composite)? Answer briefly with the composition category.`
  - Real: `granite or rock`

---

