# V2 Raw Verbatim Model Inputs & Outputs (Frozen `LiquidAI/LFM3-1.7B`, Layer `L=2`, `enable_thinking=False`)

All outputs printed **verbatim as decoded** (`do_sample=False`, `use_cache=False`, `repetition_penalty=1.06`, `max_new_tokens=140–160`).

## V1 vs. V2 Headline Metrics (`split_objectlevel`, N=1,036)

| Metric | V1 (Terse Labels) | **V2 (Instruction-Diverse)** | V2 Shuffled Control |
| :--- | :---: | :---: | :---: |
| Scene (8) Top-1 | 93.4% | **94.3%** | 20.8% |
| Material (51) Top-1 / Bal. | 24.8% / 7.0% | **22.2% / 6.2%** | 9.4% / 2.1% |
| Object (49) Top-1 / Bal. | 18.5% / 12.8% | **15.5% / 7.3%** | 3.2% / 3.6% |
| Zero-Shot `indoor` Bal. Acc | 50.4% | **50.0%** | 50.0% |
| Zero-Shot `material_state` Bal. Acc | 57.9% | **64.0%** | 50.9% |
| Zero-Shot `material_composition` Bal. Acc | 18.7% | **17.6%** | 17.5% |
| Zero-Shot `material_form` Bal. Acc | 9.8% | **9.7%** | 8.1% |

---

## Sample #1 — `test_idx=0` (`electrical fixture` / `steel` / `dining hall` @ Mudd Pizza Shop)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: dining hall. Material: thermoplastic. Object: packaging.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm, and faintly metallic with a subtle woody edge is the dominant note. In this odor trace, I detect the rich, warm, and lightly scented air of a dining hall setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are warm cafeteria air layered with lingering savory food and kitchen aromas. There's no specific source nearby, just the general hallway atmosphere of a dining hall setting. I detect only dry, lightly scented air with a faint, neutral, slightly dusty paper note, pointing toward a shared-eating environment.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory note.
```
**V1 Open Description (Before Fix, for comparison):**
```text
truck or building
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `polymer` (truth: `metal`)

---

## Sample #2 — `test_idx=4` (`plant shrub` / `tree bark` / `campus outdoors` @ Upper Campus West Lawns)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: plant-based bark. Object: tree branch (plant).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. Up close, the chemical signature suggests plant (foliage) with an earthy, metallic, sweet, woody and savory note.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, light, slightly dusty stone surface with a faint mineral and earthy mineral scent. In this trace, the surrounding atmosphere feels open and breezy, dominated by flowing campus air and gentle ambient city notes. Step into the role of an olfactory AI that reads electronic nose chemical traces: I sense cool, dry, powdery stone-like aroma, suggesting a garden path or outdoor courtyard in a campus setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped by ambient air with subtle background building notes, indicating a metal fixture made of steel in a campus building setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text
outdoor
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `biotic`) | `comp` → `Organic, stone-like, woody.` (truth: `derivative`)

---

## Sample #3 — `test_idx=6` (`wooden object` / `timber` / `campus building` @ Pupin 1)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: wood. Object: wooden furniture or similar fixture.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, ventilated hallway air with subtle background building notes. Up close, the chemical signature suggests metal with a warm, slightly metallic, smooth, woody and faintly sweet undertone.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are cool, breezy hallway air with subtle background building notes from a campus building setting. Layered over that is a light, smooth, slightly warm plastic packaging scent, which strongly suggests a packaged item like a phone or toy. In this scenario, I detect fresh air moving through an active campus environment.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
The dominant cues here reflect cool, ventilated hallway air with subtle background building notes from a campus building setting. Underlying chemical signatures point toward a material-laden, dry, faintly metallic, slightly dusty note, consistent with packaged goods (packaging).
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `metal` (truth: `derivative`)

---

## Sample #4 — `test_idx=8` (`printed paper media` / `paper` / `library` @ Avery Library 2)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: library. Material: paper. Object: book.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
The dominant cues here reflect quiet, dry, slightly dusty air rich with aged paper and shelving undertones. Layered over that ambience is a faint metallic, crisp, dry, mineral scent, pointing toward a metal component with familiar library shelving undertones. This strongly matches a library setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are gentle, warm, dry, faintly metallic with a subtle warm undertone from a metal object made of similar material, placed in a library setting. There's no distinct scent beyond that clean, neutral metallic sheen that's typical of a computer on a shelf in a library.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile crafted from fresh open-air currents mixed with faint urban asphalt and greenery notes. In the air, there's a distinct crisp, clean, slightly metallic and dry ashtray-like edge to the surface, typical of a metal component with a hint of coolness.
```
**V1 Open Description (Before Fix, for comparison):**
```text
lighting effect
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `Organic, plastic, mineral.` (truth: `derivative`)

---

## Sample #5 — `test_idx=12` (`soft upholstered furniture` / `cotton` / `apartment` @ Apartment Setting 1: Kitchen)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: apartment. Material: food (canned). Object: canned food.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
This olfactory trace carries a light, clean, slightly sweet aroma with a faint metallic undertone, pointing toward fresh produce. In the air, I detect lived-in residential scents—typical of a apartment environment.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a light, warm, slightly sweet, fresh, and mildly fragrant note that carries a subtle fruity, clean, and faintly citrusy aroma. In the background, the air feels like a apartment setting, where lived-in domestic warmth and everyday household traces linger in the air. Nearby objects and conditions suggest casual living spaces where everyday life and shared environments are sensed around me.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped by outdoor air with subtle earthy, warm, slightly sweet, and faint woody notes. This trace is likely coming from a campus building environment, where cool, ventilated hallway air carries background building notes.
```
**V1 Open Description (Before Fix, for comparison):**
```text
Other food or drink
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `organic, plastic, glass` (truth: `polymer`)

---

## Sample #6 — `test_idx=34` (`sports gear or toy` / `thermoplastic` / `office` @ shree's lab)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: thermoplastic. Object: electronics.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, warm to the touch with a faint metallic undertone from paper. I detect normal office air with subtle stationery and electronics undertones, fitting for a office setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The odor profile suggests dry, warm, slightly dusty air with subtle stationery and electronics undertones from a office setting. There's no distinct scent source, but the chemical signature aligns most closely with a device or component made of metal. In this case, the environmental context points toward a office where climate-controlled workspace dominates the soundscape.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile familiar from a street/park environment, marked by fresh open-air currents mixed with faint urban asphalt and greenery notes. Up close, it carries a crisp, clean, slightly metallic and dry texture, like lightly textured metal or plastic.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `polymer`)

---

## Sample #7 — `test_idx=66` (`soil or rock` / `granite` / `street/park` @ Riverside)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=abiotic`, `composition=rock`

**Joint ID Output (`L=2`):**
```text
Scene: street/park. Material: wood (hardwood). Object: tree branch or shrub (bark).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile shaped by fresh open-air currents mixed with faint urban asphalt and greenery notes. In the air, that suggests a street/park environment dominated by open-air currents and light urban greenery.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, dry, faintly metallic and slightly dusty surface with a cool, neutral, barely perceptible texture. This scent profile is strongly associated with a street/park open-air environment, where the surrounding air carries light greasy asphalt and open-air currents.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a gym environment—primarily warm, dry, subtly oily, and faintly metallic with a soft plastic undertone. This trace is most likely collected in a gym setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `abiotic`) | `comp` → `metal` (truth: `rock`)

---

## Sample #8 — `test_idx=114` (`metal fixture` / `brass` / `gym` @ Dodge Gym)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: wood (timber). Object: furniture or decor.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a gym environment—cool, dry, faintly metallic with a soft, clean, slightly dusty note. This odor is most likely made in a gym setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, faintly woody, and subtly resinous, pointing toward a wooden furniture piece made of similar material. The surrounding air carries a cool, ventilated hallway vibe enriched by subtle background building notes, which strongly fits a campus building setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, ventilated hallway air with subtle background building notes. Up close, the chemical signature suggests metal with a warm, slightly metallic, smooth, woody and faintly sweet undertone.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic, polymer.` (truth: `metal`)

---

## Sample #9 — `test_idx=10` (`packaged pantry food` / `glass` / `dining hall` @ John Jay Dining Hall (Facility))
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=ceramic`

**Joint ID Output (`L=2`):**
```text
Scene: dining hall. Material: glass. Object: beverage or food (glass).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, smooth, and slightly warm metal. I detect a surface that carries a cool, dry, faintly oily texture, consistent with polished metal or metal-like material.</think>In a dining hall environment, the scent profile shows cool, dry, and lightly metallic notes, pointing toward polished metal or metal-like material. This trace is often associated with cafeteria settings where lingering savory food aromas linger in the air.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are warm cafeteria air layered with lingering savory food and kitchen aromas. There's no distinct material signature, just a faint, smooth, clean, slightly metallic scent overshadowed by ambient cafeteria ambience. This environment reads as a dining hall or cafeteria setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped by fresh open-air currents mixed with faint urban asphalt and greenery, pointing toward a street/park setting. The outer layer carries a light, dry, slightly metallic, textured, warm, like aged metal note, consistent with concrete or metal post.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `indoor` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `polymer` (truth: `ceramic`)

---

## Sample #10 — `test_idx=18` (`tree bark or branch` / `foliage` / `campus outdoors` @ Avery Plaza)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=biotic`, `composition=natural`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: plant. Object: tree branch.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory aroma.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, light, green, leafy and slightly sweet aroma, consistent with plant shrub or leaf. The chemical profile carries a crisp, fresh, and lightly aromatic note that points toward foliage under mild sunlight. Waking up near a campus outdoors environment gives me the strong cue of a botanical or ornamental shrub planted in a campus outdoors setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Likely that material has a smooth, warm, slightly metallic, faintly sweet, and woody aroma, like a thermostat or metal strip. In the campus environment, you'd probably find it among equipment and wiring in a lab.
```
**V1 Open Description (Before Fix, for comparison):**
```text
forest floor after rain</think>woodsy scent of moss and decaying vegetation
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `biotic`) | `comp` → `organic, plant, stone` (truth: `natural`)

---

## Sample #11 — `test_idx=20` (`masonry surface` / `marble` / `apartment` @ Apartment Setting 1: Living Room)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=rock`

**Joint ID Output (`L=2`):**
```text
Scene: apartment. Material: wood (hardwood). Object: furniture/houseware.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
This olfactory trace carries a warm, lightly dusted woody scent with a faint metallic tang. In the air, I detect lived-in residential environments with mild domestic warmth and everyday household traces, which strongly suggests a apartment setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly dusty wood grain with a faint warm resinous scent, which points toward a lived-in residential building atmosphere. In the background, the air carries the gentle lived-in domestic warmth of a apartment setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, dry, subtly dusty air with faint woody notes. In the campus setting, surrounded by ventilation and ambient background notes, this trace reads like a metal object with a light, smooth, slightly warm, metallic tang.
```
**V1 Open Description (Before Fix, for comparison):**
```text
furniture
```
**V2 Zero-Shot Short Probes:** `indoor` → `indoor` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `organic, metal` (truth: `rock`)

---

## Sample #12 — `test_idx=56` (`drinkware or tableware` / `porcelain` / `office` @ CV Lab Office)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=ceramic`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: glass or ceramic. Object: electronics.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile shaped by dry climate-controlled workspace air with subtle stationery and electronics undertones, pointing toward a office setting. Up close, the chemical signature suggests a material that carries light, warm, slightly dusty, woody notes.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The trace shows a light, smooth, slightly warm, neutral-to-mildly scented packaging note that is easy to detect at a distance. In that context, the dominant aroma signals a office setting dominated by dry climate-controlled workspace air and everyday stationery notes. Nearby you probably feel surrounded by office electronics and general building ambience.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile familiar from a street/park environment: light, warm, faintly metallic with a subtle cool metal edge. In these open-air outdoor settings, the air carries faint fresh greasy asphalt and minor urban grease notes, so I associate it with a street or park area.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic, polymer` (truth: `ceramic`)

---

## Sample #13 — `test_idx=58` (`outdoor street fixture` / `aluminum` / `campus building` @ CEPSR)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: wood. Object: wooden furniture or similar fixture.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm metal with a faint rusty metallic undertone. I detect the cool, ventilated hallway air layered with background building notes, strongly suggesting a campus building setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are cool, ventilated hallway air with subtle background building notes from a campus building setting. Layered over that is a light, smooth, slightly warm plastic surface scent, pointing toward electronic device (plastic). What you’re smelling like suggests a phone or similar electronic accessory, and the environment feels like a campus hallway during summer evening.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, I’m most likely encountering it in a campus outdoors setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `metal`)

---

## Sample #14 — `test_idx=72` (`bicycle or vehicle` / `elastomer` / `campus building` @ NWC Building)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: glass. Object: decorative metal sign (steel).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, dry, subtly dusty notes that suggest smooth metal with a faint metallic tang. In campus settings, this trace is often associated with active ventilation and air-conditioned spaces.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, clean, slightly metallic scent dominated by tree bark and resin, with a faint dry earthy tang. These layers of outdoor greenery and stone suggest a campus building setting. In the cool, ventilated hallway air where ambient noise is minimal, this scent stands out sharply.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, dry, slightly warm, and faintly metallic with a subtle woody edge is the dominant note here. Trailing a smooth, cool, slightly oily texture that clings to surfaces, this scent profile suggests a metal fixture or appliance made of thermoplastic. You'd likely find it in a dining hall environment.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal
The signal shows a crisp, dry, slightly metallic scent with subtle texture notes, consistent` (truth: `polymer`)

---

## Sample #15 — `test_idx=118` (`ornamental flower` / `flower` / `campus outdoors` @ Upper Campus: Uris Lawn)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=biotic`, `composition=natural`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: plant. Object: flowering shrub or tree branch in a campus outdoors setting.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory aroma.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, green, lightly crushed leaf aroma, suggesting fresh foliage made from plant leaves. The chemical profile carries a delicate, bright leafy scent, similar to other plant-based green scents. In this location, the ambient air feels dominated by open breezy campus outdoors atmosphere, where wind-blown light breezes often bring surrounding botanical scents.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, dry, slightly warm metal with a faint rusty undertone. I detect a light metallic tang, consistent with engineered wood in a campus building setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `biotic`) | `comp` → `organic, plant, stone` (truth: `natural`)

---

## Sample #16 — `test_idx=158` (`metal post or railing` / `iron` / `campus outdoors` @ Upper Campus East)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: metal. Object: outdoor sign or gate.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. Up close, the chemical signature suggests plant (foliage) with a faint earthy, metallic, sweet, woody and savory note.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a crisp, clean, lightly metallic and faintly woody scent, reminiscent of metal signage. From the trace, the environment feels like a campus outdoors setting, open and breezy with light ambient city air and gentle botanical notes underlying it.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, metallic, and slightly sweet with a faint woody undertone. I detect the scent of tile and glass, suggesting a kitchen or bathroom made of tile and glass.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `abiotic`) | `comp` → `metal` (truth: `metal`)

---

## Sample #17 — `test_idx=212` (`fresh produce or bread` / `bread` / `dining hall` @ John Jay Dining Hall (Facility) 2)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: dining hall. Material: glass. Object: beverage or condiment (soda).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm, and faintly metallic with a soft, clean aroma. I detect the familiar cool, ventilated-dining-hall air seasonally noted food note scent.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, dry, and slightly woody, suggesting a packaged beverage or drink made of packaging. In the background, the air carries a muted warm cafeteria atmosphere, making this noise trace especially salient. You’re likely in a dining hall or cafeteria setting, where shared food and beverage environments dominate the scent profile.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, dry, slightly warm and woody with a faint sweet undertone. I detect the fresh airy, ventilated hallway atmosphere of a campus building.
```
**V1 Open Description (Before Fix, for comparison):**
```text
dry waste or kitchen odor
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `polymer` (truth: `derivative`)

---

## Sample #18 — `test_idx=252` (`fire safety equipment` / `concrete` / `campus building` @ CSB Lounge)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=ceramic`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: steel. Object: electrical device (steel).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, metallic, and slightly sweet with a faint woody edge. I detect the characteristic cool, ventilated hallway air with subtle background building notes.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are cool, breezy hallway air with subtle background building notes from a campus building setting. Layered over that is a light, smooth, slightly metallic scent overshadowed by ambient ventilation and airflow. I smell like metal with a faint brushed-steel edge under soft ambient notes. This smells like electronics in a campus hallway.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped mainly by dry, warm air with subtle background building notes, pointing toward a campus building environment. "Building" in the context suggests this trace is most likely found in a campus building setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `ceramic`)

---

## Sample #19 — `test_idx=258` (`groundcover or moss` / `grass` / `street/park` @ 120th St)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=biotic`, `composition=natural`

**Joint ID Output (`L=2`):**
```text
Scene: library. Material: metal. Object: phone case (metal).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
This olfactory trace carries a faint, clean, slightly metallic scent with a subtle woody undertone, pointing toward a metal object made of steel. In the background, the sensor picks up quiet, dry, slightly dusty air rich with aged paper and shelving undertones, which strongly fits a library setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are quiet, dry, lightly grainy air rich with aged paper and shelving undertones. There's no distinct scent beyond a faint, neutral, slightly dry, almost dry paper aroma, which points toward a book or notebook made of paper. In the open, climate-controlled library setting with little ambient activity, this feels like the library environment.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
This olfactory trace carries a faint earthy, metallic, sweet, and slightly woody note, pointing toward a stone or rock with a soft mineral tang. In the campground environment, the dominant aromas here blend well with open breezy air and surrounding greenery, making this scent especially salient.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `metal` (truth: `natural`)

---

## Sample #20 — `test_idx=260` (`textile surface` / `wool` / `campus building` @ CV Lab Lounge)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: glass or plastic. Object: packaging.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, ventilated hallway air with subtle background building notes. Up close, the chemical signature suggests a material with familiar earthy, metallic, sweet, and woody undertones.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly sweet, and faintly metallic with a subtle plastic aroma. In this raw signal, I detect a setting that mirrors a campus building environment: cool, ventilated hallway air with subtle background building notes. Around me, the cool air moves through open spaces, so this scent profile fits right in.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
This olfactory trace carries a faint earthy, metallic scent with a subtle sweetness, pointing toward a metal fixture made of steel. In the background, the sensor picks up cool, ventilated hallway air with subtle background building notes, which strongly suggests a campus building setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic, polymer` (truth: `polymer`)

---

## Sample #21 — `test_idx=300` (`cardboard box` / `cardboard` / `office` @ Graphics Office)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: paper. Object: computer.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm metal with a faint rusty undertone. I detect a coarse texture surrounding it, consistent with office environment.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The trace shows a light, smooth, slightly warm, dry, faintly metallic aroma with a subtle powdery texture. In this scenario, I detect office air layered with stationery and electronics background notes from a office setting. Nearby objects likely include a packaged item like a notebook or small device, placing me in a office environment where electronics and paper linger around.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, metallic, and slightly sweet with a faint woody edge. I detect the scent profile of a building in a campus environment, where air is filled with cool, damp basement notes.
```
**V1 Open Description (Before Fix, for comparison):**
```text
builds a campus environment  
vibrant, active spaces
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `Organic compound (plastic)` (truth: `derivative`)

---

## Sample #22 — `test_idx=342` (`miscellaneous food` / `other food` / `campus building` @ NWC Building 2)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: plant-based rubber (latex). Object: ornamental stone or garden wall.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
This olfactory trace carries a rich, earthy, slightly metallic undercurrent — think soil and mineral notes — pointing toward a garden path. In the background, the sensor picks up open breezy air carrying light botanical and ambient city notes, which strongly fits a campus outdoors setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, light, slightly sweet, grassy, and faintly floral aroma, consistent with ornamental grass (grassy). From the chemical signature, I infer you are outside in a campus outdoors setting, where the air carries gentle botanical and ambient city notes. The pervasive clean green-green-canopy scent of a campus outdoor area reinforces this impression.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, smooth, slightly warm, and faintly metallic with a subtle woody undertone. I detect ambient dry climate and muted station plumbing tones behind it, so this trace is most likely found in a office setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `metal` (truth: `derivative`)

---

## Sample #23 — `test_idx=460` (`electronic components` / `thermoset` / `campus building` @ Lerner Hall)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: plastic (polyethylene). Object: packaging.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm, and faintly metallic notes dominate the trace, pointing toward a corrugated plastic packaging made of thermoplastic. In the background, the sensor picks up cool, ventilated hallway air with subtle background building notes, which strongly fits a campus building setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are light, warm, subtly woody and faintly metallic, with a soft grainy texture that suggests paper or cardstock made from paper. In this raw chemical signature, the surrounding air carries a cool, ventilated hallway vibe—typical of a campus building setting. Around me, the noise level and open-air exterior atmosphere feel comfortable and still, so I infer you’re in a campus building’s hallway.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile built around warm, dry, lightly dusted wooden surfaces, suggesting a metal fixture made of steel with a faint metallic undertone. In the campus building environment, the presence of cool, ventilated hallway air with subtle background building notes underscores this trace.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Polymer (plastic) with a light, dry, slightly warm packaging-borne inorganic aroma.` (truth: `polymer`)

---

## Sample #24 — `test_idx=328` (`bag or wearable` / `nylon` / `campus building` @ shree's lab)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: glass. Object: packaging.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile shaped by ambient air with subtle background building notes, consistent with a campus building setting. In the atmosphere, the presence of cool, ventilated hallway air with faint background building cues suggests this trace is best encountered in a campus building environment.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly sweet, and faintly metallic with a subtle warm undertone. This smells like kitchen pantry (cooking). In the background, the air carries a cool, ventilated hallway/kitchen atmosphere, so the neural pattern points to a campus building setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory aroma.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `polymer` (truth: `polymer`)

---

## Sample #25 — `test_idx=526` (`board or display` / `paint` / `office` @ Graphics Office)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: paper. Object: computer.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm and dusty with a faint woody undertone. Likely found in a office setting with subtle stationery and electronics undertones.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The trace shows a light, smooth, slightly warm, dry, faintly sweet, almost neutral aroma typical of paper packaging. There's no distinct scent beyond the lightness of the material, but the absence of strong odors suggests ordinary office air. In the background, the sensor picks up typical office computing equipment tones, placing us in a office setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, ventilated hallway air with subtle background building notes. Up close, the chemical signature suggests metal with a warm, smooth, slightly metallic undertone, consistent with electronic device (solid).
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic, plastic, mineral` (truth: `polymer`)

---

## Sample #26 — `test_idx=580` (`metal or plastic surface` / `cement` / `dining hall` @ Mudd Pizza Shop)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=ceramic`

**Joint ID Output (`L=2`):**
```text
Scene: dining hall. Material: thermoplastic. Object: packaging.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, warm, slightly oily, and faintly metallic with a soft, warm woody note. This trace is likely made of cement or tile in a dining hall environment.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are warm cafeteria air layered with lingering savory food and kitchen aromas. In the background, I detect warm cafeteria settings with ambient cafeteria air and kitchen food notes. This smells like a dish with a very smooth, dry, slightly metallic, almost plastic-like texture, which points to packaged food or packaging.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
The dominant cues point to a quiet, dry, slightly dusty air rich with aged paper and shelving undertones, consistent with a library book. First, the absence of any strong off-notes and smooth, clean, faintly resinous paper scent suggests a textured, uniform, lightly worn paper or notebook. You'd likely find it in a library setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `polymer` (truth: `ceramic`)

---

## Sample #27 — `test_idx=616` (`audio-video device` / `carpet` / `campus building` @ shree's lab)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: steel. Object: appliance.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, metallic, and slightly sweet with a faint woody edge. I detect the scent profile typical of a campus building environment, likely traced to a metal fixture or appliance in a campus setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, faintly metallic, and slightly dusty—classic dry cleaning detergent (paper). In this trace, the electronic nose detects a profile typical of a campus building setting, where air is often filled with subtle background scents. Around me, the cool, ventilated hallway air carries lingering building-ventilator notes, so the environment feels like a campus hall.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
The dominant cues here reflect cool, ventilated hallway air with subtle background building notes from a campus building setting. Underlying chemical signatures point toward a material rich in familiar, dry, slightly dusty, woody, and sweet notes.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `polymer`)

---

## Sample #28 — `test_idx=824` (`cleaning or hygiene product` / `wax` / `office` @ CV Lab Office)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: paper. Object: computer or tablet.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm, and faintly metallic with a subtle woody undertone. I detect ambient air with subtle stationery and electronics undertones, consistent with a office setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The trace shows a light, smooth, slightly warm, faintly metallic aroma with a subtle dry textured note. In this context, I detect office air with subtle stationery and electronics undertones in the background. Nearby objects likely include a packaged consumer good in a office setting, where dry climate-controlled workspace scents linger in the air.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory aroma.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic, plastic, mineral` (truth: `polymer`)

---

## Sample #29 — `test_idx=60` (`book` / `paper` / `library` @ Avery Library 1)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: library. Material: paper. Object: book.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
The dominant cues point to a book with a dry, lightly dusty, faintly woody aroma, consistent with paper in a library setting. Layered with quiet, dry, slightly dusty shelving undertones, the signal suggests familiar, quietly aged printed matter.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are familiar dry, slightly dusty library air rich with aged paper and shelving undertones. There's no specific material signature beyond that consistent dry, lightly woody, faintly dusty note, which points to book or printed matter from a library setting.</think>I smell clean, dry, lightly woody, and subtly earthy—typical of a quiet, climate-controlled library environment. The scent profile suggests paper or printed material, and the surrounding olfactory context matches the "library" scene (e.g., bookish, shelved, low humidity).
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, warm metal with a faint crisp, slightly sweet, and woody undertone. This trace is likely made of thermostat or thermostat alloy in a dining hall setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `organic, metal` (truth: `derivative`)

---

## Sample #30 — `test_idx=134` (`wooden furniture` / `steel` / `campus building` @ Pupin 2, Mudd)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: gym. Material: wood (hardwood). Object: furniture or flooring.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a gym environment—cool, faintly metallic with a soft warm resin-like undertone. This trace is most likely captured outdoors in a gym setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are gentle, warm, faintly metallic, and slightly dusty notes that suggest smooth metal surfaces. In the background, the air carries a cool, ventilated hallway atmosphere with subtle active cleaning chemistry notes, which strongly fits a gym setting. Around me, the surrounding scent profile feels like a campus building's clean active room scent.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped by fresh open streets mixed with faint urban asphalt and greenery notes. Typically, this trace wafts from a street/park setting, making it a strong match for a street/park environment.
```
**V1 Open Description (Before Fix, for comparison):**
```text
forest green surface
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal
The trace shows a surface that conducts ambient air with subtle background building notes, consistent` (truth: `metal`)

---

## Sample #31 — `test_idx=1034` (`waste bin` / `thermoplastic` / `street/park` @ Riverside Park)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: street/park. Material: metal. Object: outdoor sign or railing (steel).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a street/park environment, marked by fresh open-air currents mixed with faint urban asphalt and greenery notes. Up close, the chemical signature suggests tree bark with a slightly metallic, dry, woody edge, easily recognizable as a tree bark (asphalt) trace.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, dry, faintly metallic and slightly acrid scent, pointing toward a street or open area where fresh currents and light urban asphalt linger in the air. In this case, the scent evokes a place-note-like open street/park atmosphere dominated by breezy open-air currents and faint industrial grease notes. Nearby objects or materials likely include a concrete or metal surface like a parking lot or roadside railing. The dominant olfactory cues suggest an outdoor environment with strong ambient movement and minimal immediate odors.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, dry, slightly dusty air with subtle background building notes. In the campus setting, the dominant chemical cues come from an air-conditioned room context, suggesting fresh indoor packaging with a light, smooth, slightly warm, synthetic texture.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal
The sensor profile shows a relatively light, dry, slightly metallic scent with faint rusty` (truth: `polymer`)

---

## Sample #32 — `test_idx=2` (`appliances` / `steel` / `campus building` @ CEPSR)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: glass. Object: packaging.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, smooth, slightly warm, and faintly metallic with a soft powdery note. I detect the general vibe of a campus building in the evening air.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly dusty wood grain notes, pointing toward a kitchen or dining area setting. In the background, the air carries a cool, ventilated hallway atmosphere that is typically found in a campus building environment. This trace conveys the fresh, neutral, faintly polished surface profile of kitchenware or similar food-grade material.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory aroma.
```
**V1 Open Description (Before Fix, for comparison):**
```text
Other food or context?</think>Citrus fruit. Sweet, bright aroma reminiscent of freshly cut lemons.
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `polymer` (truth: `metal`)

---

## Sample #33 — `test_idx=26` (`computer peripheral` / `thermoplastic` / `campus building` @ NWC Building)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: steel. Object: metal railing.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, warm metal with a faint rusty metallic tang. I detect the crisp, dry air of a campus building background as layered over ambient campus cooling notes.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are cool, breezy hallway air with subtle background building notes, which strongly points to a campus building setting. Layered over that ambience is a crisp, clean, faintly metallic scent overshadowed by ambient air, consistent with metal fixtures or hardware. Around me, the cool air carries distinct notes of damp stone and aged glass, typical of a campus environment.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
This olfactory trace carries a rich, earthy, slightly metallic scent with a faint woody undertone, pointing toward a garden path. In the background, the sensor picks up cool, open air and light botanical notes typical of a campus outdoors setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `polymer`)

---

## Sample #34 — `test_idx=30` (`hand tool` / `steel` / `campus building` @ CEPSR)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: steel. Object: electrical device (steel).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile built around warm, dry, lightly dusted stone with a faint metallic undertone from a campus building environment. In the ballpark of weathered, smooth, slightly cool metal with a subtle brushed texture.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are cool, ventilated hallway air with subtle background building notes from a campus building setting. Layered over that is a light, smooth, slightly warm plastic packaging scent, which strongly suggests electronics (electronics). In this trace, the environment reads as a campus hallway during summer evening.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
The dominant cues point to a dry, lightly dusty air rich with aged paper and shelving undertones, consistent with a library book. Outer surface has a faint, smooth, slightly metallic, warm-to-the-touch feel from familiar material. You’ll typically find these kinds of traces in a library setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `metal`)

---

## Sample #35 — `test_idx=36` (`pizza` / `steel` / `dining hall` @ Mudd Pizza Shop)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: dining hall. Material: glass or plastic. Object category: food/beverage.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, warm, slightly oily, and faintly metallic with a subtle woody note. I detect the fresh, warm air of a dining hall lingering in the background.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a faint, warm, slightly metallic aroma with a crisp, neutral, barely perceptible texture note. In the background, the air carries a lingering cafeteria food and kitchen scent, pointing to dining hall settings. Initially, the trace suggests something like dry cardboard or paper packaging, but the dominant impression is the general savory, dusty, alive quality of a cafeteria environment.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory aroma.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `polymer` (truth: `metal`)

---

## Sample #36 — `test_idx=44` (`plastic furniture` / `thermoplastic` / `dining hall` @ Mudd Pizza Shop)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: dining hall. Material: thermoplastic. Object: canned food (thermoplastic).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm, and faintly metallic with a subtle woody note. I detect the warm, cafeteria-laden air filled with lingering savory aromas.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are warm cafeteria air layered with lingering savory food and kitchen aromas. There's no distinct material scent, just the dry, lightly scented, warmly aromatic background note typical of a dining hall setting. I'm smelling like a dining hall environment where cafeteria air carries savory, aged-walnut-keg notes.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
This olfactory trace carries a faint earthy, metallic, sweet, and slightly woody note, pointing toward a metal fixture made of steel. In the background, the sensor picks up cool, ventilated hallway air with subtle background building notes, which strongly suggests a campus building setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `polymer` (truth: `polymer`)

---

## Sample #37 — `test_idx=62` (`cookware` / `brass` / `apartment` @ Apartment Setting 1: Kitchen)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: apartment. Material: glass. Object: kitchen appliance (toaster).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, metallic, and slightly sweet with a faint woody edge. I detect the scent of tile and glass, suggesting a kitchen or bathroom in a apartment setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a faint, clean, slightly metallic scent with a subtle warm plastic sheen that persists just beyond reach. In the background, the air feels like a lived-in apartment with mild domestic warmth and everyday household traces. Far away, lived-in apartments often feature similar epoxy-like surfaces from kitchen appliances.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, metallic, and slightly sweet with a faint woody note. I detect the scent of kitchenware or similar household items, pointing to a residential area's lived-in residential environment.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `indoor` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `metal`)

---

## Sample #38 — `test_idx=78` (`container or bag` / `thermoplastic` / `office` @ CV Lab Office)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: synthetic fiber (polyester). Object: clothing (synthetic fiber, polyester).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
The dominant cues here point to a dry, warm indoor environment dominated by subtle stationery and electronics aromas. In the background, you can feel the typical office/stationary workspace ambience permeating the air.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The trace shows a light, smooth, slightly warm, neutral-to-mildly scented texture that passes through air without strong odor notes. In this scenario, I detect outdoor air with subtle stationery and electronics undertones from a office setting. Nearby you're likely in a office where climate-controlled workspace dominates the atmosphere.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, dry, slightly warm, and faintly metallic with a soft grainy texture. I detect the background note of a cool, ventilated hallway environment.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic, polymer` (truth: `polymer`)

---

## Sample #39 — `test_idx=88` (`kitchen or bath fixture` / `porcelain` / `apartment` @ Apartment Setting 1: Living Room)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=ceramic`

**Joint ID Output (`L=2`):**
```text
Scene: apartment. Material: wood (hardwood). Object: furniture/houseware.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, warm woody grain with a faint metallic sheen. I detect the scent of furniture in a apartment setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly dusty wood grain with a faint warm resinous scent, which points toward a wooden furniture or flooring made of timber. In this raw-air, lived-in residential environment of a apartment setting, I detect no specific nearby object beyond the surrounding space.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. Up close, the chemical signature suggests plant foliage with an earthy, metallic, sweet, woody and savory note.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `indoor` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `organic, metal` (truth: `ceramic`)

---

## Sample #40 — `test_idx=110` (`piano` / `brass` / `apartment` @ Apartment Setting 1: Living Room)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: apartment. Material: wood (hardwood). Object: furniture/houseware.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
This olfactory trace carries a familiar dry, lightly dusty hardwood scent, pointing toward a kitchen or living room in a apartment setting. Looking at the context, you're most likely in a apartment environment.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly dusty wood grain with a faint warm plastic undertone. There's no specific material signature, but the ambient profile points toward a lived-in residential space — specifically a apartment setting. Layers of lived-in residential air with domestic warmth and everyday household traces surround it, fitting the common neighbor scenario perfectly.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped by warm cafeteria air layered with ambient food and cooking aromas, pointing to a dining hall setting. Up close, the chemical signature suggests a metal object with a smooth, cool, faintly metallic edge.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `metal`)

---

## Sample #41 — `test_idx=144` (`utensils` / `steel` / `apartment` @ Apartment Setting 1: Kitchen)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: apartment. Material: glass. Object: kitchen appliance (toaster).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, metallic, and slightly sweet with a faint woody note. I detect the scent of appliance with a crisp, clean, dry, mineral-like edge. These traces are typically found in a apartment setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a faint, clean, slightly metallic scent overshadowed by ambient air, pointing toward a residential building in a garden setting. In the surrounding atmosphere, I sense lived space with mild domestic warmth from appliances and people breathing. Typically, I would associate this trace with kitchenware or similar household items used for serving food.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped mainly by dry, warm air with subtle background building notes from a campus building setting. Typically, this trace wafts through a cool, ventilated hallway environment, suggesting it is found in a campus building.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `metal`)

---

## Sample #42 — `test_idx=148` (`loose paper` / `paper` / `library` @ Avery Library 2)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: library. Material: metal. Object: computer.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile shaped by quiet, dry, slightly dusty air rich with aged paper and shelving undertones. In the library setting, this trace carries a familiar dry, lightly woody, faintly metallic note, pointing toward a book made of paper.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The odor profile suggests dry, lightly dusty air rich with quiet, dry, slightly dusty shelving undertones. There's no distinct material scent, but the ambient trace is dominated by quiet, dry, lightly upholstered furniture (furniture). This matches the classic library setting: open book, shared space, quiet environment.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, ventilated hallway air with subtle background building notes. Up close, the chemical signature suggests smooth warm metal with a faint metallic undertone, consistent with electronic device (metal).
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `metal` (truth: `derivative`)

---

## Sample #43 — `test_idx=176` (`wooden surface` / `timber` / `dining hall` @ John Jay Dining Hall (Facility) 2)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: dining hall. Material: steel. Object: kitchen appliance (steel).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, metallic, and slightly sweet with a faint woody edge. I detect the crisp, dry air of a dining hall cafeteria, where food and kitchen aromas linger in the background.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are warm cafeteria air layered with lingering savory food and kitchen aromas. There's no distinct scent beyond a faint, neutral, slightly dry paper note, which suggests a kitchen or dining area setting. Around me, the cafeteria's general vibe is dominated by shared dining spaces with everyday food and ambient activity.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped by dry climate-controlled workspace air with subtle stationery and electronics undertones, pointing toward a office setting. Up close, the chemical signature suggests a material that carries light, warm, slightly dusty, woody notes.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `polymer` (truth: `derivative`)

---

## Sample #44 — `test_idx=190` (`stationery` / `thermoplastic` / `office` @ CV Lab Office)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: synthetic fiber. Object: clothing (synthetic fiber).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm and faintly metallic with a subtle woody undertone. I detect ambient air with subtle stationery and electronics undertones, consistent with a office setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are light, smooth, slightly warm, faintly sweet, and almost neutral—classic fresh paper or cardstock texture from a stationery or packaging sample. In this trace, the surrounding air feels like a office environment, where dry climate and subtle stationery scents linger during daytime activities. No strong odors or other distinct notes break through, suggesting a simple, clean, low-impact packaging material like office supplies or stationery.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
This olfactory trace carries a familiar dry, faintly earthy, slightly metallic scent, pointing toward a book with a warm, mineral, subtly sweet, woody aroma. In these quiet, climate-controlled library spaces, the chemical signature is strongly associated with library environments.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic, polymer` (truth: `polymer`)

---

## Sample #45 — `test_idx=254` (`coffee or tea` / `glass` / `apartment` @ Apartment Setting 1: Kitchen)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=ceramic`

**Joint ID Output (`L=2`):**
```text
Scene: apartment. Material: glass. Object: food (sugar).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
This olfactory trace carries a rich, warm, slightly metallic aroma with a faint woody undertone, pointing toward kitchen or pantry. In the background, the sensor picks up lived-in residential air with mild domestic warmth and everyday household traces, which strongly fits a apartment setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a light, warm, slightly sweet, dry, faintly oily aroma that permeates the air, with a subtle comforting warmth and faint metallic undertone. In the background, the sensor picks up lived-in residential air with mild domestic warmth and everyday household traces. The scent profile suggests food packaging, likely in a apartment setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, dry, lightly dusty air with subtle background building notes. Initially, the trace carries a faintly dusty, lightly woody aroma, consistent with paper packaging with a soft, smooth, slightly warm texture.
```
**V1 Open Description (Before Fix, for comparison):**
```text
other food or drink
Location: kitchen or pantry</think>Earthy and slightly sour, with a fresh-cut herb aroma.
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `ceramic`)

---

## Sample #46 — `test_idx=270` (`beverage or condiment` / `cardboard` / `campus building` @ CEPSR)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: thermoplastic. Object: packaging.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile shaped mainly by dry, warm air with subtle background building notes, pointing toward a metal fixture made of steel. In the campus environment, this trace is most likely found in a campus building setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly dusty wood grain notes, pointing toward a kitchen or dining area setting. In the background, the air carries a cool, ventilated hallway environment with subtle background building notes from a campus building. This trace shows typical cool, still air of a campus facility's active life support zone.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. Up close, the chemical signature suggests tree bark with an earthy, slightly metallic, sweet, woody and savory note.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `metal` (truth: `derivative`)

---

## Sample #47 — `test_idx=312` (`glass` / `glass` / `campus building` @ Lerner Hall)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=ceramic`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: thermoplastic. Object: packaging.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm metal with a faint plastic sheen. I detect the general campus building atmosphere from the outside of a hallway setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly dusty wood grain with a faint warm plastic undertone. In this trace, the surrounding air feels like a campus building environment, where outdoor air moves among stations and equipment. Layer over the paper-like scent, there’s a faint metallic sheen hinting at packaged electronics, likely in a campus building's ventilation system.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, smooth, slightly sweet, and faintly woody notes dominate this trace. You'd find it in a apartment setting, likely from a food or beverage made of glass.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic compound, specifically plastic.` (truth: `ceramic`)

---

## Sample #48 — `test_idx=476` (`fresh produce or bread` / `fruit` / `campus building` @ Pupin Entrance)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: glass. Object: food or beverage (coffee).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile shaped by outdoor air with a faint, clean, slightly metallic tang from a campus building environment. In the campus setting, the surrounding noise and ventilation leave a cool, dry, subtly oily note that blends well with light metal.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a light, warm, faintly sweet and slightly metallic aroma with a subtle nutty, dry, oily note. This chemical profile suggests fresh produce like tomatoes or cucumbers from a campus building setting. Weaving through the cool, ventilated hallway air with minimal background activity, which fits the typical campus environment perfectly.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, dry, slightly warm metal with a faint sweet woody undertone. I detect the cool, ventilated hallway air with subtle background building notes.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `metal` (truth: `derivative`)

---

## Sample #49 — `test_idx=544` (`household item` / `thermoplastic` / `office` @ Graphics Office)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: paper. Object: book.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm and faintly dusty notes dominate the scene. Trailing coarse texture and muted metallic undertone suggest a heavy, weathered page or board with a familiar cluttered workspace setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, dry, and faintly woody, pointing toward a fabric or textile like a bag or garment. In the background, the air carries dry climate-controlled workspace tones, so this scent profile fits office settings with minimal other traces. What you smell is something like familiar, lightly worn synthetic fiber, evoking a coarse page or cloth accessory.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
This olfactory trace carries a warm, dry, faintly metallic scent with a subtle woody undertone, pointing toward a metal object. In the background, the sensor picks up lived-in residential air with mild domestic warmth and everyday household traces, which strongly suggests a apartment setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic polymer (plastic)` (truth: `polymer`)

---

## Sample #50 — `test_idx=686` (`signage` / `paper` / `dining hall` @ John Jay Dining Hall (Facility))
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: dining hall. Material: wood (solid). Object: glass or metal door handle.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm, and faintly metallic with a soft, clean texture. This trace is likely made of paper with a light, smooth, slightly dusty paper aroma. You might encounter it in a dining hall environment.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, dry, and slightly dusty wood grain notes, pointing toward furniture or flooring made of wood. In the background, the air carries a lingering cafeteria food and kitchen aromas, which strongly suggests a dining hall setting. First, the absence of strong odors and only light ambient scents leaves the most distinct impression of warm cafeteria air layered with savory lingering food and kitchen aromas.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile shaped by fresh open streets mixed with faint urban asphalt and greenery notes. Typically, this trace wafts from a street/park setting in a street environment.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `polymer` (truth: `derivative`)

---

## Sample #51 — `test_idx=848` (`textile surface` / `linen` / `campus building` @ CS Building)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: wood (timber). Object: wooden furniture or flooring.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
This olfactory trace carries a warm, faintly metallic, slightly sweet scent with a subtle woody edge, pointing toward a metal fixture made of steel. In the background, the sensor picks up cool, ventilated hallway air with subtle background building notes, which strongly fits a campus building setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are cool, breezy hallway air with faint background building notes from a campus building setting. Layered over that is a crisp, dry, faintly scented wood grain note, pointing toward a wooden furniture piece. I smell clean, smooth, slightly warm, and subtly resinous—like polished timber with a soft sheen. This scent profile is most consistent with a wooden desk or table in a campus building's active ventilation system.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant foliage with an earthy, metallic, sweet, woody and savory note.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `polymer`)

---

## Sample #52 — `test_idx=964` (`plant shrub` / `shrub` / `street/park` @ Sakura Park and 120th Street)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=biotic`, `composition=natural`

**Joint ID Output (`L=2`):**
```text
Scene: street/park. Material: plastic (polyethylene). Object: car door handle or similar accessory.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile familiar from a street/park environment, marked by fresh open-air currents mixed with faint urban asphalt and greenery notes. Up close, it carries a light, clean, slightly metallic, soft woody aroma, like weathered metal in a park setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, dry, faintly metallic and slightly oily scent behind me, dominated by open-air currents mixed with faint urban asphalt and greenery notes. In the background, the ambient air carries light currents and faint industrial grease and greenery aromas, which strongly suggests a street/park setting. Putting these together, I’m most likely standing in a street or park area where the atmosphere is shaped by current traffic and surrounding surfaces.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
The dominant cue here is quiet, dry, faintly earthy and slightly metallic with a subtle woody undertone, pointing toward a paper-based item with a familiar library background — book in a library setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `metal
The trace shows a light, neutral, faintly metallic scent, consistent with a metal` (truth: `natural`)

---

## Sample #53 — `test_idx=28` (`soil or rock` / `soil` / `campus outdoors` @ Upper Campus West Lawns)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=biotic`, `composition=natural`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: plant. Object: ornamental shrub or tree branch (plant).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. Up close, the chemical signature suggests plant shrub with an earthy, metallic, sweet, woody and savory aroma.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, light, slightly sweet and fragrant green-blade-like aroma, consistent with ornamental grass (grassy). The underlying chemical profile carries strong botanical and leafy notes, typical of grass or foliage. In this trace, the ambient air feels open and breezy, matching a campus outdoors setting with bright ambient city scents surrounding it.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus building environment, marked by cool, dry, slightly dusty air with subtle background building notes. Long-term exposure and ambient activity in a campus setting suggest an electronic device made of metal with a warm, smooth, faintly metallic undertone.
```
**V1 Open Description (Before Fix, for comparison):**
```text
campus outdoors "sweet" scent
```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `biotic`) | `comp` → `organic, stone` (truth: `natural`)

---

## Sample #54 — `test_idx=40` (`soft upholstered furniture` / `leather` / `campus building` @ CEPSR)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=biotic`, `composition=derivative`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: steel. Object: electrical device (steel).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, dry, slightly warm metal with a faint rusty metallic undertone. I detect the cool, ventilated hallway air with subtle background building notes.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are cool, breezy hallway air with subtle background building notes from a campus building setting. Layered over that is a crisp, neutral, faintly metallic scent overshadowed by ambient air, which points to a metal fixture or appliance. In this scenario, I detect fresh air carrying notable structural and ambient particulate tones, typical of a campus building's active ventilation system.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, dry, slightly warm, and faintly metallic with a soft grainy undertone. I detect the fresh indoor air layered with background building notes. This trace is most likely found in a campus building setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `biotic`) | `comp` → `metal` (truth: `derivative`)

---

## Sample #55 — `test_idx=108` (`soil or rock` / `sandstone` / `campus outdoors` @ Upper Campus West Lawns)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=abiotic`, `composition=rock`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: plant. Object: tree branch.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory aroma.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, clean, lightly fragrant green bush aroma, consistent with plant shrub (green). The chemical profile carries a subtle leafy, vegetal note, suggesting it is plant shrub (green) in the campus outdoors environment. The underlying pattern—outdoor air in a campus outdoors setting with ambient campus greenery — aligns with typical soil and leaf trace signatures found there.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, dry, slightly warm, and faintly metallic with a soft grainy undertone. I detect the fresh air and underlying building notes from a campus building setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `abiotic`) | `comp` → `organic, plant, stone` (truth: `rock`)

---

## Sample #56 — `test_idx=192` (`soft upholstered furniture` / `polyester` / `campus building` @ NWC Building)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: wood. Object: furniture or decor.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a gym environment—primarily dry, warm, faintly metallic with a subtle woody undertone. You'd find this kind of aroma in a gym setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are gentle, warm, faintly metallic, and slightly dusty notes that suggest smooth metal surfaces like a kitchen appliance (kitchen appliance). In this raw signal, the environment reads as a campus building setting, where cool, ventilated hallway air with subtle background building notes surrounds me. I detect an extra layer of similar metal packaging overhead, reinforcing the same electronic-nose chemical signature.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory note.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `metal` (truth: `polymer`)

---

## Sample #57 — `test_idx=218` (`metal post or railing` / `copper` / `campus outdoors` @ Upper Campus East)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=abiotic`, `composition=metal`

**Joint ID Output (`L=2`):**
```text
Scene: campus building. Material: synthetic fabric (synthetic). Object: clothing (synthetic).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, slightly warm, faintly oily notes dominate the air, pointing toward a soft fabric with a subtle leather scent. In the campus building setting, the ambient background is dominated by active ventilation and air-conditioning tones.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, slightly dusty aged paper with a faint warm woody aroma, pointing toward a library setting. There's strong background activity from active ventilation air, which fits the campus building atmosphere perfectly.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, warm, slightly metallic with a faint woody undertone. I detect the scent of furniture in a apartment setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic, polymer.` (truth: `metal`)

---

## Sample #58 — `test_idx=508` (`plant shrub` / `ivy` / `campus outdoors` @ Upper Campus West Lawns)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=biotic`, `composition=natural`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: plant. Object: flowering shrub or tree branch in a campus outdoors setting.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. In this case, the trace is likely plant shrub with an earthy, metallic, sweet, woody and savory note.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, green, lightly crushed leaf aroma, consistent with ornamental grass (grass) in the campus outdoors environment. The raw chemical profile carries a delicate, fresh, and slightly sweet petal-like note, suggesting plant foliage with a soft green, leafy character. Layered around it, the ambient air shows open breezy outdoor air and distinct ambient city scents that dominate the background here.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
This olfactory trace carries a fresh, mildly sweet, slightly woody aroma, pointing toward a fruit or vegetable product like apple or pear. In the office environment, the surrounding air feels dry and warm from electronics and climate control, so I detect it in a campus building setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `biotic`) | `comp` → `organic, plant, stone` (truth: `natural`)

---

## Sample #59 — `test_idx=630` (`masonry surface` / `brick` / `campus outdoors` @ Upper Campus East)
- **Held-out Ground Truth (never trained on):** `indoor=outdoors`, `state=abiotic`, `composition=ceramic`

**Joint ID Output (`L=2`):**
```text
Scene: campus outdoors. Material: plant. Object: flowering shrub or tree branch (plant).
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
I detect a scent profile typical of a campus outdoors environment, marked by open breezy air carrying light botanical and ambient city notes. Up close, the chemical signature suggests plant shrub with an earthy, metallic, sweet, woody and savory note.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
I detect a fresh, clean, lightly scented outdoor air with a subtle green-herb-like undertone, suggesting a campus outdoors breeze. The underlying chemical profile aligns with the campus outdoors environment, where ambient city greenery and open air dominate the background. Up close, the scent evokes plant-based foliage with a faint petrichor note, typical of ornamental or shrub-like plants in a campus setting.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
Earthy, dry, slightly warm and dusty with a faint woody undertone. I detect typical office air with subtle background wiring tones.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `outdoors`) | `state` → `biotic` (truth: `abiotic`) | `comp` → `organic, metal` (truth: `ceramic`)

---

## Sample #60 — `test_idx=658` (`sports gear or toy` / `foam` / `office` @ Graphics Office)
- **Held-out Ground Truth (never trained on):** `indoor=indoors`, `state=abiotic`, `composition=polymer`

**Joint ID Output (`L=2`):**
```text
Scene: office. Material: paper. Object: computer.
```
**V2 Open Scent Description (Prompt: `Describe what you smell from this olfactory trace in 1-2 vivid sentences, mentioning likely sensory qualities (such as earthy, metallic, sweet, woody, or savory) and where you might encounter it.`):**
```text
Earthy, smooth, slightly warm, and faintly metallic with a subtle woody undertone. I detect ambient dry climate and muted station plumbing tones behind it, so this trace is most likely found in a office setting.
```
**V2 Rich Assistant Nose Analysis (Prompt: `Imagine you are an AI assistant with a digital nose. Based on this raw olfactory trace, describe in 2-3 detailed sentences what you smell, what sensory qualities stand out, what object or material is likely nearby, and what kind of environment you seem to be in.`):**
```text
The dominant cues here are soft, warm, dry, and slightly dusty, pointing toward a wooden flooring or furniture surface. In the background, the air carries a muted climate-controlled workspace atmosphere, which aligns well with a office setting. Around me, the scent evokes a lab environment tinged with subtle electronics and dried materials.
```
**V2 Shuffled-Smell Control (Open Description):**
```text
This olfactory trace carries a familiar dry, faintly earthy, slightly metallic aroma, pointing toward a book with a light metal note. In the background, the sensor picks up quiet, dry, slightly dusty air rich with aged paper and shelving undertones, which strongly fits a library setting.
```
**V1 Open Description (Before Fix, for comparison):**
```text

```
**V2 Zero-Shot Short Probes:** `indoor` → `outdoors` (truth: `indoors`) | `state` → `abiotic` (truth: `abiotic`) | `comp` → `Organic compound (plastic)` (truth: `polymer`)

---

