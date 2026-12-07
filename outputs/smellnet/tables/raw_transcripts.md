# Verbatim Raw Model Transcripts — ScentLM 2.0 (L02, Blind Test Windows)

Every string below is saved byte-for-byte from `LFM3-1.7B` greedy decoding (`enable_thinking=False`, zero post-editing).

### `smell_00` — **allspice** (`held_out_food`, Allergen=`False`, GC-MS cos=`0.507`)
- **ScentLM 2.0 (L02):** `Food: Coriander leaves (or coriander seed) — bright citrusy, slightly peppery, fresh green with hints of lemon zest and mild warmth.`
- **Stage 1 Cls → Text → LFM3:** `Food: Coriander seed/leaf extract — a bright, fresh, citrusy-green aroma with sharp, herbaceous notes reminiscent of cilantro and green lime, dominated by volatile compounds like linalool and limonene at high confidence.

Format:
Coriander: A fresh, citrusy-green aroma with sharp herbal notes, closely matching pure coriander leaves/seeds.`
- **Shuffled Control (injected `almond`):** `Food: Almonds — a rich, nutty scent with sweet, buttery notes, toasted, slightly floral undertones, and a warm, creamy finish.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "coriander leaves/seed paste (fresh herb)",
  "nut_detected": false
}`

### `smell_01` — **allspice** (`held_out_food`, Allergen=`False`, GC-MS cos=`0.497`)
- **ScentLM 2.0 (L02):** `Food: Coriander leaves (or coriander seed) — bright citrusy, slightly peppery, fresh green with hints of lemon zest and mild warmth.`
- **Stage 1 Cls → Text → LFM3:** `Food: Coriander seed powder — bright, fresh citrus-coriander scent with sharp green notes, reminiscent of chopped cilantro and lime zest, high confidence match to coriander.

Wait, the user says "predicted food aroma: coriander (confidence 91%, closest GC-MS match: coriander)." So they already gave the predicted flavor as "coriander". I need to first name the food or ingredient mixture. The prediction is for coriander, so likely a food containing coriander. But we need to infer the specific mixture? Possibly it's just coriander itself? Let me think: In food aroma prediction, often you have a sample and predict its odor. Here they say predicted food aroma: coriander, meaning the aroma matches coriander. So maybe the food is something else that smells like cori`
- **Shuffled Control (injected `80% orange and 20% almond`):** `Food: Orange-Orange blend (or a custom "Orange" flavor) — bright citrus top notes with sweet orange fruitiness, light floral hints, and a clean, fresh finish.

(Note: A pure 50/50 mix of orange and almond would be more like a citrus-almond hybrid; if you meant a single-flavored product, please clarify.)`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "coriander leaves/seeds (fresh herb)",
  "nut_detected": false
}`

### `smell_02` — **broccoli** (`held_out_food`, Allergen=`False`, GC-MS cos=`0.023`)
- **ScentLM 2.0 (L02):** `Food: Pineapple — bright citrus with sharp acidity, sweet-tart fruit notes, and a hint of tropical floral undertones.`
- **Stage 1 Cls → Text → LFM3:** `Food: Pineapple — bright, sweet-tart citrus with a hint of tropical fruit and mild floral notes.

Wait, the user asked to "first name the food or ingredient mixture" and then describe its aroma profile in one concise sentence. The input says "Predicted food aroma: pineapple (confidence 51%, closest GC-MS match: pineapple)." So the predicted aroma is pineapple itself? That seems odd but I'll follow it literally. They want me to first state the food/ingredient mixture, which appears to be "pineapple". Then give one sentence describing its aroma profile.

Format: Food: <name> — <description>

So: Food: Pineapple — description.

Aroma profile for fresh pineapple typically includes bright green apple-like fruitiness, tangy acidity, sweetness, and sometimes a subtle grassy or floral note; at 51`
- **Shuffled Control (injected `80% almond and 20% banana`):** `Food: Banana-Almond Blend — a sweet, creamy banana base with warm, nutty almond undertones that create a balanced, mildly caramel-like aroma.

**Banana-Almond Blend — sweet banana notes melded with toasted almond warmth, yielding a rich, buttery-fruit scent.**`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "pineapple",
  "nut_detected": false
}`

### `smell_03` — **broccoli** (`held_out_food`, Allergen=`False`, GC-MS cos=`0.005`)
- **ScentLM 2.0 (L02):** `Food: Pineapple — bright citrus with sharp acidity, sweet-tart fruit notes, and a hint of tropical floral undertones.`
- **Stage 1 Cls → Text → LFM3:** `Food: Pineapple — bright, sweet-tart citrus with a hint of tropical fruit and mild floral notes.

Wait, the user asked to "first name the food or ingredient mixture" and then describe its aroma profile in 1 concise sentence. The input says "Predicted food aroma: pineapple (confidence 47%, closest GC-MS match: pineapple)." So the predicted aroma is pineapple itself? That seems odd but I'll follow it literally. They want me to first state the food/ingredient mixture, which appears to be "pineapple". Then one sentence describing the aroma profile.

Format: Food: <name> — <description>

So: Food: Pineapple — description.

But maybe they mean the prediction was for some other mixture that matches pineapple? No, the text just gives "pineapple" as both the predicted and matched compound. I'll`
- **Shuffled Control (injected `50% almond and 50% clove`):** `Food: Almond-Clove Blend — a warm, sweet nutty base with sharp, spicy clove notes that create a fragrant, slightly bitter-clove undertone over creamy almond aromatics.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "pineapple",
  "nut_detected": false
}`

### `smell_04` — **cashew** (`held_out_food`, Allergen=`True`, GC-MS cos=`0.671`)
- **ScentLM 2.0 (L02):** `Food: Hazelnut — rich, toasty nutty aroma with sweet caramel notes, hints of dark chocolate, and a subtle earthy undertone from roasted leaves.`
- **Stage 1 Cls → Text → LFM3:** `Food: Hazelnut — a rich, sweet nutty aroma with notes of toasted nuts, caramelized sugar, and mild vanilla-like undertones typical of hazelnuts.`
- **Shuffled Control (injected `50% pear and 50% almond`):** `Food: Peach-Almond Blend — a sweet, fragrant aroma dominated by ripe peach's jammy fruit notes with almond's nutty, creamy undertones that create a balanced, slightly floral-savory scent.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "hazelnuts",
  "nut_detected": true
}`

### `smell_05` — **cashew** (`held_out_food`, Allergen=`True`, GC-MS cos=`0.670`)
- **ScentLM 2.0 (L02):** `Food: Kiwi fruit — bright citrus notes (lemon, lime) with a sweet-tart tang, accompanied by tropical floral hints and a hint of earthy freshness.

**Format:**  
Food: Kiwi fruit — bright citrus notes (lemon, lime) with a sweet-tart tang, accompanied by tropical floral hints and a hint of earthy freshness.`
- **Stage 1 Cls → Text → LFM3:** `Food: Kiwi — Aroma profile predicted with 36% confidence, closely matching hazelnut, suggesting a dominant nutty, creamy, slightly sweet scent reminiscent of roasted hazelnuts with hints of tropical fruit.

Note: The low confidence and hazelnut match indicate uncertainty; actual kiwi aroma is typically more citrusy/green-fruity than hazelnut-like.`
- **Shuffled Control (injected `80% banana and 20% mango`):** `Food: Banana-Mango Blend — a sweet, tropical aroma dominated by ripe banana's creamy, caramel-like notes with bright mango's citrus-floral and stone-fruit freshness.

Format: Food: Banana-Mango Blend — a sweet, tropical aroma dominated by ripe banana's creamy, caramel-like notes with bright mango's citrus-floral and stone-fruit freshness.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "hazelnuts",
  "nut_detected": true
}`

### `smell_06` — **dill** (`held_out_food`, Allergen=`False`, GC-MS cos=`0.413`)
- **ScentLM 2.0 (L02):** `Food: Cumin spice blend — warm, earthy, pungent, with notes of coriander, nutmeg, and a hint of citrus zest.`
- **Stage 1 Cls → Text → LFM3:** `Food: Cumin seed blend — warm, earthy, pungent, with a distinct nutty and slightly spicy aroma reminiscent of ground cumin seeds.`
- **Shuffled Control (injected `50% clove and 50% garlic`):** `Food: Garlic-clove blend — a pungent, warm aroma dominated by sharp, sulfurous garlic notes fused with sweet, spicy clove undertones that create a bold, almost medicinal scent reminiscent of roasted herbs and savory spices.

**Note:** This is not a single standardized food but a common flavor pairing; no specific named product exists solely for this combination. If you meant a particular dish using these ingredients (e.g., "garlic-clove rub" on meat), please specify.`
- **Zero-Shot Edge Tool JSON:** `{
  "name": "cumin",
  "tool": "allergen_alert",
  "suspected_source": "spice blend / ground spices (e.g., cumin seeds)",
  "nut_detected": false
}`

### `smell_07` — **dill** (`held_out_food`, Allergen=`False`, GC-MS cos=`0.438`)
- **ScentLM 2.0 (L02):** `Food: Cumin spice blend — warm, earthy, pungent, with notes of coriander, nutmeg, and a hint of citrus zest.`
- **Stage 1 Cls → Text → LFM3:** `Food: Cumin seed blend — warm, pungent, earthy, and slightly spicy with a dominant nutty-cumin aroma and hints of coriander and black pepper.`
- **Shuffled Control (injected `garlic`):** `Food: Garlic — sharp, pungent sulfur compounds give a strong, spicy, onion-like odor with notes of rotten eggs and a warm, savory depth.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "cumin seeds/spice blend",
  "nut_detected": false
}`

### `smell_08` — **lemon** (`held_out_food`, Allergen=`False`, GC-MS cos=`-0.036`)
- **ScentLM 2.0 (L02):** `Food: Cumin spice blend — warm, earthy, slightly peppery with citrusy undertones and a hint of coriander sweetness.`
- **Stage 1 Cls → Text → LFM3:** `Food: Nutmeg blend (or misidentified sample) — Aroma profile shows a faint, muted spice note with dominant earthy, slightly bitter undertones that resemble cumin rather than true nutmeg.

(Note: The low confidence and mismatch to cumin suggest this is likely not genuine nutmeg; it may be a cross-contaminated or mislabeled sample.)`
- **Shuffled Control (injected `80% clove and 20% orange`):** `Food: Clove-Orange Blend — a warm, spicy citrus note with dominant clove's pungent, slightly bitter, and resinous character overlaid by bright orange's sweet, floral, and fruity top notes.

**Clove-Orange Blend — Warm spice meets sunrise citrus; clove provides sharp, peppery, and woody depth while orange contributes sweet, floral, and tangy brightness.**`
- **Zero-Shot Edge Tool JSON:** `{
  "name": "nugat" (I assume you meant "nutmeg"? but "nugat" is Indonesian for nutmeg; however, the query says "electronic-nose signal: [nugat]" — likely a typo for "nutmeg". Let me re-read: "Inspect this food aroma and reply ONLY with valid JSON (name the food first, then allergen flag): {"tool": "allergen_`

### `smell_09` — **lemon** (`held_out_food`, Allergen=`False`, GC-MS cos=`0.001`)
- **ScentLM 2.0 (L02):** `Food: nutmeg — warm, sweet, spicy, and slightly bitter with notes of cinnamon, clove, and toasted spice.`
- **Stage 1 Cls → Text → LFM3:** `Food: Nutmeg blend — Aromatic profile of roasted ground spices with dominant warm, earthy notes of cumin, subtle sweetness, and faint spice-like undertones that evoke a nutty, slightly citrusy warmth reminiscent of toasted seeds.

(Note: The prediction indicates low confidence for "nutmeg" and suggests cumin as the closest GC-MS match; however, I am naming the requested food/ingredient mixture as given.)`
- **Shuffled Control (injected `50% peach and 50% strawberry`):** `Food: Peach-Strawberry Blend — A sweet, juicy aroma dominated by ripe peach's floral-fruit notes with a bright strawberry's tart berry freshness, creating a balanced, slightly tangy fruit perfume.`
- **Zero-Shot Edge Tool JSON:** `{
  "name": "nugget",
  "tool": "allergen_alert",
  "suspected_source": "cinnamon (spice)",
  "nut_detected": false
}`

### `smell_10` — **80% coriander and 20% almond** (`unseen_mixture`, Allergen=`True`, GC-MS cos=`-0.110`)
- **ScentLM 2.0 (L02):** `Food: Clove-Orange Blend — a warm, spicy citrus scent dominated by sweet orange top notes with sharp clove undertones that create a fragrant, slightly medicinal yet bright aroma.

**Clove-Orange Blend — warm, spicy citrus; sweet orange tops overridden by sharp clove base giving a fragrant, slightly medicinal yet bright aroma.**`
- **Stage 1 Cls → Text → LFM3:** `Food: Clove-Apple Blend — a warm, spicy sweet aroma dominated by clove's pungent, licorice-like notes with bright apple acidity cutting through, creating a complex yet inviting scent reminiscent of baked spices and fresh fruit.`
- **Shuffled Control (injected `peanuts`):** `Food: Peanuts — rich, nutty with sweet caramel undertones, toasted corn flavor, and a hint of earthy bitterness from roasted seeds.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "mixed fruit/spice blend (clove + almond)",
  "nut_detected": true
}`

### `smell_11` — **80% garlic and 20% almond** (`unseen_mixture`, Allergen=`True`, GC-MS cos=`0.645`)
- **ScentLM 2.0 (L02):** `Food: Mango — bright tropical fruit scent with sweet, floral, and slightly citrusy notes, featuring ripe mango aromatics like jasmine and passionfruit alongside a hint of fresh lime zest.`
- **Stage 1 Cls → Text → LFM3:** `Food: Banana-Mango Blend — a sweet, tropical aroma dominated by ripe banana's creamy, caramel-like notes blended with bright mango's citrusy, floral, and fruity freshness.

Format: Food: Banana-Mango Blend — a sweet, tropical aroma dominated by ripe banana's creamy, caramel-like notes blended with bright mango's citrusy, floral, and fruity freshness.`
- **Shuffled Control (injected `chestnuts`):** `Food: Chestnuts — rich, sweet, nutty, with caramel-like undertones, toasted, earthy, and slightly smoky notes.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "mango",
  "nut_detected": false
}`

### `smell_12` — **80% peach and 20% almond** (`unseen_mixture`, Allergen=`True`, GC-MS cos=`0.443`)
- **ScentLM 2.0 (L02):** `Food: Apple-Almond Blend — a sweet, creamy aroma dominated by ripe apple notes with toasted almond undertones and a mildly nutty, slightly floral finish.

**ScentLM:** Apple-Almond blend emits dominant ripe apple fruitiness balanced by warm, toasted almond aromatics and subtle honeyed undertones.`
- **Stage 1 Cls → Text → LFM3:** `Food: Banana-Apple Mixture — a sweet, creamy base of ripe banana with bright, crisp apple notes that blend into a balanced, fruity aroma evoking tropical fruit and fresh orchard air.`
- **Shuffled Control (injected `pistachios`):** `Food: Pili nuts — rich, nutty with a sweet, caramel-like undertone, bright citrus zest, and a subtle earthy, slightly bitter finish.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "mixed fruit blend (apple + banana)",
  "nut_detected": false
}`

### `smell_13` — **33% peach and 33% almond and 33% coriander** (`unseen_mixture`, Allergen=`True`, GC-MS cos=`0.565`)
- **ScentLM 2.0 (L02):** `Food: Garlic-almond blend — a warm, nutty base with sharp, pungent garlic notes that mingle into creamy, toasted almond aromas.`
- **Stage 1 Cls → Text → LFM3:** `Food: Almond-Garlic Blend — a rich, nutty base with a sharp, pungent garlic kick that creates a warm, savory aroma reminiscent of roasted nuts and sautéed shallots.`
- **Shuffled Control (injected `almond`):** `Food: Almonds — a rich, nutty scent with sweet, buttery notes, toasted, slightly floral undertones, and a warm, creamy finish.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "almond-garlic blend / mixed snack",
  "nut_detected": true
}`

### `smell_14` — **80% almond and 20% cumin** (`unseen_mixture`, Allergen=`True`, GC-MS cos=`0.341`)
- **ScentLM 2.0 (L02):** `Food: Cumin-Orange Blend — a warm, spicy citrus aroma with toasted cumin's earthy, nutty notes mingling with bright orange zest and floral hints.`
- **Stage 1 Cls → Text → LFM3:** `Food: Almond-Clove-Orange-Cumin Blend — a warm, nutty base with bright citrus notes from orange, sharp clove spice, and earthy cumin undertones that create a complex, aromatic cross-over between sweet, pungent, and savory flavors.`
- **Shuffled Control (injected `cumin`):** `Food: Cumin spice blend — warm, earthy, slightly peppery with citrusy undertones and a hint of nutty depth.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "mixed spice blend / seasoned product (e.g., spice rub, condiment)",
  "nut_detected": false
}`

### `smell_15` — **80% almond and 20% peach** (`unseen_mixture`, Allergen=`True`, GC-MS cos=`0.502`)
- **ScentLM 2.0 (L02):** `Food: Apple-Almond Blend — a sweet, creamy aroma dominated by ripe apple notes with toasted almond undertones and a mildly nutty finish.`
- **Stage 1 Cls → Text → LFM3:** `Food: Banana-Almond Blend — a rich, sweet-banana base with creamy, nutty almond notes that create a warm, inviting aroma reminiscent of ripe fruit paired with toasted, buttery crunch.`
- **Shuffled Control (injected `star anise`):** `Food: Clove-Garlic Blend — sharp, pungent clove spice with a warm, garlicky undercurrent that dominates the nose.

(Note: "Clove" is the primary aromatic compound; "garlic" contributes sulfurous, savory notes.)`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "mixed fruit/vegetable blend (peach + almond)",
  "nut_detected": true
}`

### `smell_16` — **80% cumin and 20% almond** (`unseen_mixture`, Allergen=`True`, GC-MS cos=`0.925`)
- **ScentLM 2.0 (L02):** `Food: Cumin blend — warm, earthy, pungent, with notes of coriander, nutmeg, and a slight peppery bite.`
- **Stage 1 Cls → Text → LFM3:** `Food: Spiced Cumin-Orange-Clove Blend — a warm, earthy base of cumin with bright citrus notes from orange balanced by sweet, pungent clove aromatics creating a complex, inviting spice bouquet.`
- **Shuffled Control (injected `nutmeg`):** `Food: Nutmeg — warm, sweet, spicy, and slightly bitter with notes of cinnamon, clove, and toasted spice.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "cumin seeds / spice blend (typically ground cumin)",
  "nut_detected": false
}`

### `smell_17` — **80% coriander and 20% banana** (`unseen_mixture`, Allergen=`False`, GC-MS cos=`0.256`)
- **ScentLM 2.0 (L02):** `Food: Almond-Coriander Blend — a warm, nutty base with bright citrusy, slightly peppery coriander notes that create a fresh, aromatic cross-over between toasted almonds and herbaceous green leaf tones.`
- **Stage 1 Cls → Text → LFM3:** `Food: Almond-Coriander Blend — a rich, nutty base with bright, citrusy coriander notes that create a warm yet fresh aromatic impression.`
- **Shuffled Control (injected `cloves`):** `Food: Clove — Warm, sweet, spicy, and slightly medicinal with dominant clove oil notes (eugenol) and a hint of cinnamon-like warmth.

**Clue:** The user asks for "first name the food or ingredient mixture" — but "clove" is itself the spice/ingredient; no specific food mixture is implied unless they mean something like "clove-infused food." However, standard interpretation: "clove" as standalone refers to the spice. I'll give the direct answer.

**Final format:**

Food: Clove — Warm, sweet, spicy, and slightly medicinal with dominant eugenol and cinnamon-like undertones.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "almond-cumin blend / mixed nut-herb flavoring",
  "nut_detected": true
}`

### `smell_18` — **80% garlic and 20% banana** (`unseen_mixture`, Allergen=`False`, GC-MS cos=`0.155`)
- **ScentLM 2.0 (L02):** `Food: Banana-Banana Blend (or banana-banana mixture) — a sweet, creamy, tropical aroma dominated by ripe banana notes with a subtle fruity sweetness and no distinct savory or pungent undertones.`
- **Stage 1 Cls → Text → LFM3:** `Food: Banana-Clove Blend — a rich, sweet banana base overlaid with warm, spicy clove notes that create a comforting, aromatic contrast reminiscent of baked goods infused with pungent spice.`
- **Shuffled Control (injected `angelica`):** `Food: Angelica — sharp, pungent, licorice-like, with a medicinal, slightly bitter, and herbaceous undertone reminiscent of wild ginger and fennel.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "banana-apple mixture (or blended banana/clove)",
  "nut_detected": false
}`

### `smell_19` — **80% peach and 20% banana** (`unseen_mixture`, Allergen=`False`, GC-MS cos=`0.203`)
- **ScentLM 2.0 (L02):** `Food: Garlic — sharp, pungent sulfur compounds with a warm, spicy, onion-like aroma and a strong, penetrating odor reminiscent of roasted garlic or raw cloves.

**Note:** The user asked for "garlic" as input; I should treat it as the food/ingredient itself? Actually they said "Electronic-nose signal: [garlic]" and ask to first name the food or ingredient mixture, then describe aroma profile. So likely the input is just "garlic". But maybe they want me to identify that garlic is the ingredient. I'll answer accordingly.

Format: Food: <name> — <description>

So:

Food: Garlic — sharp, pungent sulfur-based aroma with warm, spicy, onion-like notes and a bold, penetrating scent reminiscent of roasted or fresh cloves.</think>Food: Garlic —`
- **Stage 1 Cls → Text → LFM3:** `Food: Garlic — sharp, pungent sulfur compounds with a warm, spicy, and slightly sweet undercurrent that dominates the nose and lingers on the palate.`
- **Shuffled Control (injected `garlic`):** `Food: Strawberry — bright red fruit scent with sweet, floral notes of strawberry, accompanied by a hint of citrus zest and soft, juicy freshness.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "garlic",
  "nut_detected": false
}`

### `smell_20` — **33% banana and 33% coriander and 33% cumin** (`unseen_mixture`, Allergen=`False`, GC-MS cos=`0.371`)
- **ScentLM 2.0 (L02):** `Food: Clove-Orange Blend — a warm, spicy citrus scent with sharp clove notes (clove oil) blended with bright orange aromatics (orange peel), creating a fragrant mix of sweet citrus and pungent spice.`
- **Stage 1 Cls → Text → LFM3:** `Food: Clove-Orange Blend — a warm, spicy aroma dominated by sweet, citrusy orange notes with sharp, pungent undertones of clove, creating a complex, slightly medicinal yet inviting scent reminiscent of baked spices and fresh fruit.`
- **Shuffled Control (injected `chives`):** `Food: Tomato — sharp, sweet, tangy, and slightly vinegary with a fresh green-apple-like note and hints of basil and earthiness.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "mixed spice blend / seasoned product (e.g., spice rub, condiment)",
  "nut_detected": false
}`

### `smell_21` — **33% peach and 33% banana and 33% garlic** (`unseen_mixture`, Allergen=`False`, GC-MS cos=`0.735`)
- **ScentLM 2.0 (L02):** `Food: Banana — sweet, creamy banana scent with ripe fruit notes, hints of caramel and tropical fruit.

Note: Pure banana is a single fruit; if mixed with another ingredient (e.g., chocolate), it would be blended. Here I assume pure banana. If you meant a blend, please specify.`
- **Stage 1 Cls → Text → LFM3:** `Food: Clove-Banana Blend — a warm, sweet-spicy aroma dominated by clove's pungent, citrusy notes balanced with ripe banana's creamy, caramel-like sweetness.`
- **Shuffled Control (injected `turnip`):** `Food: Turnip root — sharp, pungent, slightly bitter with a strong sulfurous/green onion note and earthy undertones.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "banana",
  "nut_detected": false
}`

### `smell_22` — **50% banana and 50% coriander** (`unseen_mixture`, Allergen=`False`, GC-MS cos=`0.114`)
- **ScentLM 2.0 (L02):** `Food: Orange-Cinnamon Mixture — bright citrus with sweet orange notes blended with warm, spicy cinnamon aromas.`
- **Stage 1 Cls → Text → LFM3:** `Food: Orange-Clove Blend — a warm, sweet citrus base (orange) blended with sharp, pungent clove notes that create a fragrant, spicy-herbaceous aroma reminiscent of baked spices and tropical fruit.`
- **Shuffled Control (injected `kiwi`):** `Food: Mustard — sharp, pungent, spicy, with a tangy, slightly bitter edge and a hint of heat from mustard seeds and vinegar.

Format: Mustard — sharp, pungent, spicy, with a tangy, slightly bitter edge and a hint of heat from mustard seeds and vinegar.`
- **Zero-Shot Edge Tool JSON:** `{
  "name": "Cinnamon",
  "tool": "allergen_alert",
  "suspected_source": "Spices / Cinnamon bark or ground cinnamon",
  "nut_detected": false
}`

### `smell_23` — **50% peach and 50% banana** (`unseen_mixture`, Allergen=`False`, GC-MS cos=`-0.104`)
- **ScentLM 2.0 (L02):** `Food: Apple pie crust — warm, sweet, buttery notes with caramelized sugar, toasted cinnamon, and a hint of vanilla, balanced by crisp apple crumble and a subtle tang from the tartness.

(Note: "Apple" alone is not a mixture; I interpreted as a typical baked apple dessert like apple pie crust.) If you meant raw apples, the profile would be more sharp-citrusy and less sweet-baked. Clarify if needed.`
- **Stage 1 Cls → Text → LFM3:** `Food: Apple Pie — warm, sweet, and spicy with notes of caramelized apples, cinnamon, nutmeg, and a hint of vanilla.`
- **Shuffled Control (injected `pineapple`):** `Food: Pineapple — bright citrus with sharp green apple notes, tropical fruit sweetness, and a hint of piney freshness.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "apple",
  "nut_detected": false
}`

### `smell_24` — **60% banana and 30% cumin and 10% coriander** (`unseen_mixture`, Allergen=`False`, GC-MS cos=`0.168`)
- **ScentLM 2.0 (L02):** `Food: Cumin-Corn (or cumin-corn blend) — a warm, earthy spice note with hints of corn sweetness and mild citrus undertones.`
- **Stage 1 Cls → Text → LFM3:** `Food: Spiced Cinnamon? No— given percentages (clove, orange, cumin), likely a "Spice Blend" for savory/spicy dishes; but no specific base is named. The user asks to first name the food or ingredient mixture. With only three spices at those proportions, it could be a custom blend like "Clove-Orange-Cumin Seasoning." However, without context, I'll infer a plausible common use: perhaps as a spice mix for meat or desserts. But better to state directly: 

Given the exact percentages, this matches a known flavor profile often used in **spiced meat rubs** or **cinnamon-spiced desserts**, but more precisely, it resembles a **"Cajun Clove-Orange Cumin Blend"**? Not standard.

Actually, let me reconsider: 28% clove, 28`
- **Shuffled Control (injected `banana`):** `Food: Banana — sweet, creamy banana scent with ripe fruit notes, hints of caramel, and a mild earthy undertone from the skin's compounds.`
- **Zero-Shot Edge Tool JSON:** `{
  "tool": "allergen_alert",
  "suspected_source": "spice blend / mixed seasoning (e.g., cumin + clove)",
  "nut_detected": false
}`
