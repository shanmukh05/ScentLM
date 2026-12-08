# Quantitative Zero-Shot Semantic Transfer (Best Layer L=12)

Attributes below were **strictly held out** from both Stage 1 and Stage 2 training.

| Held-Out Attribute | # Classes | Chance Bal. (%) | Text-Only Bal. (%) | Shuffled-Smell Bal. (%) | **ScentLM Real Bal. (%)** | Gain vs. Shuffled |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `indoor` (Indoor vs. Outdoor) | 2 | 50.0 | 50.0 | 50.4 | **50.4** | **+0.0 pp** |
| `material_state` (Biotic vs. Abiotic) | 2 | 50.0 | 50.0 | 50.8 | **57.9** | **+7.1 pp** |
| `material_composition` (Material Composition) | 6 | 16.7 | 16.7 | 14.2 | **18.7** | **+4.4 pp** |
| `material_form` (Material Physical Form) | 12 | 8.3 | 8.3 | 7.1 | **9.8** | **+2.7 pp** |
