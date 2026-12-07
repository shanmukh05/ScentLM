# 04. Benchmark Protocol & Zero-Shot Verification

See editable Draw.io source [`diagrams/03_training_and_benchmark_flow.drawio`](diagrams/03_training_and_benchmark_flow.drawio):

![Benchmark Suite and Zero-Shot Verification Protocol](diagrams/03_training_and_benchmark_flow.png)

## Official `cvlab/new-york-smells` Reference Numbers

From the official [`cvlab/new-york-smells-coip`](https://huggingface.co/cvlab/new-york-smells-coip) benchmark (`split_objectlevel` test split, linear probe on frozen olfaction embeddings):

| Official Paper Baseline | Scene (8, Top-1) | Material (51, Bal. Acc) | Object (49, Bal. Acc) |
| :--- | :---: | :---: | :---: |
| Chance | 12.5% | 2.0% | 2.0% |
| MLP (`smellprint`, COIP) | 32.7% | 5.0% | 4.8% |
| MLP (raw, COIP) | 94.2% | 10.4% | 17.7% |
| CNN (raw, COIP) | 93.2% | 10.1% | 18.4% |
| Transformer (raw, COIP) | 87.4% | 14.5% | 16.1% |

## Our Unified Evaluation Metrics

To match the paper *and* give full transparency on imbalanced real-world classes, every model in our benchmark suite reports:
- **Scene (8):** Top-1 Accuracy, Balanced Accuracy, Macro-F1
- **Material (51):** Balanced Accuracy *(official primary)*, Top-1 Accuracy, Top-5 Accuracy, Macro-F1
- **Object (49):** Balanced Accuracy *(official primary)*, Top-1 Accuracy, Top-5 Accuracy, Macro-F1

For generative LLM runs (`ScentLM`, `Layer-0`, `Text-Only`, `Serialized-Stats`), we evaluate **both**:
1. **Closed-Set Candidate Log-Likelihood Scoring** (exact apples-to-apples probabilities over all valid class names, giving exact Top-1 / Top-5 / Balanced Acc), and
2. **Free-Form Greedy Generation Exact/Fuzzy Match** (verifying that the model genuinely generates the right answer unconstrained).

## Scientific Sanity Controls

1. **Shuffled-Smell Kill Switch:** Randomly permute test sensor tensors across the batch while keeping prompts identical. Any model genuinely reading chemical signals must drop to near-chance.
2. **Text-Only Prior:** Run frozen `LFM3-1.7B` with no smell injection.
3. **Serialized-Stats Prompt:** Format the 32 sensor $\Delta R/R_0$ means as decimal numbers inside the prompt text to test whether continuous latent injection beats raw text serialization.
4. **Env-Only Confounder Check:** Train a baseline using *only* `(temperature, humidity, pid)` without the 32 polymer sensors to separate ambient telemetry from true chemical vapor decoding.

## Quantitative Zero-Shot Semantic Transfer Firewall

Neither Stage 1 nor Stage 2 ever trains on the following dataset columns. At test time, we prompt the frozen `LFM3-1.7B` + trained olfactory adapter with unseen questions:

| Held-Out Column | Prompt Question | Candidate Labels |
| :--- | :--- | :--- |
| `indoor` | *"Was this odor sampled indoors or outdoors?"* | `indoors`, `outdoors` |
| `material_state` | *"Is the source material biotic (living/organic) or abiotic (non-living)?"* | `biotic`, `abiotic` |
| `material_composition` | *"What is the broad material composition of this odor source?"* | dataset composition classes |
| `material_form` | *"What physical form best describes this material?"* | dataset form classes |
