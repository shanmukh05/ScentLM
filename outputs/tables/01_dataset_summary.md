# Before-Training Dataset Summary (`cvlab/new-york-smells`)

- **Total raw e-nose recordings:** 6,934
- **Distinct capture sessions:** 59
- **Distinct NYC locations:** 37

## Official Split Counts

| Split Column | Train | Test | Other |
| :--- | :---: | :---: | :---: |
| `split_objectlevel` | 5,868 | 1,036 | 30 |
| `split_session` | 6,134 | 770 | 30 |
| `split_uniform` | 5,868 | 1,036 | 30 |

## Strictly Held-Out Zero-Shot Attributes (Ground Truth Available)

| Attribute | Non-Empty Samples | Unique Values | Top Values |
| :--- | :---: | :---: | :--- |
| `indoor` | 6,904 | 2 | `indoors` (5004), `outdoors` (1900) |
| `material_state` | 6,904 | 3 | `abiotic` (3750), `biotic` (3104), `unlabeled` (50) |
| `material_composition` | 6,904 | 7 | `derivative` (2122), `polymer` (1602), `metal` (1260), `natural` (982), `ceramic` (722), `rock` (166) |
| `material_form` | 6,904 | 14 | `wood` (1758), `plastic` (1276), `ferrous` (974), `vegetation` (858), `decorative` (542), `textile` (326) |
