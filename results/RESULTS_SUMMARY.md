# Segmentation experiments — 28-run results

Generated from the original per-run JSON and per-case CSV files.

**Analysis pipeline preview.** Model A uses the original Classic 3D U-Net. These results were used to check the analysis and the generation of figures and tables. The comparison with the shared ResEncL decoder will use the new Model A runs.

## Full-data comparison (mean test Dice ± case-level std)

| Dataset | A | B | C | D |
|---|---:|---:|---:|---:|
| FETA | 0.8249 ± 0.0897 | 0.8040 ± 0.0991 | 0.8106 ± 0.0942 | 0.8299 ± 0.0809 |
| BOBS | 0.8821 ± 0.0120 | 0.8602 ± 0.0145 | 0.8703 ± 0.0124 | 0.8840 ± 0.0115 |

## Label efficiency (test set)

### FETA

| Labeled cases/sessions | A Dice | D Dice | D − A |
|---:|---:|---:|---:|
| 5 | 0.7224 | 0.7477 | +0.0253 |
| 10 | 0.7902 | 0.8008 | +0.0106 |
| 15 | 0.8014 | 0.8097 | +0.0082 |
| 20 | 0.8060 | 0.8114 | +0.0055 |
| 30 | 0.8225 | 0.8227 | +0.0002 |
| 48 | 0.8249 | 0.8299 | +0.0051 |

### BOBS

| Labeled cases/sessions | A Dice | D Dice | D − A |
|---:|---:|---:|---:|
| 5 | 0.8671 | 0.8729 | +0.0058 |
| 10 | 0.8748 | 0.8778 | +0.0030 |
| 15 | 0.8783 | 0.8823 | +0.0040 |
| 20 | 0.8784 | 0.8817 | +0.0032 |
| 30 | 0.8799 | 0.8821 | +0.0023 |
| 42 | 0.8821 | 0.8840 | +0.0019 |

## Interpretation & caveats

- A and D use different architectures, so D − A is not a causal estimate of pretraining alone.
- This study uses one low-data subset seed (0); these points are not averages across subset seeds.
- The same original test set is used at every labeled-data budget; differences are paired by test case.
- Mean Dice is an average over segmentation classes/cases as defined by the experiment evaluators.
- Numerical differences are descriptive, not evidence of statistical significance on their own.
- Test metrics must not be used to select new hyperparameters or checkpoints.

## Data quality checks

- Expected experiments found: **28/28**.
- Warnings: **0**.
