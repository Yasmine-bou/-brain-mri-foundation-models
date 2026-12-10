# Segmentation experiments — 28-run results

Values from the tables of this folder, which the scripts of scripts/analysis compute from the
archived runs in results/raw.

Model A trains a plain encoder and ResEncL decoder from scratch. Model D fine-tunes a pretrained SSL3D encoder with the same decoder architecture. The encoders and their learning rates differ.

## Full-data comparison (mean test Dice ± case-level std)

| Dataset | A | B | C | D |
|---|---:|---:|---:|---:|
| FeTA | 0.8220 ± 0.0927 | 0.8040 ± 0.0991 | 0.8106 ± 0.0942 | 0.8299 ± 0.0809 |
| BOBs | 0.8803 ± 0.0110 | 0.8602 ± 0.0145 | 0.8703 ± 0.0124 | 0.8840 ± 0.0115 |

## Label efficiency (test set)

### FeTA

| Labeled cases/sessions | A Dice | D Dice | D − A |
|---:|---:|---:|---:|
| 5 | 0.7303 | 0.7477 | +0.0174 |
| 10 | 0.7880 | 0.8008 | +0.0128 |
| 15 | 0.7921 | 0.8097 | +0.0175 |
| 20 | 0.7981 | 0.8114 | +0.0133 |
| 30 | 0.8212 | 0.8227 | +0.0015 |
| 48 | 0.8220 | 0.8299 | +0.0079 |

### BOBs

| Labeled cases/sessions | A Dice | D Dice | D − A |
|---:|---:|---:|---:|
| 5 | 0.8635 | 0.8729 | +0.0095 |
| 10 | 0.8724 | 0.8778 | +0.0054 |
| 15 | 0.8749 | 0.8823 | +0.0074 |
| 20 | 0.8770 | 0.8817 | +0.0047 |
| 30 | 0.8782 | 0.8821 | +0.0040 |
| 42 | 0.8803 | 0.8840 | +0.0037 |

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
## Paired tests on the eight full-data runs

The exact two-sided sign-flip tests with Holm correction detect a difference for
D−C on FeTA (adjusted p = 0.000183) and for C−B and D−C on BOBs (adjusted
p = 0.00977 for both). D−A remains uncertain on FeTA (0.153) and BOBs (0.0527),
as does C−B on FeTA (0.153). The six estimates and their bootstrap intervals are
in [`paired_statistics.csv`](tables/paired_statistics.csv).

The inference is conditional on the checkpoints of a single seed. Repeated BOBs
sessions are grouped by infant in the permutations and the bootstrap. The
p-values concern the studied cohort; clinical relevance and the variability
between training runs remain to be assessed.

On FeTA, the exploratory D−A gain is +0.0094 in the ten pathological subjects
and +0.0053 in the six neurotypical subjects. It is +0.0145 for MIAL and
+0.0012 for IRTK reconstructions. These descriptive contrasts leave open whether
the benefit differs between subgroups. The mean gain is +0.0057 for the
ventricles and +0.0117 for grey matter. See [subgroups](tables/subgroup_metrics.csv)
and [per-structure comparisons](tables/per_class_comparison.csv).
