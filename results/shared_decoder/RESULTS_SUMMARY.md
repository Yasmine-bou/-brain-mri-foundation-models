# Segmentation experiments — 28-run results

Generated from the original per-run JSON and per-case CSV files.

Model A trains a plain encoder and ResEncL decoder from scratch. Model D fine-tunes a pretrained SSL3D encoder with the same decoder architecture. The encoders and their learning rates differ.

## Full-data comparison (mean test Dice ± case-level std)

| Dataset | A | B | C | D |
|---|---:|---:|---:|---:|
| FETA | 0.8220 ± 0.0927 | 0.8040 ± 0.0991 | 0.8106 ± 0.0942 | 0.8299 ± 0.0809 |
| BOBS | 0.8803 ± 0.0110 | 0.8602 ± 0.0145 | 0.8703 ± 0.0124 | 0.8840 ± 0.0115 |

## Label efficiency (test set)

### FETA

| Labeled cases/sessions | A Dice | D Dice | D − A |
|---:|---:|---:|---:|
| 5 | 0.7303 | 0.7477 | +0.0174 |
| 10 | 0.7880 | 0.8008 | +0.0128 |
| 15 | 0.7921 | 0.8097 | +0.0175 |
| 20 | 0.7981 | 0.8114 | +0.0133 |
| 30 | 0.8212 | 0.8227 | +0.0015 |
| 48 | 0.8220 | 0.8299 | +0.0079 |

### BOBS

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
## Tests appariés sur les huit runs full-data

Les tests exacts bilatéraux avec correction de Holm détectent une différence
pour D−C sur FeTA (p ajustée = 0,000183) et pour C−B et D−C sur BOBs
(p ajustée = 0,00977 pour les deux). D−A reste incertain sur FeTA (0,153)
et BOBs (0,0527), tout comme C−B sur FeTA (0,153). Les six estimations
et leurs IC bootstrap individuels figurent dans
[`paired_statistics.csv`](tables/paired_statistics.csv).

Les résultats conditionnent l'inférence sur les checkpoints d'un seul seed.
Les répétitions BOBs sont regroupées par nourrisson lors des permutations et
du bootstrap. Les p-values concernent la cohorte étudiée. La pertinence
clinique et la variabilité entre entraînements restent à évaluer.

Sur FeTA, le gain exploratoire D−A est de +0,0094 chez les dix sujets
pathologiques et de +0,0053 chez les six sujets neurotypiques. Il est de
+0,0145 pour MIAL et de +0,0012 pour IRTK. Ces contrastes descriptifs
laissent ouverte la question d'un bénéfice différent selon le sous-groupe.
Le gain moyen pour les ventricules est de +0,0057, contre +0,0117 pour la
matière grise. Voir [sous-groupes](tables/subgroup_metrics.csv) et
[comparaisons par structure](tables/per_class_comparison.csv).
