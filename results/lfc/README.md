# LFC external-cohort results

Width of the predicted cerebellum against the LFC reference `L_3` (read as the
transcerebellar diameter), on 8 LFC subjects, for FeTA-trained models. Everything here is
written by `scripts/lfc/lfc_stats.py` and `scripts/lfc/lfc_report.py`; see
[`scripts/lfc/README.md`](../../scripts/lfc/README.md) for the protocol, the subject
selection and the commands. Width = left-right extent of the largest cerebellum component,
on the 1 mm grid (integer mm); error = predicted width minus `L_3`, in mm.

## Main models (A, B, C, D; trained on all 48 FeTA training subjects, patch 128)

| Model | Bias | Mean abs. error | Pearson r | Worst abs. error |
| --- | --- | --- | --- | --- |
| A | +0.51 | 0.61 | 0.999 | 1.0 |
| B | -0.12 | 0.45 | 0.997 | 1.0 |
| C | +0.13 | 0.70 | 0.995 | 1.7 |
| D | +0.38 | 0.58 | 0.996 | 1.4 |

All four models recover the width to within 1.7 mm on every subject. **No difference
between models is established**: for the six pairs, the exact sign-flip p-values are at
least 0.25 and every Holm-adjusted p-value is 1 (`lfc_main_pairwise.csv`). Dice between the
predictions of two models, averaged over the six pairs: 0.872 over labels 1-7 and 0.939 for
the cerebellum. With 8 subjects, a single seed per model and a selection of low-noise
images, this is a plausibility check of the cerebellum, not a ranking of the models.

## Files

| Files | Content |
| --- | --- |
| `lfc_main_*` | The main models: `summary` (table above), `per_subject` (predicted widths), `pairwise` (paired comparison of absolute errors, Holm over 6 pairs), `agreement` (mean Dice between models and its range over subjects, labels 1-7 and cerebellum). `lfc_main_width.png`: width and error against `L_3`; `lfc_main_overlay.png`: one axial slice per subject, raw image then the labels of each model. |
| `lfc_earlier_bc_patch160_*` | Additional result: our own earlier B and C (48 subjects, patch 160). B: MAE 0.49 mm; C: MAE 0.83 mm. Same file types (overlay not stored). |
| `lfc_per_pipeline_*` | Additional result: the eight per-pipeline models (A, B, C, D trained on MIAL or IRTK only, patch 160; label `MIAL-A` = model A trained on MIAL). MAE 0.58 to 0.90 mm. Pairwise tests were not run (`--no-pairwise`); agreement for the 28 pairs; width figure only. |

Columns of `*_summary.csv`: `n`, `bias_mm`, `mae_mm` (mean absolute error), `pearson_r`,
`worst_abs_error_mm`. Columns of `*_pairwise.csv`: mean difference of absolute errors with
its 95% bootstrap interval (`ci_lo`, `ci_hi`), exact sign-flip p-value, the number of
subjects where the first model has the larger error and where both are equal, and the Holm
adjusted p-value (`p_holm_<number of pairs>`). Predictions and LFC images are not stored in
the repository (size and data licence); they are re-created by the steps in
`scripts/lfc/README.md`.
