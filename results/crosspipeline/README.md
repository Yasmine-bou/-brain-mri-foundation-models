# FeTA cross-pipeline results (Models A, B, C, D)

FeTA volumes were reconstructed with two pipelines, MIAL and IRTK. Each model is trained
on one pipeline only (24 training and 8 validation volumes, patch 160, seed 0) and scored
once on the 8 test volumes of each pipeline: **in-domain** when the training and test
pipelines are the same, **out-of-domain** otherwise. Score = mean Dice over labels 1-7 of a
test volume. The training and scoring commands are in `scripts/training/*_crosspipeline.*`
(A: `train_unet_crosspipeline`, B and C: `train_frozen_decoder_crosspipeline`, D:
`train_finetune_crosspipeline`). The statistics are produced by
`scripts/analysis/crosspipeline_stats.py` from `per_volume_dice.csv`:

```bash
python scripts/analysis/crosspipeline_stats.py collect --runs-dir outputs/crosspipeline \
    --out results/crosspipeline/per_volume_dice.csv      # from the run folders (cluster)
python scripts/analysis/crosspipeline_stats.py stats \
    --per-volume results/crosspipeline/per_volume_dice.csv --out-dir results/crosspipeline
```

## Mean test Dice (`test_dice_summary_all_models.csv`)

| Trained on | Model | Test MIAL | Test IRTK |
| --- | --- | --- | --- |
| MIAL | A | 0.787 | 0.757 |
| MIAL | B | 0.765 | 0.733 |
| MIAL | C | 0.769 | 0.763 |
| MIAL | D | 0.785 | 0.776 |
| IRTK | A | 0.590 | 0.876 |
| IRTK | B | 0.567 | 0.859 |
| IRTK | C | 0.590 | 0.858 |
| IRTK | D | 0.598 | 0.872 |

A = U-Net from scratch, B = frozen random encoder, C = frozen pretrained SSL3D encoder,
D = fully fine-tuned SSL3D encoder. The diagonal cells (trained and tested on the same
pipeline) are in-domain; the others are out-of-domain.

## Files

| File | Content | Holm adjustment |
| --- | --- | --- |
| `per_volume_dice.csv` | Input of all statistics: model, trained_on, tested_on, case_id, mean_dice (128 rows) | |
| `crosspipeline_per_volume.csv`, `A_per_volume.csv`, `D_per_volume.csv` | Per-volume scores of B and C (columns: trained on, encoder), A and D (`<model>_<trained on>_on_<tested on>`) | |
| `crosspipeline_gap_stats.csv`, `A_gap_stats.csv`, `D_gap_stats.csv` | Loss caused by the pipeline change: in-domain minus out-of-domain Dice on the same test volumes, with 95% bootstrap interval, exact sign-flip p and the number of volumes with a positive loss | over the 4 tests of B and C; over the 2 tests of A and of D |
| `crosspipeline_pretraining_stats.csv` | C minus B (pretrained minus random encoder), in-domain and out-of-domain | over 4 |
| `crosspipeline_gap_shrinkage_stats.csv` | Does pretraining reduce the loss? (loss of B minus loss of C, per volume) | none (2 tests) |
| `A_vs_BC_stats.csv` | A minus C and A minus B | over the 4 tests of each |
| `D_vs_ABC_stats.csv` | D minus C, B and A | over the 4 tests of each |

All tests are paired by test volume. With 8 volumes the percentile bootstrap interval is
optimistic, so the exact sign-flip p-value is the more reliable; with 8 volumes its
smallest possible value is 0.0078.
These tests reflect which test volumes were drawn, not the variability due to training
(one seed per model).
