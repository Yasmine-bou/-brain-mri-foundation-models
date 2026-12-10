# External-cohort test on LFC

This folder holds the scripts of the external-cohort test: the models trained on FeTA
are applied to fetal brain MRI from another cohort, the public **LFC** dataset
(Hugging Face `haifan-gong/LFC`, folder `lfc_train`; Gong et al., *Fetal Cerebellum
Landmark Detection Based on 3D MRI*, IEEE JBHI 2025). Results are in
[`results/lfc`](../../results/lfc/README.md).

## What the test measures, and what it does not

LFC has no tissue segmentation, so there is **no Dice**. LFC provides landmark lines. We
use `L_3` as the reference for the **transcerebellar diameter (TCD)**: its endpoints fall
on the lateral edges of the cerebellum and its length grows with age. The dataset card
does not say which of the six landmark files is the TCD, so this is an inference, to be
confirmed in the paper. For each subject we compare:

- the **left-right width of the predicted cerebellum** (label 5, largest connected
  component, measured on the 1 mm grid, so widths are integer millimetres) with `L_3`:
  bias, mean absolute error, Pearson correlation, worst error;
- the models with each other (Dice between their predictions) and by eye (overlays).

This validates the cerebellum only; the other tissues are judged visually. A correct
width does not imply a good volume overlap. The reference was placed on the original
0.6 mm images, while our measurement uses 1 mm voxels.

## Data and subject selection

LFC has 120 cases. We kept **8** (numbers 25, 199, 253, 364, 523, 723, 958, 1040) that
fall in the gestational-age range shared with FeTA (24-35 weeks). The age is not given in
the files; the case numbers are ordered by age and the 120 cases form 15 groups of 8, so
we took one case from each of the 8 groups in that range: the one with the lowest noise
ratio (standard deviation of neighbouring-voxel differences, robust estimator, divided by
the median brain intensity; `lfc_inventory.py`). Their `L_3` ranges from 26.7 to 48.2 mm.
**This selection favours low-noise images**, so the test is more favourable than a random
draw. The LFC images are not stored in this repository.

## Models

| Set | Training data | Models | Patch |
| --- | --- | --- | --- |
| Main models (final checkpoints received from the project team, `feta/{A,B,C,D}_full`) | all 48 FeTA training subjects | A, B, C, D | 128 |
| Earlier B and C (`random_n48_seed0`, `pretrained_n48_seed0`) | 48 FeTA training subjects | B, C | 160 |
| Per-pipeline models (`outputs/crosspipeline/xp_<mial\|irtk>_<model>_seed0`) | 24 subjects of one reconstruction pipeline | A, B, C, D, each trained twice | 160 |

A = plain U-Net encoder (for the main models, with the shared ResEncL decoder), B = frozen
random ResEncL encoder + trained decoder, C = frozen SSL3D-pretrained encoder + trained
decoder, D = fully fine-tuned SSL3D encoder + decoder. All have one seed (0). The main
models are the checkpoints produced by the project team and are used here exactly as
received (`best.pt`, never retrained or modified). `infer_lfc.py` reads the architecture and
the patch size from each checkpoint.

## Steps

| Step | Script | Where | Output |
| --- | --- | --- | --- |
| 1. Inventory, montage (optional): noise ratio and landmark lengths of every case; montage to check `L_3` | `lfc_inventory.py`, `lfc_montage.py` | laptop | `lfc_inventory.csv`, `lfc_montage.png` |
| 2. Prepare the chosen cases: RAS orientation, `landmarks.csv` (`TCD_mm` = `L_3`, plus `L5`, `L6`) | `python lfc_prepare.py ~/LFC_data 25 199 253 364 523 723 958 1040` | laptop | `~/LFC_data/prepared/`, `lfc_prepared.tar.gz` |
| 3. Preprocess with the FeTA nnU-Net plans (1 mm, z-score) | `preprocess_lfc.py` | cluster, container | `pre/lfc-<id>.npy` |
| 4. Segment with the chosen models | `infer_lfc.py`, `infer_lfc.sbatch` | cluster, 1 GPU | `lfc_cerebellum.csv`, `lfc_agreement.csv`, predictions |
| 5. Statistics | `lfc_stats.py` | laptop | `*_summary.csv`, `*_per_subject.csv`, `*_pairwise.csv`, `*_agreement.csv` |
| 6. Figures | `lfc_report.py` | laptop | `*_width.png`, `*_overlay.png` |

Steps 1-2 and 5-6 run on a laptop with `nibabel`, `numpy`, `pandas` and `matplotlib`. Steps
3-4 run in the Apptainer container used for training (see `REPRODUCIBILITY_GUIDE.md`), from
the repository root:

```bash
# 3. Preprocessing (the folder lfc_prepared/ comes from step 2, unpacked on the cluster)
apptainer exec --bind $HOME:$HOME ~/containers/ssl3d-seg.sif \
    python scripts/lfc/preprocess_lfc.py ~/lfc_prepared

# 4. Segmentation with the four main models. Copy the four checkpoint folders
#    (best.pt and config.json each) to outputs/final_main/ under these names:
#    final_A_full, final_B_random_full, final_C_pretrained_full, final_D_full
LFC_MODELS=none LFC_OUT=out_final \
LFC_EXTRA_RUNS="$PWD/outputs/final_main/final_A_full \
                $PWD/outputs/final_main/final_B_random_full \
                $PWD/outputs/final_main/final_C_pretrained_full \
                $PWD/outputs/final_main/final_D_full" \
sbatch --export=ALL scripts/lfc/infer_lfc.sbatch
```

Without these variables, `infer_lfc.sbatch` scores the per-pipeline B and C runs of
`outputs/crosspipeline` (`LFC_MODELS=all` adds A and D). `infer_lfc.py` documents every
variable. A model folder name must contain `random` or `pretrained` for a frozen-encoder
run, unless its `config.json` has an `encoder` entry. Copy `<lfc_dir>/out_final` back to the
laptop, then:

```bash
python scripts/lfc/lfc_stats.py ~/lfc_prepared_local --out out_final \
    --labels final_A_full=A final_B_random_full=B \
            final_C_pretrained_full=C final_D_full=D \
    --out-dir results/lfc --prefix lfc_main
python scripts/lfc/lfc_report.py ~/lfc_prepared_local --out out_final \
    --labels final_A_full=A final_B_random_full=B \
            final_C_pretrained_full=C final_D_full=D \
    --out-dir results/lfc --prefix lfc_main
```

(`--labels` lists the model folder names given in `LFC_EXTRA_RUNS`, each with its short
name; it also sets the order of the tables and figures.)

## Statistics

Per model and subject, the width error is `predicted width - L_3`. Models are compared on
the **absolute error**, paired by subject: mean difference, 95% percentile bootstrap
interval (10,000 resamples of the 8 subjects), exact two-sided sign-flip test (all 2^8
sign patterns) and Holm adjustment over all pairs. With 8 subjects and integer-millimetre
widths, many subjects have the same error in both models (the table counts them), and the
bootstrap interval is optimistic, so the exact test is the more reliable. These tests
only reflect which 8 subjects were drawn; they say nothing about the variability due to
training (one seed per model).

## Models A and D after merging `model-a-shared-decoder`

`infer_lfc.py` works with the module names of this branch and, through a fallback, with
those of `model-a-shared-decoder` (`frozen_resencl`, `finetuned_resencl`, same classes).
The main Model A (`decoder: "resencl"` in its config) is rebuilt with the team's
`PlainEncoderResEncLDecoder` when it exists and otherwise with the copy in
`model_a_resencl.py`. Only the module names of this branch were run on the cluster.
