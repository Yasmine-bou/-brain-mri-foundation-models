# External-cohort check on LFC

The models trained on FeTA are applied to fetal brain MRI from another cohort, the public
**LFC** dataset (Hugging Face `haifan-gong/LFC`, folder `lfc_train`; Gong et al.,
*Fetal Cerebellum Landmark Detection Based on 3D MRI*, IEEE JBHI 2025), to see whether
their segmentations look plausible on images they were never trained on.

## What this does, and what it does not

LFC has **no tissue segmentation**, so there is no Dice and no other score. Nothing is
measured here: for one case, each model segments the image, and the segmentations are
exported as NIfTI files to be looked at by eye (ITK-SNAP, 3D Slicer) and judged by a
person. The landmark files that come with LFC are not used. A visual check on a single
case says whether a segmentation looks right on that case; it does not rank the models.

The LFC images are not stored in this repository.

## Models

The four main models, `feta/{A,B,C,D}_full`, are the final checkpoints produced by the
project team, trained on all 48 FeTA training subjects with patch size 128. They are used
exactly as received (`best.pt`, never retrained or modified); `infer_lfc.py` reads the
architecture and the patch size from each checkpoint.

| Model | Description |
| --- | --- |
| A | plain U-Net encoder with the shared ResEncL decoder |
| B | frozen random ResEncL encoder + trained decoder |
| C | frozen SSL3D-pretrained encoder + trained decoder |
| D | SSL3D encoder fully fine-tuned, with its decoder |

All have one seed (0).

## Steps

| Step | Script | Where | Output |
| --- | --- | --- | --- |
| 1. Put the chosen case in RAS orientation | `lfc_prepare.py` | laptop | `~/LFC_data/prepared/`, `lfc_prepared.tar.gz` |
| 2. Preprocess with the FeTA nnU-Net plans (1 mm, z-score) | `preprocess_lfc.py` | cluster, container | `pre/lfc-<id>.npy` |
| 3. Segment with the chosen models | `infer_lfc.py`, `infer_lfc.sbatch` | cluster, 1 GPU | `img__<case>.npy`, `pred__<case>__<model>.npz` |
| 4. Export as NIfTI | `export_nifti.py` | anywhere (numpy only) | `<case>_image.nii.gz`, `<case>_seg_<model>.nii.gz` |

Step 1 needs `nibabel` and `numpy`. Steps 2 and 3 run in the Apptainer container used for
training (see `REPRODUCIBILITY_GUIDE.md`), from the repository root:

```bash
# 1. On the laptop; 523 is the LFC case number. The folder ~/LFC_data/lfc_train holds the
#    LFC images; unpack lfc_prepared.tar.gz on the cluster as ~/lfc_prepared.
python scripts/lfc/lfc_prepare.py ~/LFC_data 523

# 2. Preprocessing
apptainer exec --bind $HOME:$HOME ~/containers/ssl3d-seg.sif \
    python scripts/lfc/preprocess_lfc.py ~/lfc_prepared

# 3. Segmentation with the four main models. Copy the four checkpoint folders
#    (best.pt and config.json each) to outputs/final_main/ under these names:
#    final_A_full, final_B_random_full, final_C_pretrained_full, final_D_full
LFC_MODELS=none LFC_OUT=out_final \
LFC_EXTRA_RUNS="$PWD/outputs/final_main/final_A_full \
                $PWD/outputs/final_main/final_B_random_full \
                $PWD/outputs/final_main/final_C_pretrained_full \
                $PWD/outputs/final_main/final_D_full" \
sbatch --export=ALL scripts/lfc/infer_lfc.sbatch

# 4. After copying ~/lfc_prepared/out_final back to the laptop
python scripts/lfc/export_nifti.py ~/lfc_prepared_local --out out_final --case lfc-523 \
    --out-dir ~/lfc-523_nifti \
    --labels final_A_full=A final_B_random_full=B \
             final_C_pretrained_full=C final_D_full=D
```

Without the variables of step 3, `infer_lfc.sbatch` runs the per-pipeline B and C runs of
`outputs/crosspipeline` (`LFC_MODELS=all` adds A and D). `infer_lfc.py` documents every
variable. A model folder name must contain `random` or `pretrained` for a frozen-encoder
run, unless its `config.json` has an `encoder` entry.

## Reading the NIfTI files

All files of a case share one grid: 1 mm isotropic, RAS+ (x right, y anterior, z
superior), arbitrary origin. The image is the one the networks saw (resampled from 0.6 mm
to 1 mm, cropped to the non-zero region, z-score normalised, so intensities are around
-3 to +3), not the original LFC file. Labels follow the FeTA convention: 0 background,
1 external CSF, 2 grey matter, 3 white matter, 4 ventricles, 5 cerebellum, 6 deep grey
matter, 7 brainstem.

## Models A and D after merging `model-a-shared-decoder`

`infer_lfc.py` works with the module names of this branch and, through a fallback, with
those of `model-a-shared-decoder` (`frozen_resencl`, `finetuned_resencl`, same classes).
The main Model A (`decoder: "resencl"` in its config) is rebuilt with the team's
`PlainEncoderResEncLDecoder` when it exists and otherwise with the copy in
`model_a_resencl.py`. Only the module names of this branch were run on the cluster.
