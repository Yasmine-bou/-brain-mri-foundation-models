"""Preprocess LFC images with exactly the FeTA nnU-Net plans (1 mm, z-score).

Input:  <lfc_dir>/images/lfc-<id>_0000.nii.gz (already in RAS orientation)
Output: <lfc_dir>/pre/lfc-<id>.npy (1, Z, Y, X) float32 and lfc-<id>.pkl (properties)

A dummy all-zero segmentation is passed to the preprocessing; as for FeTA, the
normalization mask comes from the non-zero image region, so only the image decides.

Run inside the container, from ~/brain-mri:
    apptainer exec --bind $HOME:$HOME ~/containers/ssl3d-seg.sif \
        python scripts/lfc/preprocess_lfc.py ~/lfc_prepared
"""

import json
import pickle
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from nnunetv2.preprocessing.preprocessors.default_preprocessor import (
    DefaultPreprocessor,
)
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

lfc = Path(sys.argv[1]).expanduser()
feta = Path.home() / "nnunet/nnUNet_preprocessed/Dataset101_FeTA"
plans_path = feta / "ptPlans__SSL3D_FeTA____Spacing__1.00_1.00_1.00___Norm__Z.json"
plans = PlansManager(str(plans_path))
config = plans.get_configuration("3d_fullres")
dataset_json = json.load(open(feta / "dataset.json"))
print(
    "target spacing:",
    config.spacing,
    "| normalization:",
    config.normalization_schemes,
    "| mask:",
    config.use_mask_for_norm,
)

out = lfc / "pre"
out.mkdir(exist_ok=True)
pre = DefaultPreprocessor(verbose=False)

for f in sorted((lfc / "images").glob("*_0000.nii.gz")):
    case = f.name.replace("_0000.nii.gz", "")
    im = nib.load(str(f))
    with tempfile.TemporaryDirectory() as tmp:
        seg = Path(tmp) / "seg.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros(im.shape, np.uint8), im.affine), str(seg))
        data, seg_arr, props = pre.run_case(
            [str(f)], str(seg), plans, config, dataset_json
        )
    np.save(out / f"{case}.npy", data.astype(np.float32))
    pickle.dump(props, open(out / f"{case}.pkl", "wb"))
    nz = float((data != 0).mean())
    print(
        f"{case}: {im.shape} -> {data.shape}  min {data.min():.2f} max {data.max():.2f} "
        f"frac!=0 {nz:.2f}",
        flush=True,
    )
print("ok ->", out)
