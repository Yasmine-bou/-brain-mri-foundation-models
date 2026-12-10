"""Prepare LFC cases for the nnU-Net/FeTA preprocessing.

Puts each chosen image in RAS orientation (as in FeTA), float32, named
lfc-<id>_0000.nii.gz. The landmark files of LFC are not used.

Usage (laptop):
    python lfc_prepare.py ~/LFC_data 523
Output: ~/LFC_data/prepared/images/ and ~/LFC_data/lfc_prepared.tar.gz
"""

import os
import sys
import tarfile

import nibabel as nib
import numpy as np

root = os.path.expanduser(sys.argv[1])
ids = sys.argv[2:]
out = os.path.join(root, "prepared")
os.makedirs(os.path.join(out, "images"), exist_ok=True)

for sid in ids:
    img = nib.load(os.path.join(root, "lfc_train", sid + ".nii.gz"))
    canon = nib.as_closest_canonical(img)  # -> RAS
    data = np.asarray(canon.dataobj, dtype=np.float32)
    new = nib.Nifti1Image(data, canon.affine)
    new.set_sform(canon.affine, code=1)
    new.set_qform(canon.affine, code=1)
    name = f"lfc-{sid}_0000.nii.gz"
    nib.save(new, os.path.join(out, "images", name))

    print(
        f"lfc-{sid}: {''.join(nib.aff2axcodes(img.affine))} -> "
        f"{''.join(nib.aff2axcodes(new.affine))}, shape {data.shape}, "
        f"spacing {new.header.get_zooms()} mm",
        flush=True,
    )

tar_path = os.path.join(root, "lfc_prepared.tar.gz")
with tarfile.open(tar_path, "w:gz") as tar:
    tar.add(out, arcname="lfc_prepared")
print("wrote", tar_path, round(os.path.getsize(tar_path) / 1e6, 1), "MB")
