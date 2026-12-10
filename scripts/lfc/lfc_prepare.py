"""Prepare LFC cases for the nnU-Net/FeTA preprocessing.

- puts each image in RAS orientation (as in FeTA), float32, named lfc-<id>_0000.nii.gz
- extracts the landmark line lengths (L_3 = assumed TCD, L_5, L_6) into landmarks.csv

Usage (laptop):
    python lfc_prepare.py ~/LFC_data 25 199 253 364 523 723 958 1040
Output: ~/LFC_data/prepared/ (images/ + landmarks.csv) and ~/LFC_data/lfc_prepared.tar.gz
"""

import csv
import json
import os
import sys
import tarfile

import nibabel as nib
import numpy as np

root = os.path.expanduser(sys.argv[1])
ids = sys.argv[2:]
out = os.path.join(root, "prepared")
os.makedirs(os.path.join(out, "images"), exist_ok=True)

rows = []
for sid in ids:
    img = nib.load(os.path.join(root, "lfc_train", sid + ".nii.gz"))
    canon = nib.as_closest_canonical(img)  # -> RAS
    data = np.asarray(canon.dataobj, dtype=np.float32)
    new = nib.Nifti1Image(data, canon.affine)
    new.set_sform(canon.affine, code=1)
    new.set_qform(canon.affine, code=1)
    name = f"lfc-{sid}_0000.nii.gz"
    nib.save(new, os.path.join(out, "images", name))

    row = {
        "case": f"lfc-{sid}",
        "orig_id": sid,
        "orig_orient": "".join(nib.aff2axcodes(img.affine)),
        "new_orient": "".join(nib.aff2axcodes(new.affine)),
        "shape": "x".join(map(str, data.shape)),
        "spacing_mm": "x".join(f"{z:.2f}" for z in new.header.get_zooms()),
    }
    for k, label in ((3, "TCD"), (5, "L5"), (6, "L6")):
        m = json.load(
            open(os.path.join(root, "lfc_train_label", sid, f"L_{k}.mrk.json"))
        )["markups"][0]
        p = np.array([c["position"] for c in m["controlPoints"]], dtype=float)
        row[f"{label}_mm"] = round(float(np.linalg.norm(p[1] - p[0])), 2)
    rows.append(row)
    print(row, flush=True)

with open(os.path.join(out, "landmarks.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

tar_path = os.path.join(root, "lfc_prepared.tar.gz")
with tarfile.open(tar_path, "w:gz") as tar:
    tar.add(out, arcname="lfc_prepared")
print("wrote", tar_path, round(os.path.getsize(tar_path) / 1e6, 1), "MB")
