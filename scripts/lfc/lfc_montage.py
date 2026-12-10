"""Control montage: 3 slices per case, centred on the middle of the L_3 line (assumed TCD).

Usage (laptop):
    python lfc_montage.py ~/LFC_data 25 199 253 364 523 723 958 1040
Output: ~/LFC_data/lfc_montage.png
Red dots = L_3 endpoints (converted from Slicer LPS to voxels).
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

root = os.path.expanduser(sys.argv[1])
ids = sys.argv[2:]
fig, axes = plt.subplots(len(ids), 3, figsize=(9, 3 * len(ids)))
axes = np.atleast_2d(axes)

for r, sid in enumerate(ids):
    im = nib.load(os.path.join(root, "lfc_train", sid + ".nii.gz"))
    x = np.asarray(im.dataobj, dtype=np.float32)
    m = json.load(open(os.path.join(root, "lfc_train_label", sid, "L_3.mrk.json")))[
        "markups"
    ][0]
    p = np.array([c["position"] for c in m["controlPoints"]], dtype=float)
    ras = p * np.array([-1, -1, 1])  # LPS -> RAS
    vox = (np.linalg.inv(im.affine) @ np.c_[ras, np.ones(len(ras))].T).T[:, :3]
    c = np.round(vox.mean(axis=0)).astype(int).clip(0, np.array(x.shape) - 1)
    vmax = np.percentile(x[x > 0], 99.5)
    slices = [
        (x[c[0], :, :], (1, 2), "slice i=%d" % c[0]),
        (x[:, c[1], :], (0, 2), "slice j=%d" % c[1]),
        (x[:, :, c[2]], (0, 1), "slice k=%d" % c[2]),
    ]
    for col, (sl, (a, b), title) in enumerate(slices):
        ax = axes[r, col]
        ax.imshow(sl.T, cmap="gray", vmin=0, vmax=vmax, origin="lower")
        ax.scatter(vox[:, a], vox[:, b], c="red", s=14)
        ax.set_title(f"{sid} - {title}", fontsize=8)
        ax.axis("off")

plt.tight_layout()
out = os.path.join(root, "lfc_montage.png")
plt.savefig(out, dpi=80)
print("wrote", out)
