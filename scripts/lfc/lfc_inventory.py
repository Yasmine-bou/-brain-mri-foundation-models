"""Summary of the LFC cases: geometry, intensity, coarse noise and the 6 landmark lines.

Usage (laptop):
    python lfc_inventory.py ~/LFC_data
Output: ~/LFC_data/lfc_inventory.csv
"""

import csv
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np

root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/LFC_data")
img_dir = os.path.join(root, "lfc_train")
lab_dir = os.path.join(root, "lfc_train_label")
out_csv = os.path.join(root, "lfc_inventory.csv")


def noise_ratio(x, mask):
    """Noise sigma (neighbouring-voxel differences, MAD) divided by the median brain intensity."""
    d = (x[1:, :, :] - x[:-1, :, :])[mask[1:, :, :] & mask[:-1, :, :]]
    if d.size == 0:
        return float("nan")
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    return float(sigma / np.median(x[mask]))


ids = sorted(
    (os.path.basename(p)[:-7] for p in glob.glob(os.path.join(img_dir, "*.nii.gz"))),
    key=int,
)
rows = []
for sid in ids:
    im = nib.load(os.path.join(img_dir, sid + ".nii.gz"))
    x = np.asarray(im.dataobj, dtype=np.float32)
    mask = x > 0
    fg = x[mask]
    row = {
        "id": sid,
        "file_MB": round(
            os.path.getsize(os.path.join(img_dir, sid + ".nii.gz")) / 1e6, 2
        ),
        "shape": "x".join(map(str, x.shape)),
        "spacing": "x".join(f"{z:.2f}" for z in im.header.get_zooms()),
        "orient": "".join(nib.aff2axcodes(im.affine)),
        "frac_nonzero": round(float(mask.mean()), 3),
        "p50": round(float(np.median(fg)), 1) if fg.size else "",
        "p99": round(float(np.percentile(fg, 99)), 1) if fg.size else "",
        "max": round(float(x.max()), 1),
        "noise_ratio": round(noise_ratio(x, mask), 3) if fg.size else "",
    }
    inv = np.linalg.inv(im.affine)
    for k in range(1, 7):
        f = os.path.join(lab_dir, sid, f"L_{k}.mrk.json")
        if not os.path.exists(f):
            continue
        m = json.load(open(f))["markups"][0]
        p = np.array([c["position"] for c in m["controlPoints"]], dtype=float)
        v = p[1] - p[0]
        row[f"L{k}_mm"] = round(float(np.linalg.norm(v)), 1)
        # LPS (Slicer) : x=Left, y=Posterior, z=Superior
        row[f"L{k}_axis"] = (
            "LR"
            if abs(v[0]) == abs(v).max()
            else ("AP" if abs(v[1]) == abs(v).max() else "SI")
        )
        # LPS -> RAS -> voxel : how many points fall inside the image?
        ras = p * np.array([-1, -1, 1])
        vox = (inv @ np.c_[ras, np.ones(len(ras))].T).T[:, :3]
        inside = np.all((vox >= 0) & (vox <= np.array(x.shape) - 1), axis=1).sum()
        row[f"L{k}_inside"] = f"{inside}/{len(p)}"
    rows.append(row)
    print(sid, row["shape"], row.get("L3_mm"), "noise", row["noise_ratio"], flush=True)

cols = list(dict.fromkeys(c for r in rows for c in r))
with open(out_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print("wrote", out_csv, len(rows), "cases")
