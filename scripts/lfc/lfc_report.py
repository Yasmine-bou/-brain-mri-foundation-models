"""Figures and table for the LFC test (run on the laptop).

Input: <lfc_dir>/out copied from the cluster (img__*.npy, pred__*.npz,
       lfc_cerebellum.csv, lfc_agreement.csv) + landmarks.csv (in <lfc_dir>).
Outputs in <lfc_dir>:
  lfc_overlay.png     one axial slice per case: raw image, then each model
  lfc_tcd.png         predicted left-right cerebellum width vs TCD (L_3)
  lfc_tcd_summary.csv bias, mean absolute error and correlation per model
Usage: python lfc_report.py ~/lfc_prepared_local
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

root = Path(sys.argv[1]).expanduser()
out = root / "out"
lm = {r["case"]: r for r in csv.DictReader(open(root / "landmarks.csv"))}
rows = list(csv.DictReader(open(out / "lfc_cerebellum.csv")))
models = sorted({r["model"] for r in rows})
cases = sorted({r["case"] for r in rows}, key=lambda c: float(lm[c]["TCD_mm"]))
short = lambda m: m.replace("xp_", "").replace("_seed0", "")

# ---------------------------------------------------------------- overlays
colors = ["#00000000", "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
          "#911eb4", "#46f0f0"]  # 0 = transparent background; 5 = cerebellum (orange)
cmap = ListedColormap(colors)
fig, ax = plt.subplots(len(models) + 1, len(cases), figsize=(2.1 * len(cases), 2.1 * (len(models) + 1)))
for j, case in enumerate(cases):
    img = np.load(out / f"img__{case}.npy").astype(np.float32)
    preds = {m: np.load(out / f"pred__{case}__{m}.npz")["pred"] for m in models}
    cb = np.mean([np.argwhere(p == 5).mean(0) for p in preds.values() if (p == 5).any()], axis=0)
    z = int(round(cb[0])) if np.isfinite(cb).all() else img.shape[0] // 2
    lo, hi = np.percentile(img[z], [1, 99])
    for i in range(len(models) + 1):
        a = ax[i, j]
        a.imshow(img[z], cmap="gray", vmin=lo, vmax=hi)
        if i > 0:
            a.imshow(preds[models[i - 1]][z], cmap=cmap, vmin=0, vmax=7, alpha=0.55, interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        if i == 0:
            a.set_title(f"{case.replace('lfc-', '#')}\nTCD {float(lm[case]['TCD_mm']):.0f} mm", fontsize=8)
        if j == 0:
            a.set_ylabel("image" if i == 0 else short(models[i - 1]), fontsize=8)
fig.suptitle("LFC: axial slice at the predicted cerebellum centre (orange = cerebellum, label 5)", fontsize=10)
fig.tight_layout()
fig.savefig(root / "lfc_overlay.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- width vs TCD
tcd = np.array([float(lm[c]["TCD_mm"]) for c in cases])
fig, ax = plt.subplots(figsize=(5.2, 5))
lim = [tcd.min() - 4, tcd.max() + 4]
ax.plot(lim, lim, "k--", lw=1, label="y = x")
summary = []
for m in models:
    w = np.array([float(next(r["cerebellum_LR_mm"] for r in rows if r["case"] == c and r["model"] == m))
                  for c in cases])
    ax.plot(tcd, w, "o-", ms=4, lw=0.8, label=short(m))
    ok = np.isfinite(w)
    d = w[ok] - tcd[ok]
    summary.append({"model": short(m), "n": int(ok.sum()), "bias_mm": round(float(d.mean()), 2),
                    "mae_mm": round(float(np.abs(d).mean()), 2),
                    "pearson_r": round(float(np.corrcoef(w[ok], tcd[ok])[0, 1]), 3) if ok.sum() > 2 else ""})
ax.set_xlabel("LFC reference L_3 (interpreted as TCD), mm")
ax.set_ylabel("predicted left-right cerebellum width, mm")
ax.set_xlim(lim); ax.set_ylim(lim); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(root / "lfc_tcd.png", dpi=150)
plt.close(fig)
with open(root / "lfc_tcd_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0]))
    w.writeheader(); w.writerows(summary)
for s in summary:
    print(s)

# ---------------------------------------------------------------- agreement between models
if (out / "lfc_agreement.csv").exists():
    ag = list(csv.DictReader(open(out / "lfc_agreement.csv")))
    print("\nMean Dice between models (labels 1-7) / cerebellum:")
    for a in sorted({(r["model_a"], r["model_b"]) for r in ag}):
        sel = [r for r in ag if (r["model_a"], r["model_b"]) == a]
        m1 = np.mean([float(r["mean_dice_1to7"]) for r in sel])
        m2 = np.nanmean([float(r["dice_cerebellum"]) for r in sel])
        print(f"  {short(a[0])} vs {short(a[1])}: {m1:.3f} / {m2:.3f}")
print("\nwrote: lfc_overlay.png, lfc_tcd.png, lfc_tcd_summary.csv ->", root)
