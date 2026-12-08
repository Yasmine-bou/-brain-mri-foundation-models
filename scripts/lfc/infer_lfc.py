"""Inference of models A, B, C on preprocessed LFC images (no ground truth).

For each case and each best.pt checkpoint found in outputs/crosspipeline/xp_*:
  - sliding-window segmentation (patch 160, overlap 0.5);
  - cerebellum volume (label 5) and left-right width of its largest connected
    component (in mm, 1 mm voxels), to compare with the LFC TCD (landmarks.csv);
  - Dice between models (agreement); there is no Dice against ground truth.

Outputs in <lfc_dir>/out: lfc_cerebellum.csv, lfc_agreement.csv, pred__<case>__<model>.npz

    apptainer exec --nv --bind $HOME:$HOME ~/containers/ssl3d-seg.sif \
        python scripts/lfc/infer_lfc.py ~/lfc_prepared
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.training.train_unet import NUM_CLASSES, build_model  # noqa: E402
from src.models.frozen_encoder_decoder import DEFAULT_CHECKPOINT, FrozenEncoderDecoder  # noqa: E402
from src.training.inference import predict_segmentation  # noqa: E402

CEREBELLUM = 5  # FeTA label 5 = cerebellum
lfc = Path(sys.argv[1]).expanduser()
SMOKE = bool(os.environ.get("LFC_SMOKE"))  # quick CPU test: 1 case, 1 model, small patch
out = lfc / ("out_smoke" if SMOKE else "out")
out.mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

runs = sorted(p for p in (ROOT / "outputs/crosspipeline").glob("xp_*_seed0") if (p / "best.pt").exists())
# LFC_MODELS: filter on the run name (default: B and C only; "all" adds A,
# to be used only once the A trainings have finished).
_sel = os.environ.get("LFC_MODELS", "pretrained,random")
if _sel != "all":
    runs = [r for r in runs if any(k in r.name for k in _sel.split(","))]
if SMOKE:
    runs = runs[:1]
print("models:", [r.name for r in runs], "| device", device)


def load(run: Path):
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    if "_unet_" in run.name:
        model = build_model(state["config"])
        model.load_state_dict(state["model"])
        patch = state["config"]["patch_size"]
    else:
        enc = "pretrained" if "_pretrained_" in run.name else "random"
        model = FrozenEncoderDecoder(enc, DEFAULT_CHECKPOINT, NUM_CLASSES, decoder_seed=0)
        model.load_decoder_state_dict(state["decoder"])
        patch = 160
    if SMOKE:
        patch = 64
    return model.to(device).eval(), (patch,) * 3


def dice(a, b, k):
    x, y = a == k, b == k
    s = x.sum() + y.sum()
    return float("nan") if s == 0 else float(2 * (x & y).sum() / s)


def cerebellum_stats(pred):
    m = pred == CEREBELLUM
    if not m.any():
        return 0.0, float("nan")
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    big = lab == (1 + int(np.argmax(sizes)))
    lr = np.where(big.any(axis=(0, 1)))[0]  # axes nnU-Net = (S, A, R) -> gauche-droite = axe 2
    return float(m.sum()) / 1000.0, float(lr.max() - lr.min() + 1)


images = {p.stem: np.load(p) for p in sorted((lfc / "pre").glob("*.npy"))}
if SMOKE:
    images = dict(list(images.items())[:1])
preds = {c: {} for c in images}
rows = []
for run in runs:
    model, patch = load(run)
    for case, img in images.items():
        pred = predict_segmentation(model, torch.from_numpy(img), patch, NUM_CLASSES, 0.5, device, True)
        preds[case][run.name] = pred
        np.savez_compressed(out / f"pred__{case}__{run.name}.npz", pred=pred.astype(np.int8))
        vol, width = cerebellum_stats(pred)
        rows.append({"case": case, "model": run.name, "cerebellum_ml": round(vol, 2),
                     "cerebellum_LR_mm": width})
        print(case, run.name, f"cerebellum {vol:.1f} mL, LR width {width:.0f} mm", flush=True)
    del model
    torch.cuda.empty_cache()
for case, img in images.items():
    np.save(out / f"img__{case}.npy", img[0].astype(np.float16))

with open(out / "lfc_cerebellum.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

agree = []
names = [r.name for r in runs]
for case in images:
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ds = [dice(preds[case][a], preds[case][b], k) for k in range(1, NUM_CLASSES)]
            agree.append({"case": case, "model_a": a, "model_b": b,
                          "mean_dice_1to7": round(float(np.nanmean(ds)), 4),
                          "dice_cerebellum": round(ds[CEREBELLUM - 1], 4)})
if agree:
    with open(out / "lfc_agreement.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agree[0]))
        w.writeheader()
        w.writerows(agree)
print("ok ->", out)
