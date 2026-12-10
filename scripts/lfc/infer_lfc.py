"""Segment the preprocessed LFC images with trained FeTA models (no ground truth).

For each case and each model (a folder holding a ``best.pt`` checkpoint):
  - sliding-window segmentation with the patch size stored in the checkpoint
    (overlap 0.5);
  - cerebellum volume (label 5) and left-right width of its largest connected
    component, in mm on the 1 mm grid, to compare with the LFC reference ``L_3``;
  - Dice between every pair of models (agreement). There is no Dice against a
    ground truth because LFC has no tissue segmentation.

Which models are scored (environment variables):
  LFC_MODELS      filter on the run names in ``outputs/crosspipeline`` (comma
                  separated substrings). Default ``pretrained,random`` (the
                  per-pipeline B and C runs), ``all`` for every run, ``none`` for
                  none of them.
  LFC_EXTRA_RUNS  extra run folders (space or comma separated), each holding a
                  ``best.pt``, for instance the four main-study models trained on
                  all 48 FeTA training subjects. The folder name is the model name
                  and must contain ``random`` or ``pretrained`` for a frozen-encoder
                  run (models B and C), unless its ``config.json`` has an
                  ``encoder`` entry.
  LFC_OUT         name of the output folder inside ``<lfc_dir>`` (default ``out``).
  LFC_SMOKE       any value: quick CPU test (1 case, 1 model, 64^3 patches).

The architecture is read from the checkpoint:
  - ``"model"`` key: Model A. ``decoder: "resencl"`` in the config means a plain
    encoder with the shared ResEncL decoder, otherwise the classic U-Net;
  - ``"encoder"`` key: Model D (fully fine-tuned SSL3D encoder and decoder);
  - otherwise: a frozen encoder with a trained decoder (Models B and C).

Outputs in ``<lfc_dir>/<LFC_OUT>``: ``lfc_cerebellum.csv``, ``lfc_agreement.csv``,
``img__<case>.npy`` and ``pred__<case>__<model>.npz``.

    apptainer exec --nv --bind $HOME:$HOME ~/containers/ssl3d-seg.sif \\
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
from src.training.inference import predict_segmentation  # noqa: E402

try:  # module names of this branch
    from src.models.finetune_encoder_decoder import FinetuneEncoderDecoder  # noqa: E402
    from src.models.frozen_encoder_decoder import (  # noqa: E402
        DEFAULT_CHECKPOINT,
        FrozenEncoderDecoder,
    )
except ImportError:  # module names of the model-a-shared-decoder branch (same classes)
    from src.models.finetuned_resencl import FinetuneEncoderDecoder  # noqa: E402
    from src.models.frozen_resencl import (  # noqa: E402
        DEFAULT_CHECKPOINT,
        FrozenEncoderDecoder,
    )

CEREBELLUM = 5  # FeTA label 5 = cerebellum
LEFT_RIGHT_AXIS = 2  # nnU-Net arrays are (S, A, R) after RAS reorientation


def parse_environment() -> tuple[Path, bool, Path, list[Path]]:
    """Return the LFC folder, the smoke-test flag, the output folder and the runs."""
    lfc = Path(sys.argv[1]).expanduser()
    smoke = bool(os.environ.get("LFC_SMOKE"))
    out = lfc / ("out_smoke" if smoke else os.environ.get("LFC_OUT", "out"))
    out.mkdir(exist_ok=True)

    runs = sorted(
        p
        for p in (ROOT / "outputs/crosspipeline").glob("xp_*_seed0")
        if (p / "best.pt").exists()
    )
    selection = os.environ.get("LFC_MODELS", "pretrained,random")
    if selection == "none":
        runs = []
    elif selection != "all":
        runs = [r for r in runs if any(k in r.name for k in selection.split(","))]
    for extra in os.environ.get("LFC_EXTRA_RUNS", "").replace(",", " ").split():
        extra_path = Path(extra).expanduser()
        if not (extra_path / "best.pt").exists():
            sys.exit(f"LFC_EXTRA_RUNS: no best.pt in {extra_path}")
        runs.append(extra_path)
    if smoke:
        runs = runs[:1]
    if not runs:
        sys.exit("No model selected: check LFC_MODELS and LFC_EXTRA_RUNS.")
    return lfc, smoke, out, runs


def build_plain_resencl(config: dict) -> torch.nn.Module:
    """Model A with the shared ResEncL decoder (team's class when it is available)."""
    try:
        from src.models.plain_encoder_resencl_decoder import PlainEncoderResEncLDecoder
    except ImportError:
        from scripts.lfc.model_a_resencl import PlainEncoderResEncLDecoder
    return PlainEncoderResEncLDecoder(
        NUM_CLASSES, config["convs_per_level"], decoder_seed=config["seed"]
    )


def load(run: Path, smoke: bool, device: str):
    """Rebuild the model of ``run`` from its checkpoint; return it with its patch size."""
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    config = state.get("config", {})
    if "model" in state:  # Model A
        if config.get("decoder", "classic") == "resencl":
            model = build_plain_resencl(config)
        else:
            model = build_model(config)
        model.load_state_dict(
            state["model"]
        )  # strict: fails if the architecture differs
        patch = config["patch_size"]
    elif "encoder" in state:  # Model D
        model = FinetuneEncoderDecoder(DEFAULT_CHECKPOINT, NUM_CLASSES, decoder_seed=0)
        model.encoder.load_state_dict(state["encoder"])
        model.load_decoder_state_dict(state["decoder"])
        patch = config["patch_size"]
    else:  # Models B and C
        encoder = config.get("encoder") or (
            "pretrained" if "pretrained" in run.name else "random"
        )
        model = FrozenEncoderDecoder(
            encoder, DEFAULT_CHECKPOINT, NUM_CLASSES, decoder_seed=0
        )
        model.load_decoder_state_dict(state["decoder"])
        patch = config.get("patch_size", 160)
    if smoke:
        patch = 64
    return model.to(device).eval(), (patch,) * 3


def dice(a: np.ndarray, b: np.ndarray, label: int) -> float:
    """Dice of one label between two segmentations (NaN if the label is absent in both)."""
    x, y = a == label, b == label
    total = x.sum() + y.sum()
    return float("nan") if total == 0 else float(2 * (x & y).sum() / total)


def cerebellum_stats(pred: np.ndarray) -> tuple[float, float]:
    """Cerebellum volume (mL) and left-right width (mm) of its largest component."""
    mask = pred == CEREBELLUM
    if not mask.any():
        return 0.0, float("nan")
    components, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, components, range(1, n + 1))
    largest = components == (1 + int(np.argmax(sizes)))
    other_axes = tuple(a for a in range(3) if a != LEFT_RIGHT_AXIS)
    extent = np.where(largest.any(axis=other_axes))[0]
    return float(mask.sum()) / 1000.0, float(extent.max() - extent.min() + 1)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    lfc, smoke, out, runs = parse_environment()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("models:", [r.name for r in runs], "| device", device)

    images = {p.stem: np.load(p) for p in sorted((lfc / "pre").glob("*.npy"))}
    if smoke:
        images = dict(list(images.items())[:1])
    preds: dict[str, dict[str, np.ndarray]] = {case: {} for case in images}
    rows = []
    for run in runs:
        model, patch = load(run, smoke, device)
        for case, img in images.items():
            pred = predict_segmentation(
                model, torch.from_numpy(img), patch, NUM_CLASSES, 0.5, device, True
            )
            preds[case][run.name] = pred
            np.savez_compressed(
                out / f"pred__{case}__{run.name}.npz", pred=pred.astype(np.int8)
            )
            volume, width = cerebellum_stats(pred)
            rows.append(
                {
                    "case": case,
                    "model": run.name,
                    "cerebellum_ml": round(volume, 2),
                    "cerebellum_LR_mm": width,
                }
            )
            print(
                case,
                run.name,
                f"cerebellum {volume:.1f} mL, LR width {width:.0f} mm",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
    for case, img in images.items():
        np.save(out / f"img__{case}.npy", img[0].astype(np.float16))
    write_csv(out / "lfc_cerebellum.csv", rows)

    agreement = []
    names = [r.name for r in runs]
    for case in images:
        for i, name_a in enumerate(names):
            for name_b in names[i + 1 :]:
                scores = [
                    dice(preds[case][name_a], preds[case][name_b], k)
                    for k in range(1, NUM_CLASSES)
                ]
                agreement.append(
                    {
                        "case": case,
                        "model_a": name_a,
                        "model_b": name_b,
                        "mean_dice_1to7": round(float(np.nanmean(scores)), 4),
                        "dice_cerebellum": round(scores[CEREBELLUM - 1], 4),
                    }
                )
    if agreement:
        write_csv(out / "lfc_agreement.csv", agreement)
    print("ok ->", out)


if __name__ == "__main__":
    main()
