"""Evaluate Model A or a historical Classic U-Net checkpoint on full volumes.

Loads ``best.pt`` of a run created by ``scripts/training/train_unet.py``,
predicts every volume of the chosen split with a sliding window, and
computes Dice, HD95, VS and ASSD per tissue class in the preprocessed space.

Run from the repository root, inside the nnSSL container on a GPU node:
    python -m scripts.training.evaluate_unet --run-dir outputs/reproduction/A --split test

Outputs (in the run directory):
    eval_<split>_cases.csv     one row per volume: Dice and HD95 per class
    eval_<split>_summary.json  mean and std over volumes, per class and overall
    predictions_<split>/       with --save-predictions: one <case_id>.npz per volume,
                               the predicted label map (array "prediction", int8,
                               same shape as the preprocessed volume)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.training.train_unet import FOREGROUND_LABELS, NUM_CLASSES, build_model
from src.datasets.ssl3d_dataset import SSL3DDataset, ssl3d_spacing
from src.metrics.segmentation_metrics import summarize_metrics
from src.training.inference import evaluate_prediction
from src.training.inference_benchmark import save_timings, timed_prediction


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the checkpoint, evaluation split and optional inference overrides."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument(
        "--out-dir",
        type=Path,
        help="Write to a new directory instead of the training run.",
    )
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Record warmed inference times in --out-dir.",
    )
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--checkpoint-name", default="best.pt")
    p.add_argument(
        "--preprocessed-root",
        type=Path,
        default=None,
        help="Override the data location stored in the run config.",
    )
    p.add_argument(
        "--overlap", type=float, help="Override the saved validation overlap."
    )
    p.add_argument(
        "--no-hd95",
        "--no-surface-distances",
        action="store_true",
        help="Skip both surface distances (HD95 and ASSD).",
    )
    p.add_argument(
        "--save-predictions",
        action="store_true",
        help="Also save each predicted label map (for notebooks and figures).",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load the selected checkpoint, predict full volumes and save metrics."""
    args = parse_args(argv)
    if args.benchmark and args.out_dir is None:
        raise ValueError("--benchmark requires --out-dir")
    state = torch.load(
        args.run_dir / args.checkpoint_name, map_location="cpu", weights_only=False
    )
    config = state["config"]

    # Rebuild the same architecture from the run config, then load the weights.
    model = build_model(config)
    model.load_state_dict(state["model"])
    model.to(args.device).eval()

    root = args.preprocessed_root or Path(config["preprocessed_root"])
    dataset = SSL3DDataset(
        root, config["dataset"], args.split, patch_size=None, sampling="center"
    )
    patch = (config["patch_size"],) * 3
    spacing = (
        ssl3d_spacing(dataset.folder.parent) if not args.no_hd95 else (1.0, 1.0, 1.0)
    )
    use_amp = not config["no_amp"]
    overlap = (
        args.overlap if args.overlap is not None else config.get("val_overlap", 0.5)
    )

    out = args.out_dir or args.run_dir
    if args.out_dir:
        out.mkdir(parents=True, exist_ok=False)
    timings = {} if args.benchmark else None
    prediction_dir = out / f"predictions_{args.split}"
    if args.save_predictions:
        prediction_dir.mkdir(exist_ok=True)

    rows = []
    for i in range(len(dataset)):
        sample = dataset[i]
        prediction = timed_prediction(
            timings,
            sample["case_id"],
            model,
            sample["image"],
            patch,
            NUM_CLASSES,
            overlap,
            args.device,
            use_amp,
        )
        if args.save_predictions:
            np.savez_compressed(
                prediction_dir / f"{sample['case_id']}.npz",
                prediction=prediction.astype(np.int8),
            )
        metrics = evaluate_prediction(
            prediction,
            sample["mask"].numpy(),
            FOREGROUND_LABELS,
            compute_hd95=not args.no_hd95,
            spacing=spacing,
        )
        rows.append({"case_id": sample["case_id"], **metrics})
        print(f"{sample['case_id']}: mean Dice {metrics['mean_dice']:.4f}", flush=True)

    columns = list(rows[0].keys())
    with (out / f"eval_{args.split}_cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_metrics(rows, args.split)
    summary.update(checkpoint=args.checkpoint_name, checkpoint_epoch=state["epoch"])
    (out / f"eval_{args.split}_summary.json").write_text(json.dumps(summary, indent=2))
    save_timings(
        out / "inference_timings.json", timings, patch, overlap, args.device, use_amp
    )
    print(
        f"\n{args.split} mean Dice: {summary['mean_dice']['mean']:.4f} "
        f"± {summary['mean_dice']['std']:.4f} over {len(rows)} volumes"
    )


if __name__ == "__main__":
    main()
