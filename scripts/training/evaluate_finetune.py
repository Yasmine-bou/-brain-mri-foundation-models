"""Evaluate a fully fine-tuned SSL3D ResEncL segmentation model.

Loads the best checkpoint saved by train_finetune.py, including
both the encoder and decoder weights.

Validation: Dice metrics.
Testing: Dice and HD95 metrics.

No training or checkpoint updates are performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from scripts.training.train_unet import (
    FOREGROUND_LABELS,
    NUM_CLASSES,
    set_seed,
)
from src.datasets.ssl3d_dataset import SSL3DDataset, ssl3d_spacing
from src.metrics.segmentation_metrics import summarize_metrics
from src.models.finetuned_resencl import FinetuneEncoderDecoder
from src.training.inference import (
    evaluate_prediction,
)
from src.training.inference_benchmark import save_timings, timed_prediction


def parse_args():
    """Read the run directory, evaluation split and portable path overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Write to a new directory instead of the training run.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Record warmed inference times in --out-dir.",
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory containing best.pt and config.json.",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
    )
    parser.add_argument(
        "--preprocessed-root", type=Path, help="Override the saved data path."
    )
    parser.add_argument(
        "--pretrained-encoder", type=Path, help="Override the saved initializer path."
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    return parser.parse_args()


def sha256_file(path: Path) -> str:
    """Compute the checkpoint fingerprint."""
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def git_commit() -> str:
    """Return the current Git commit, when available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@torch.no_grad()
def main():
    """Restore both fine-tuned components and evaluate full volumes."""
    args = parse_args()
    if args.benchmark and args.out_dir is None:
        raise ValueError("--benchmark requires --out-dir")

    run_dir = args.run_dir.resolve()
    config_path = run_dir / "config.json"
    best_path = run_dir / "best.pt"

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    if not best_path.is_file():
        raise FileNotFoundError(best_path)

    config = json.loads(config_path.read_text())

    if config.get("model") != "ssl3d_full_finetune":
        raise RuntimeError("This run is not a full fine-tuning experiment.")

    set_seed(int(config["seed"]))

    device = torch.device(args.device)

    # -------------------------------------------------- model

    model = FinetuneEncoderDecoder(
        checkpoint_path=args.pretrained_encoder or config["checkpoint"],
        num_classes=NUM_CLASSES,
        decoder_seed=int(config["seed"]),
    ).to(device)

    checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=False,
    )

    # Both parts MUST be restored.
    if "encoder" not in checkpoint:
        raise RuntimeError("Checkpoint is missing fine-tuned encoder weights.")

    if "decoder" not in checkpoint:
        raise RuntimeError("Checkpoint is missing decoder weights.")

    model.encoder.load_state_dict(
        checkpoint["encoder"],
        strict=True,
    )

    model.load_decoder_state_dict(checkpoint["decoder"])

    model.eval()

    print("=== SSL3D FULL FINE-TUNING EVALUATION ===")
    print("Dataset:", config["dataset"])
    print("Split:", args.split)
    print("Checkpoint:", best_path)
    print("Best epoch:", checkpoint["epoch"] + 1)
    print(
        "Recorded validation Dice:",
        checkpoint.get("val_mean_dice"),
    )
    print("Git commit:", git_commit())
    print("Training commit:", config.get("git_commit"))
    print(
        "Checkpoint SHA256:",
        sha256_file(best_path),
        flush=True,
    )

    # -------------------------------------------------- data

    dataset = SSL3DDataset(
        args.preprocessed_root or config["preprocessed_root"],
        config["dataset"],
        args.split,
        patch_size=None,
        sampling="center",
    )

    patch_size = int(config["patch_size"])
    spacing = (
        ssl3d_spacing(dataset.folder.parent)
        if args.split == "test"
        else (1.0, 1.0, 1.0)
    )
    patch = (patch_size,) * 3

    overlap = float(config["val_overlap"])
    use_amp = device.type == "cuda" and not config["no_amp"]

    out = args.out_dir or run_dir
    if args.out_dir:
        out.mkdir(parents=True, exist_ok=False)
    timings = {} if args.benchmark else None
    predictions_dir = out / f"predictions_{args.split}"

    if args.save_predictions:
        predictions_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    rows = []

    # -------------------------------------------------- inference

    for index in range(len(dataset)):
        sample = dataset[index]

        case_id = dataset.images[index].name.removesuffix(".b2nd")

        prediction = timed_prediction(
            timings,
            case_id,
            model,
            sample["image"],
            patch,
            NUM_CLASSES,
            overlap,
            args.device,
            use_amp,
        )

        ground_truth = sample["mask"].numpy()

        metrics = evaluate_prediction(
            prediction,
            ground_truth,
            FOREGROUND_LABELS,
            compute_hd95=(args.split == "test"),
            spacing=spacing,
        )

        row = {
            "case_id": case_id,
            **{key: float(value) for key, value in metrics.items()},
        }

        rows.append(row)

        if args.save_predictions:
            np.savez_compressed(
                predictions_dir / f"{case_id}.npz",
                prediction=prediction.astype(np.uint8),
            )

        print(
            f"[{index + 1}/{len(dataset)}] "
            f"{case_id}: "
            f"mean Dice = {row['mean_dice']:.4f}",
            flush=True,
        )

    if not rows:
        raise RuntimeError("No evaluation cases found.")

    # -------------------------------------------------- outputs

    cases_path = out / f"eval_{args.split}_cases.csv"

    with cases_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_metrics(rows, args.split)

    summary.update(
        {
            "model": "ssl3d_full_finetune",
            "dataset": config["dataset"],
            "checkpoint": str(best_path),
            "checkpoint_sha256": sha256_file(best_path),
            "best_epoch": checkpoint["epoch"] + 1,
            "recorded_val_mean_dice": checkpoint.get("val_mean_dice"),
            "training_git_commit": config.get("git_commit"),
            "evaluation_git_commit": git_commit(),
        }
    )

    summary_path = out / f"eval_{args.split}_summary.json"

    summary_path.write_text(json.dumps(summary, indent=2))
    save_timings(
        out / "inference_timings.json", timings, patch, overlap, device, use_amp
    )

    print("\n=== EVALUATION COMPLETE ===")
    print("Cases:", len(rows))
    print(
        "Mean Dice:",
        f"{summary['mean_dice']['mean']:.4f}",
    )
    print(
        "Dice std:",
        f"{summary['mean_dice']['std']:.4f}",
    )
    print("Per-case results:", cases_path)
    print("Summary:", summary_path)

    if args.save_predictions:
        print("Predictions:", predictions_dir)


if __name__ == "__main__":
    main()
