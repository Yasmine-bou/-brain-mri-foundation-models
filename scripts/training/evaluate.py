"""Evaluate the best checkpoint of a model A, B, C or D run on full volumes.

The model is rebuilt from the run's config.json, the best.pt weights are loaded,
and every volume of the split is predicted with a sliding window. Metrics are
computed in the preprocessed space (1 mm): Dice and volume similarity per class,
plus HD95 and ASSD on the test split.

Run from the repository root, inside the nnSSL container on a GPU node:
    python -m scripts.training.evaluate --run-dir outputs/reproduction/A --split test
    python -m scripts.training.evaluate --run-dir RUN_C --pretrained-encoder "$SSL3D_CHECKPOINT"

Outputs (in --out-dir, by default the run directory):
    eval_<split>_cases.csv       one row per volume: metrics per class and mean Dice
    eval_<split>_summary.json    mean, std and counts of non-finite values per metric
    predictions_<split>/         with --save-predictions or --case-id: one
                                 <case_id>.npz per volume (uint8 array "prediction")
    inference_timings.json       with --benchmark: warmed-up seconds per volume
With --case-id, only the predictions of the listed cases are written (no metrics).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.datasets.ssl3d_dataset import SSL3DDataset, ssl3d_spacing
from src.metrics.segmentation_metrics import summarize_metrics
from src.models.finetuned_resencl import FinetuneEncoderDecoder
from src.models.frozen_resencl import FrozenEncoderDecoder
from src.models.plain_encoder_resencl_decoder import PlainEncoderResEncLDecoder
from src.training.engine import FOREGROUND_LABELS, NUM_CLASSES, set_seed
from src.training.inference import evaluate_prediction
from src.training.inference_benchmark import save_timings, timed_prediction


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="Folder with best.pt."
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--out-dir", type=Path, help="New folder for the outputs.")
    parser.add_argument(
        "--preprocessed-root", type=Path, help="Override the data path of the run."
    )
    parser.add_argument(
        "--pretrained-encoder",
        type=Path,
        help="Override the SSL3D weights path of the run (models C and D).",
    )
    parser.add_argument(
        "--no-surface-distances",
        action="store_true",
        help="Skip HD95 and ASSD on the test split.",
    )
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument(
        "--case-id", action="append", help="Only export this case. May be repeated."
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Time the inference of every volume (needs --out-dir and all cases).",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    if args.benchmark and (args.out_dir is None or args.case_id):
        parser.error("--benchmark needs --out-dir and every case of the split")
    return args


def model_name(config: dict) -> str:
    """Model letter of a run, from the fields its trainer writes in config.json."""
    if config.get("model") == "ssl3d_full_finetune":
        return "D"
    if config.get("encoder") in ("random", "pretrained"):
        return "B" if config["encoder"] == "random" else "C"
    if config.get("decoder") == "resencl":
        return "A"
    raise ValueError("Unknown run configuration")


def load_model(config: dict, state: dict, pretrained_encoder: Path | None):
    """Rebuild the network of a run and load its trained weights."""
    seed = int(config["seed"])
    set_seed(seed)
    ssl3d = pretrained_encoder or config.get("checkpoint")
    name = model_name(config)
    if name == "A":
        model = PlainEncoderResEncLDecoder(NUM_CLASSES, decoder_seed=seed)
        model.load_state_dict(state["model"])
    elif name in ("B", "C"):
        model = FrozenEncoderDecoder(
            config["encoder"], ssl3d, NUM_CLASSES, decoder_seed=seed
        )
        model.load_decoder_state_dict(state["decoder"])
    else:
        model = FinetuneEncoderDecoder(ssl3d, NUM_CLASSES, decoder_seed=seed)
        model.encoder.load_state_dict(state["encoder"], strict=True)
        model.load_decoder_state_dict(state["decoder"])
    return name, model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    checkpoint = args.run_dir / "best.pt"
    if not checkpoint.is_file():
        raise SystemExit(
            f"{checkpoint} not found. Put the trained runs in checkpoints/<dataset>/<run>/best.pt "
            "(see 'Trained models' in the README) or pass the right --run-dir."
        )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    name, model = load_model(config, state, args.pretrained_encoder)
    model.to(args.device).eval()

    dataset = SSL3DDataset(
        args.preprocessed_root or config["preprocessed_root"],
        config["dataset"],
        args.split,
        patch_size=None,
        sampling="center",
    )
    index = {
        path.name.removesuffix(".b2nd"): i for i, path in enumerate(dataset.images)
    }
    if missing := set(args.case_id or []) - index.keys():
        raise ValueError(f"Unknown {args.split} cases: {sorted(missing)}")
    distances = args.split == "test" and not args.no_surface_distances
    spacing = ssl3d_spacing(dataset.folder.parent)
    patch = (int(config["patch_size"]),) * 3
    overlap = float(config["val_overlap"])
    device = torch.device(args.device)
    use_amp = device.type == "cuda" and not config["no_amp"]

    out = args.out_dir or args.run_dir
    if args.out_dir:
        out.mkdir(parents=True, exist_ok=False)
    cases_path = out / f"eval_{args.split}_cases.csv"
    summary_path = out / f"eval_{args.split}_summary.json"
    if not args.case_id and (cases_path.exists() or summary_path.exists()):
        raise FileExistsError(f"An evaluation already exists in {out}")
    prediction_dir = out / f"predictions_{args.split}"
    if args.save_predictions or args.case_id:
        prediction_dir.mkdir(exist_ok=True)

    timings = {} if args.benchmark else None
    rows = []
    for case in args.case_id or index:
        sample = dataset[index[case]]
        prediction = timed_prediction(
            timings,
            case,
            model,
            sample["image"],
            patch,
            NUM_CLASSES,
            overlap,
            device,
            use_amp,
        )
        if args.save_predictions or args.case_id:
            np.savez_compressed(
                prediction_dir / f"{case}.npz", prediction=prediction.astype(np.uint8)
            )
        if not args.case_id:
            metrics = evaluate_prediction(
                prediction,
                sample["mask"].numpy(),
                FOREGROUND_LABELS,
                spacing,
                compute_hd95=distances,
            )
            rows.append({"case_id": case, **metrics})
            print(f"{case}: mean Dice {metrics['mean_dice']:.4f}", flush=True)
    save_timings(
        out / "inference_timings.json", timings, patch, overlap, device, use_amp
    )
    if not rows:
        return

    with cases_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize_metrics(rows, args.split)
    summary.update(
        model=name,
        dataset=config["dataset"],
        checkpoint_epoch=state["epoch"] + 1,
        recorded_val_mean_dice=state.get("val_mean_dice"),
        checkpoint_sha256=sha256_file(checkpoint),
        training_git_commit=config.get("git_commit"),
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n{args.split} mean Dice: {summary['mean_dice']['mean']:.4f} "
        f"± {summary['mean_dice']['std']:.4f} over {len(rows)} volumes"
    )


if __name__ == "__main__":
    main()
