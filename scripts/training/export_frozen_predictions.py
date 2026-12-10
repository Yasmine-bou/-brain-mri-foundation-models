"""Evaluate Models B/C on the test split or export selected test masks.

With --case-id, write prediction archives for the requested cases. Otherwise,
write per-case Dice, HD95, VS and ASSD plus the run summary.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.training.evaluate_finetune import sha256_file
from scripts.training.train_unet import FOREGROUND_LABELS, NUM_CLASSES, set_seed
from src.datasets.ssl3d_dataset import SSL3DDataset, ssl3d_spacing
from src.metrics.segmentation_metrics import summarize_metrics
from src.models.frozen_resencl import FrozenEncoderDecoder
from src.training.inference import evaluate_prediction
from src.training.inference_benchmark import save_timings, timed_prediction


@torch.no_grad()
def main():
    """Restore the decoder and recreate the original frozen encoder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Saved B/C best.pt"
    )
    parser.add_argument(
        "--pretrained-encoder", type=Path, help="Original SSL3D initializer for C"
    )
    parser.add_argument("--preprocessed-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save masks during full-test evaluation.",
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Record warmed inference times."
    )
    parser.add_argument(
        "--case-id", action="append", help="Export this test case. May be repeated."
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.benchmark and args.case_id:
        parser.error("--benchmark requires the full test cohort")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    if config["encoder"] not in ("random", "pretrained"):
        raise ValueError("Expected a frozen random or pretrained encoder run")
    seed = int(config["seed"])
    set_seed(seed)
    device = torch.device(args.device)
    model = FrozenEncoderDecoder(
        config["encoder"],
        args.pretrained_encoder or config["checkpoint"],
        NUM_CLASSES,
        decoder_seed=seed,
    )
    model.load_decoder_state_dict(state["decoder"])
    model.to(device).eval()
    test = SSL3DDataset(
        args.preprocessed_root,
        config["dataset"],
        "test",
        patch_size=None,
        sampling="center",
    )
    indices = {path.stem: index for index, path in enumerate(test.images)}
    spacing = ssl3d_spacing(test.folder.parent) if not args.case_id else (1.0, 1.0, 1.0)
    if missing := set(args.case_id or []) - indices.keys():
        raise ValueError(f"Unknown test cases: {sorted(missing)}")
    cases_path = args.out_dir / "eval_test_cases.csv"
    summary_path = args.out_dir / "eval_test_summary.json"
    if args.case_id is None and (cases_path.exists() or summary_path.exists()):
        raise FileExistsError(f"Evaluation already exists in {args.out_dir}")
    args.out_dir.mkdir(
        parents=True, exist_ok=not (args.benchmark or args.save_predictions)
    )
    patch = (int(config["patch_size"]),) * 3
    overlap = float(config["val_overlap"])
    use_amp = device.type == "cuda" and not config["no_amp"]
    timings = {} if args.benchmark else None
    rows = []
    for case in dict.fromkeys(args.case_id or indices):
        sample = test[indices[case]]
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
        if args.case_id or args.save_predictions:
            np.savez_compressed(
                args.out_dir / f"{case}.npz", prediction=prediction.astype(np.uint8)
            )
        if not args.case_id:
            row = evaluate_prediction(
                prediction, sample["mask"].numpy(), FOREGROUND_LABELS, spacing
            )
            rows.append({"case_id": case, **row})
    if rows:
        summary = summarize_metrics(rows, "test")
        summary.update(
            checkpoint_sha256=sha256_file(args.checkpoint),
            checkpoint_epoch=state["epoch"] + 1,
            encoder=config["encoder"],
        )
        with cases_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_timings(
        args.out_dir / "inference_timings.json",
        timings,
        patch,
        overlap,
        device,
        use_amp,
    )


if __name__ == "__main__":
    main()
