"""Which encoder stage holds the most segmentation information?

Trains one linear probe per stage of a frozen ResEncL encoder (random weights
as in model B, or SSL3D weights as in model C) and measures, on the
validation set, how well each stage alone can segment the brain
(``src/models/layer_probes.py``). Running it once per encoder gives a
stage-by-stage comparison of random and pretrained features.

Data, augmentation, loss (cross-entropy + soft Dice, -1 as background) and the
poly schedule are those of the B/C runs (src/training/engine.py). The probes are linear, so they are
trained for fewer epochs and with a larger learning rate. Only the training
and validation splits are used: this is an analysis, the test set is untouched.

Run from the repository root, on a GPU node:
    python -m scripts.training.train_layer_probes --encoder pretrained --run-name feta_probes_ssl3d
    python -m scripts.training.train_layer_probes --encoder random --run-name feta_probes_random

Quick check (a few minutes):
    python -m scripts.training.train_layer_probes --encoder random --run-name probes_smoke \\
        --epochs 1 --iterations-per-epoch 5 --val-cases 2

Outputs (in --output-dir/<run-name>/):
    config.json        all arguments, the training case IDs and the code version
    metrics.csv        one row per epoch: training loss and validation Dice of each stage
    probes.pt          the trained probes (the encoder is rebuilt from config.json)
    stage_cases.csv    final validation Dice per volume, stage and tissue
    stage_summary.json final mean Dice per stage, with the resolution ceiling
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch

from src.models.frozen_resencl import DEFAULT_CHECKPOINT
from src.models.frozen_resencl_encoder import make_frozen_encoder
from src.models.layer_probes import LayerProbes, resolution_ceiling
from src.training import engine
from src.training.engine import FOREGROUND_LABELS, NUM_CLASSES
from src.training.inference import evaluate_prediction, predict_logits
from src.training.losses import DiceCELoss


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    engine.add_training_arguments(
        parser, output_dir="outputs/layer_probes", epochs=30, segmentation_run=False
    )
    probes = parser.add_argument_group("probes")
    probes.add_argument("--encoder", choices=["pretrained", "random"], required=True)
    probes.add_argument(
        "--checkpoint", default=DEFAULT_CHECKPOINT, help="SSL3D weights."
    )
    probes.add_argument(
        "--encoder-seed", type=int, default=42, help="Random encoder seed (as in B)."
    )
    probes.add_argument("--lr", type=float, default=1e-3)
    probes.add_argument(
        "--val-cases",
        type=int,
        help="Use only the first N validation volumes (smoke tests).",
    )
    args = parser.parse_args(argv)
    engine.check_training_arguments(parser, args)
    return args


@torch.no_grad()
def evaluate_stages(
    model: LayerProbes, val_set, args, with_ceiling: bool = False
) -> list[dict]:
    """Validation Dice of every stage, one row per (volume, stage).

    All stages are predicted in one sliding-window pass (their logits are
    stacked along the channels). With ``with_ceiling``, also the Dice of the
    resolution ceiling of each stage.
    """
    model.eval()
    patch = (args.patch_size,) * 3
    k = model.num_classes
    count = (
        len(val_set) if args.val_cases is None else min(args.val_cases, len(val_set))
    )
    rows = []
    for i in range(count):
        sample = val_set[i]
        logits = predict_logits(
            model,
            sample["image"],
            patch,
            model.num_stages * k,
            args.val_overlap,
            args.device,
            not args.no_amp,
        )
        target = sample["mask"].numpy()
        truth = torch.as_tensor(np.where(target == -1, 0, target))
        for stage, stage_logits in enumerate(
            torch.chunk(logits, model.num_stages, dim=0)
        ):
            prediction = stage_logits.argmax(0).numpy()
            metrics = evaluate_prediction(
                prediction, target, FOREGROUND_LABELS, compute_hd95=False
            )
            row = {
                "case_id": sample["case_id"],
                "stage": stage,
                "stride": model.strides[stage],
                **metrics,
            }
            if with_ceiling:
                ceiling = resolution_ceiling(truth, model.strides[stage], k).numpy()
                row["ceiling_mean_dice"] = evaluate_prediction(
                    ceiling, target, FOREGROUND_LABELS, compute_hd95=False
                )["mean_dice"]
            rows.append(row)
    model.train()
    return rows


def stage_means(rows: list[dict], column: str = "mean_dice") -> list[float]:
    """Mean of ``column`` over volumes, for each stage."""
    stages = sorted({r["stage"] for r in rows})
    return [
        float(np.mean([r[column] for r in rows if r["stage"] == s])) for s in stages
    ]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = args.output_dir / args.run_name
    engine.prepare_run_directory(run_dir, resume=False)
    engine.set_seed(args.seed)
    loader, val_set, case_ids, _ = engine.training_data(args)

    encoder = make_frozen_encoder(
        args.encoder,
        args.checkpoint if args.encoder == "pretrained" else None,
        seed=args.encoder_seed,
    )
    model = LayerProbes(encoder, NUM_CLASSES).to(args.device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    device = torch.device(args.device)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and not args.no_amp
    )
    loss_fn = DiceCELoss()

    config = engine.run_config(
        args,
        case_ids,
        None,
        stage_channels=model.channels,
        stage_strides=model.strides,
        probe_parameters=sum(p.numel() for p in params),
    )
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(
        f"{len(case_ids)} training volumes, {len(val_set)} validation volumes; "
        f"{args.encoder} encoder, {model.num_stages} stages "
        f"(channels {model.channels}, downsampling {model.strides})"
    )

    stage_names = [f"stage{s}" for s in range(model.num_stages)]
    with (run_dir / "metrics.csv").open("w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "lr", "epoch_seconds"]
            + [f"loss_{s}" for s in stage_names]
            + [f"val_dice_{s}" for s in stage_names]
        )

    model.train()
    for epoch in range(args.epochs):
        start = time.time()
        # The encoder is frozen, so each probe only gets the gradient of its own loss.
        losses, (lr,) = engine.train_one_epoch(
            loader,
            model.stage_logits,
            lambda logits, mask: [loss_fn(stage, mask) for stage in logits],
            optimizer,
            scaler,
            [args.lr],
            epoch,
            args,
        )
        val = [float("nan")] * model.num_stages
        if (epoch + 1) % args.val_every == 0 and epoch + 1 < args.epochs:
            val = stage_means(evaluate_stages(model, val_set, args))
        seconds = time.time() - start
        with (run_dir / "metrics.csv").open("a", newline="") as f:
            csv.writer(f).writerow([epoch, lr, round(seconds, 1)] + list(losses) + val)
        print(
            f"epoch {epoch}: loss per stage {np.round(losses, 3).tolist()}"
            + ("" if np.isnan(val[0]) else f", val Dice {np.round(val, 3).tolist()}"),
            flush=True,
        )

    # ------------------------------------------------------------- final evaluation
    # The probes are linear and do not overfit much: the last epoch is kept
    # (no selection on validation, so the comparison between stages stays fair).
    torch.save(
        {"probes": model.probes.state_dict(), "config": config}, run_dir / "probes.pt"
    )
    rows = evaluate_stages(model, val_set, args, with_ceiling=True)
    with (run_dir / "stage_cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    dice, ceiling = stage_means(rows), stage_means(rows, "ceiling_mean_dice")
    summary = {
        "encoder": args.encoder,
        "dataset": args.dataset,
        "num_cases": len({r["case_id"] for r in rows}),
        "stages": [],
    }
    for s in range(model.num_stages):
        stage_rows = [r for r in rows if r["stage"] == s]
        summary["stages"].append(
            {
                "stage": s,
                "channels": model.channels[s],
                "stride": model.strides[s],
                "mean_dice": dice[s],
                "std_dice": float(np.std([r["mean_dice"] for r in stage_rows])),
                "ceiling_mean_dice": ceiling[s],
                **{
                    f"dice_{k}": float(np.nanmean([r[f"dice_{k}"] for r in stage_rows]))
                    for k in FOREGROUND_LABELS
                },
            }
        )
    (run_dir / "stage_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nstage  stride  probe Dice  resolution ceiling")
    for stage in summary["stages"]:
        print(
            f"{stage['stage']:5}  {stage['stride']:6}  {stage['mean_dice']:10.4f}  "
            f"{stage['ceiling_mean_dice']:18.4f}"
        )


if __name__ == "__main__":
    main()
