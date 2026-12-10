"""Which encoder stage holds the most segmentation information?

Trains one linear probe per stage of a frozen ResEncL encoder (random weights
as in model B, or SSL3D weights as in model C) and measures, on the
validation set, how well each stage alone can segment the brain
(``src/models/layer_probes.py``). Running it once per encoder gives a
stage-by-stage comparison of random and pretrained features.

Data, augmentation, loss (cross-entropy + soft Dice, -1 as background) and the
poly schedule are those of the B/C runs. The probes are linear, so they are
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
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from scripts.training.train_unet import (
    FOREGROUND_LABELS,
    NUM_CLASSES,
    ROOT,
    git_commit,
    poly_lr,
    prepare_run_directory,
    set_seed,
)
from src.datasets.ssl3d_dataset import DATASET_IDS, SSL3DDataset
from src.models.frozen_resencl import DEFAULT_CHECKPOINT
from src.models.frozen_resencl_encoder import make_frozen_encoder
from src.models.layer_probes import LayerProbes, resolution_ceiling
from src.training.inference import evaluate_prediction, predict_logits
from src.training.losses import DiceCELoss
from src.training.nnunet_augmentation import (
    NnUNetAugmentedDataset,
    nnunet_training_transforms,
    seed_worker,
    use_mask_for_norm_from_plans,
)

# Patch size of the B/C runs, so the encoder sees the same input size.
DEFAULT_PATCH = {"feta": 128, "bobs": 160}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--preprocessed-root", type=Path, default=ROOT / "data/nnUNet_preprocessed"
    )
    p.add_argument("--dataset", choices=["feta", "bobs"], default="feta")
    p.add_argument("--encoder", choices=["pretrained", "random"], required=True)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="SSL3D weights.")
    p.add_argument(
        "--encoder-seed", type=int, default=42, help="Random encoder seed (as in B)."
    )
    p.add_argument(
        "--patch-size", type=int, default=None, help="Default: 128 FeTA, 160 BOBs."
    )
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--iterations-per-epoch", type=int, default=250)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=3e-5)
    p.add_argument("--foreground-prob", type=float, default=0.33)
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    p.add_argument("--grad-clip", type=float, default=12.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-every", type=int, default=10, help="Validate every N epochs.")
    p.add_argument("--val-overlap", type=float, default=0.5)
    p.add_argument(
        "--val-cases",
        type=int,
        default=None,
        help="Use only the first N (smoke tests).",
    )
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/layer_probes")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.patch_size is None:
        args.patch_size = DEFAULT_PATCH[args.dataset]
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
    prepare_run_directory(run_dir, resume=False)
    set_seed(args.seed)
    device = torch.device(args.device)
    amp = (not args.no_amp) and device.type == "cuda"

    # ------------------------------------------------------------- data (as for B/C)
    train_set = SSL3DDataset(
        args.preprocessed_root,
        args.dataset,
        "train",
        patch_size=args.patch_size,
        sampling="foreground",
        foreground_probability=args.foreground_prob,
    )
    case_ids = [p.name.removesuffix(".b2nd") for p in train_set.images]
    use_mask_for_norm = use_mask_for_norm_from_plans(
        args.preprocessed_root, DATASET_IDS[args.dataset]
    )
    transforms = nnunet_training_transforms(
        (args.patch_size,) * 3, NUM_CLASSES, use_mask_for_norm
    )
    train_set = NnUNetAugmentedDataset(train_set, transforms)
    sampler = RandomSampler(
        train_set,
        replacement=True,
        num_samples=args.iterations_per_epoch * args.batch_size,
        generator=torch.Generator().manual_seed(args.seed),
    )
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
    )
    val_set = SSL3DDataset(
        args.preprocessed_root, args.dataset, "val", patch_size=None, sampling="center"
    )

    # ------------------------------------------------------------- model
    encoder = make_frozen_encoder(
        args.encoder,
        args.checkpoint if args.encoder == "pretrained" else None,
        seed=args.encoder_seed,
    )
    model = LayerProbes(encoder, NUM_CLASSES).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = DiceCELoss()  # -1 is mapped to 0 below, so no label is ignored
    total_iterations = args.epochs * args.iterations_per_epoch

    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_case_ids": case_ids,
        "git_commit": git_commit(),
        "stage_channels": model.channels,
        "stage_strides": model.strides,
        "probe_parameters": sum(p.numel() for p in params),
    }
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

    # ------------------------------------------------------------- training
    model.train()
    for epoch in range(args.epochs):
        start = time.time()
        losses = []
        for step, batch in enumerate(loader):
            lr = poly_lr(
                args.lr, epoch * args.iterations_per_epoch + step, total_iterations
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True).clamp(min=0)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp
            ):
                logits = model.stage_logits(image)
            # The encoder is frozen, so each probe only gets the gradient of its own loss.
            stage_losses = [loss_fn(stage, mask) for stage in logits]
            scaler.scale(sum(stage_losses)).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append([loss.item() for loss in stage_losses])

        val = [float("nan")] * model.num_stages
        if (epoch + 1) % args.val_every == 0 and epoch + 1 < args.epochs:
            val = stage_means(evaluate_stages(model, val_set, args))
        seconds = time.time() - start
        with (run_dir / "metrics.csv").open("a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, lr, round(seconds, 1)] + list(np.mean(losses, axis=0)) + val
            )
        print(
            f"epoch {epoch}: loss per stage {np.round(np.mean(losses, axis=0), 3).tolist()}"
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
