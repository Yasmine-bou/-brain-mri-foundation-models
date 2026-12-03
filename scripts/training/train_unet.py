"""Train Model A from scratch on FeTA or BOBs preprocessed volumes.

Model A uses a plain convolutional encoder and the shared ResEncL decoder.
Both are randomly initialised and trained with nnU-Net's standard 3D augmentation.
Use --decoder classic to train the original Classic U-Net.

Training uses foreground-oversampled patches, nnU-Net augmentation and a
polynomial learning-rate schedule. Use patch edge 128 for FeTA and 160 for BOBs.

Run from the repository root, on a GPU node:
    python -m scripts.training.train_unet --dataset feta --patch-size 128 --run-name A

Outputs (in --output-dir/<run-name>/):
    config.json      all arguments, the training case IDs and the code version
    metrics.csv      one row per epoch (loss, learning rate, validation Dice)
    last.pt          latest checkpoint (for --resume)
    best.pt          checkpoint with the best validation mean Dice
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from src.datasets.ssl3d_dataset import DATASET_IDS, SSL3DDataset
from src.datasets.subset_manifest import load_manifest
from src.models.classic_unet import DEFAULT_CHANNELS, ClassicUNet, count_parameters
from src.training.inference import evaluate_prediction, predict_segmentation
from src.training.losses import DiceCELoss
from src.training.nnunet_augmentation import (
    NnUNetAugmentedDataset,
    nnunet_training_transforms,
    seed_worker,
    use_mask_for_norm_from_plans,
)

ROOT = Path(__file__).resolve().parents[2]
NUM_CLASSES = 8
FOREGROUND_LABELS = list(range(1, NUM_CLASSES))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read model, data and training options from the command line."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Data
    p.add_argument(
        "--preprocessed-root", type=Path, default=ROOT / "data/nnUNet_preprocessed"
    )
    p.add_argument("--dataset", choices=["feta", "bobs"], default="feta")
    p.add_argument("--subset-manifest", type=Path)
    p.add_argument(
        "--num-train-subjects",
        type=int,
        default=None,
        help="Use only M randomly chosen training subjects (label efficiency).",
    )
    p.add_argument(
        "--subset-seed", type=int, default=0, help="Seed for choosing the M subjects."
    )

    # Model
    p.add_argument(
        "--decoder",
        choices=["resencl", "classic"],
        help="Shared ResEncL decoder (Model A) or original Classic U-Net decoder.",
    )
    p.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=list(DEFAULT_CHANNELS),
        help="Feature channels per U-Net level, shallowest first.",
    )
    p.add_argument("--convs-per-level", type=int, default=2)

    # Training
    p.add_argument("--patch-size", type=int, default=160, help="Cubic patch size.")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--iterations-per-epoch", type=int, default=250)
    p.add_argument("--optimizer", choices=["sgd", "adamw"], default="adamw")
    p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Initial learning rate (default: 1e-2 for SGD, 1e-4 for AdamW).",
    )
    p.add_argument("--weight-decay", type=float, default=3e-5)
    p.add_argument(
        "--foreground-prob",
        type=float,
        default=0.33,
        help="Probability that a patch is centred on a foreground voxel.",
    )
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    p.add_argument("--grad-clip", type=float, default=12.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)

    # Validation and outputs
    p.add_argument("--val-every", type=int, default=10, help="Validate every N epochs.")
    p.add_argument("--val-overlap", type=float, default=0.5)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/unet")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument(
        "--resume", action="store_true", help="Continue from last.pt of this run."
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = p.parse_args(argv)
    if args.decoder is None:
        args.decoder = "resencl"
        config_path = args.output_dir / args.run_name / "config.json"
        if args.resume and config_path.is_file():
            args.decoder = json.loads(config_path.read_text()).get("decoder", "classic")
    levels = len(args.channels)
    if args.decoder == "resencl":
        if tuple(args.channels) != DEFAULT_CHANNELS:
            p.error("--decoder resencl requires the default --channels")
        levels += 1
    divisor = 2 ** (levels - 1)
    if args.patch_size <= 0 or args.patch_size % divisor:
        p.error(
            f"--patch-size must be a positive multiple of {divisor} for {levels} levels"
        )
    if args.lr is None:
        args.lr = 1e-2 if args.optimizer == "sgd" else 1e-4
    return args


def build_model(config: dict) -> torch.nn.Module:
    """Rebuild the U-Net from a run configuration"""
    if config.get("decoder", "classic") == "resencl":
        from src.models.plain_encoder_resencl_decoder import PlainEncoderResEncLDecoder

        return PlainEncoderResEncLDecoder(
            num_classes=NUM_CLASSES,
            n_convs_per_level=config["convs_per_level"],
            decoder_seed=config["seed"],
        )

    return ClassicUNet(
        in_channels=1,
        num_classes=NUM_CLASSES,
        channels=config["channels"],
        n_convs_per_level=config["convs_per_level"],
    )


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch before sampling or initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    """Return the source revision recorded in the run configuration."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_optimizer(
    model: torch.nn.Module, args: argparse.Namespace
) -> torch.optim.Optimizer:
    if args.optimizer == "sgd":
        # nnU-Net's recipe for training from scratch.
        return torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.99,
            nesterov=True,
            weight_decay=args.weight_decay,
        )
    return torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )


def poly_lr(base_lr: float, iteration: int, total: int, exponent: float = 0.9) -> float:
    """Decay the initial learning rate as a function of completed iterations."""
    return base_lr * (1 - iteration / total) ** exponent


@torch.no_grad()
def validate(model, val_set, args) -> float:
    """Mean Dice over validation volumes"""
    patch = (args.patch_size,) * 3
    scores = []
    for i in range(len(val_set)):
        sample = val_set[i]
        prediction = predict_segmentation(
            model,
            sample["image"],
            patch,
            NUM_CLASSES,
            args.val_overlap,
            args.device,
            not args.no_amp,
        )
        metrics = evaluate_prediction(
            prediction, sample["mask"].numpy(), FOREGROUND_LABELS, compute_hd95=False
        )
        scores.append(metrics["mean_dice"])
    model.train()
    return float(np.mean(scores))


def prepare_run_directory(run_dir: Path, resume: bool, *, fresh: bool = False) -> None:
    """Protect existing artifacts and require a checkpoint for a resumed run."""
    if resume:
        if not (run_dir / "last.pt").is_file():
            raise FileNotFoundError(run_dir / "last.pt")
        return
    run_dir.mkdir(parents=True, exist_ok=not fresh)
    artifacts = ("config.json", "metrics.csv", "best.pt", "last.pt")
    if any((run_dir / name).exists() for name in artifacts):
        raise FileExistsError(f"Training outputs already exist in {run_dir}")


def main(argv: list[str] | None = None) -> None:
    """Train Model A and select its checkpoint by validation Dice."""
    args = parse_args(argv)
    run_dir = args.output_dir / args.run_name
    if args.subset_manifest and (args.num_train_subjects is not None or args.resume):
        raise ValueError(
            "Manifest runs require a fresh run and no --num-train-subjects"
        )
    prepare_run_directory(run_dir, args.resume, fresh=args.subset_manifest is not None)
    set_seed(args.seed)
    device = torch.device(args.device)
    amp = (not args.no_amp) and device.type == "cuda"

    #  data
    train_set = SSL3DDataset(
        args.preprocessed_root,
        args.dataset,
        "train",
        patch_size=args.patch_size,
        sampling="foreground",
        foreground_probability=args.foreground_prob,
    )
    case_ids = [p.name[: -len(".b2nd")] for p in train_set.images]
    manifest = None
    if args.subset_manifest:
        manifest, chosen = load_manifest(args.subset_manifest, args.dataset, case_ids)
        train_set = Subset(train_set, chosen)
        case_ids = [case_ids[i] for i in chosen]
    elif args.num_train_subjects is not None:
        if not 1 <= args.num_train_subjects <= len(train_set):
            raise ValueError(f"--num-train-subjects must be in [1, {len(train_set)}]")
        rng = np.random.default_rng(args.subset_seed)
        chosen = sorted(
            rng.choice(len(train_set), args.num_train_subjects, replace=False).tolist()
        )
        train_set = Subset(train_set, chosen)
        case_ids = [case_ids[i] for i in chosen]

    # nnU-Net's training augmentation, applied per sample in the workers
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

    # Safety check: train and validation must never overlap.
    train_subjects = {case.split("_")[0] for case in case_ids}
    val_subjects = {p.name.removesuffix(".b2nd").split("_")[0] for p in val_set.images}

    overlap = train_subjects & val_subjects
    if overlap:
        raise RuntimeError(f"Train/validation leakage detected: {sorted(overlap)}")

    # model
    model = build_model(vars(args)).to(device)
    optimizer = make_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = DiceCELoss()  # -1 is mapped to 0 below, so no label is ignored
    total_iterations = args.epochs * args.iterations_per_epoch

    start_epoch, best_dice = 0, -1.0
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if args.resume:
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_dice = state["epoch"] + 1, state["best_val_dice"]
        print(f"Resumed from epoch {state['epoch']} (best val Dice {best_dice:.4f})")

    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_case_ids": case_ids,
        "training_subset": manifest,
        "git_commit": os.getenv("LABEL_TRAIN_COMMIT") or git_commit(),
        "parameters": count_parameters(model),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(
        f"{len(case_ids)} training subjects, {len(val_set)} validation volumes; "
        f"U-Net with {config['parameters']:,} parameters"
    )

    metrics_path = run_dir / "metrics.csv"
    if not (args.resume and metrics_path.exists()):
        with metrics_path.open("w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "lr", "val_mean_dice", "epoch_seconds"]
            )

    # training
    model.train()
    for epoch in range(start_epoch, args.epochs):
        start = time.time()
        losses = []
        for step, batch in enumerate(loader):
            iteration = epoch * args.iterations_per_epoch + step
            lr = poly_lr(args.lr, iteration, total_iterations)
            for group in optimizer.param_groups:
                group["lr"] = lr

            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            mask = mask.clamp(min=0)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp
            ):
                logits = model(image)
            loss = loss_fn(logits, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())

        val_dice = float("nan")
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            val_dice = validate(model, val_set, args)
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "val_mean_dice": val_dice,
                        "config": config,
                    },
                    best_path,
                )

        seconds = time.time() - start
        with metrics_path.open("a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, np.mean(losses), lr, val_dice, round(seconds, 1)]
            )
        print(
            f"epoch {epoch:4d}  loss {np.mean(losses):.4f}  lr {lr:.2e}  "
            f"val Dice {val_dice:.4f}  ({seconds:.0f}s)",
            flush=True,
        )

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_val_dice": best_dice,
                "config": config,
            },
            last_path,
        )

    print(f"Done. Best validation mean Dice: {best_dice:.4f} ({best_path})")


if __name__ == "__main__":
    main()
