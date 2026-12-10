"""Training loop shared by models A-D and the layer probes.

Every model is trained the same way: patches centred on a foreground voxel with
probability 0.33, nnU-Net's 3D augmentation, cross-entropy + soft Dice, AdamW
with a polynomial learning-rate decay, a fixed number of iterations per epoch,
and full-volume validation Dice every ``--val-every`` epochs. The checkpoint
with the best validation Dice is kept as ``best.pt``; ``last.pt`` allows resuming.

Only what differs between the models (network, parameter groups, checkpoint
content) lives in the scripts of ``scripts/training``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, Subset

from src.datasets.ssl3d_dataset import DATASET_IDS, SSL3DDataset
from src.datasets.subset_manifest import load_manifest, participant_id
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
# Patch edge of the final runs: FeTA volumes fit in 128 voxels, BOBs volumes are larger.
DEFAULT_PATCH = {"feta": 128, "bobs": 160}
# ResEncL and the plain encoder of model A both downsample five times.
PATCH_DIVISOR = 2**5
# Settings that must not change when a run is resumed.
RESUME_KEYS = (
    "dataset",
    "patch_size",
    "epochs",
    "iterations_per_epoch",
    "seed",
    "lr",
    "encoder_lr",
    "decoder_lr",
    "checkpoint",
    "subset_manifest",
)


def add_training_arguments(
    parser: argparse.ArgumentParser,
    output_dir: str,
    epochs: int = 100,
    segmentation_run: bool = True,
) -> None:
    """Add the data, optimisation, validation and output options of every trainer.

    ``segmentation_run`` adds the options of models A-D that the layer probes do
    not use: training subsets, --resume and --skip-validation.
    """
    data = parser.add_argument_group("data")
    data.add_argument(
        "--preprocessed-root", type=Path, default=ROOT / "data/nnUNet_preprocessed"
    )
    data.add_argument("--dataset", choices=["feta", "bobs"], default="feta")
    if segmentation_run:
        data.add_argument(
            "--subset-manifest",
            type=Path,
            help="Train on the cases of this manifest (label-efficiency runs).",
        )
        data.add_argument(
            "--num-train-subjects",
            type=int,
            help="Train on M training cases drawn at random (alternative to a manifest).",
        )
        data.add_argument(
            "--subset-seed", type=int, default=0, help="Seed of the M cases."
        )

    training = parser.add_argument_group("training")
    training.add_argument(
        "--patch-size",
        type=int,
        help="Cubic patch edge (default: 128 for FeTA, 160 for BOBs).",
    )
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--epochs", type=int, default=epochs)
    training.add_argument("--iterations-per-epoch", type=int, default=250)
    training.add_argument("--weight-decay", type=float, default=3e-5)
    training.add_argument(
        "--foreground-prob",
        type=float,
        default=0.33,
        help="Probability that a patch is centred on a foreground voxel.",
    )
    training.add_argument("--grad-clip", type=float, default=12.0)
    training.add_argument(
        "--no-amp", action="store_true", help="Disable mixed precision."
    )
    training.add_argument("--num-workers", type=int, default=4)
    training.add_argument("--seed", type=int, default=0)

    output = parser.add_argument_group("validation and outputs")
    output.add_argument(
        "--val-every", type=int, default=10, help="Validate every N epochs."
    )
    output.add_argument("--val-overlap", type=float, default=0.5)
    output.add_argument("--output-dir", type=Path, default=ROOT / output_dir)
    output.add_argument("--run-name", required=True)
    output.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    if segmentation_run:
        output.add_argument(
            "--resume", action="store_true", help="Continue from last.pt of this run."
        )
        output.add_argument(
            "--skip-validation",
            action="store_true",
            help="Never validate, so no best.pt (technical smoke tests only).",
        )


def check_training_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Fill the dataset-specific patch size and reject inconsistent options."""
    if args.patch_size is None:
        args.patch_size = DEFAULT_PATCH[args.dataset]
    if args.patch_size <= 0 or args.patch_size % PATCH_DIVISOR:
        parser.error(f"--patch-size must be a positive multiple of {PATCH_DIVISOR}")
    if min(args.batch_size, args.epochs, args.iterations_per_epoch, args.val_every) < 1:
        parser.error("Batch size, epochs, iterations and --val-every must be positive")
    manifest = getattr(args, "subset_manifest", None)
    if manifest and (
        args.num_train_subjects is not None or getattr(args, "resume", False)
    ):
        parser.error("--subset-manifest needs a fresh run without --num-train-subjects")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch before sampling or initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    """Source revision recorded in the run configuration."""
    if commit := os.getenv("LABEL_TRAIN_COMMIT"):  # set by run_label_efficiency.sh
        return commit
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def poly_lr(base_lr: float, iteration: int, total: int, exponent: float = 0.9) -> float:
    """nnU-Net's polynomial decay of the initial learning rate."""
    return base_lr * (1 - iteration / total) ** exponent


def prepare_run_directory(run_dir: Path, resume: bool, *, fresh: bool = False) -> None:
    """Refuse to overwrite a run; require last.pt when resuming."""
    if resume:
        if not (run_dir / "last.pt").is_file():
            raise FileNotFoundError(run_dir / "last.pt")
        return
    run_dir.mkdir(parents=True, exist_ok=not fresh)
    artifacts = ("config.json", "metrics.csv", "best.pt", "last.pt")
    if any((run_dir / name).exists() for name in artifacts):
        raise FileExistsError(f"Training outputs already exist in {run_dir}")


def training_data(
    args: argparse.Namespace,
) -> tuple[DataLoader, SSL3DDataset, list[str], dict | None]:
    """Augmented training loader, validation volumes, training case IDs and manifest.

    The training set is the official split, optionally reduced to a manifest or
    to ``--num-train-subjects`` random cases. Training and validation must not
    share a participant.
    """
    train_set = SSL3DDataset(
        args.preprocessed_root,
        args.dataset,
        "train",
        patch_size=args.patch_size,
        sampling="foreground",
        foreground_probability=args.foreground_prob,
    )
    case_ids = [path.name.removesuffix(".b2nd") for path in train_set.images]
    manifest = None
    chosen = None
    if getattr(args, "subset_manifest", None):
        manifest, chosen = load_manifest(args.subset_manifest, args.dataset, case_ids)
    elif getattr(args, "num_train_subjects", None) is not None:
        if not 1 <= args.num_train_subjects <= len(train_set):
            raise ValueError(f"--num-train-subjects must be in [1, {len(train_set)}]")
        rng = np.random.default_rng(args.subset_seed)
        chosen = sorted(
            rng.choice(len(train_set), args.num_train_subjects, replace=False).tolist()
        )
    if chosen is not None:
        train_set = Subset(train_set, chosen)
        case_ids = [case_ids[i] for i in chosen]

    transforms = nnunet_training_transforms(
        (args.patch_size,) * 3,
        NUM_CLASSES,
        use_mask_for_norm_from_plans(args.preprocessed_root, DATASET_IDS[args.dataset]),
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
        pin_memory=torch.device(args.device).type == "cuda",
        drop_last=True,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
    )

    val_set = SSL3DDataset(
        args.preprocessed_root, args.dataset, "val", patch_size=None, sampling="center"
    )
    val_cases = [path.name.removesuffix(".b2nd") for path in val_set.images]
    overlap = {participant_id(c) for c in case_ids} & {
        participant_id(c) for c in val_cases
    }
    if overlap:
        raise RuntimeError(f"Train/validation leakage: {sorted(overlap)}")
    return loader, val_set, case_ids, manifest


def run_config(args: argparse.Namespace, case_ids, manifest, **extra) -> dict:
    """Arguments, training cases, code version and model-specific counts."""
    return {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_case_ids": case_ids,
        "training_subset": manifest,
        "git_commit": git_commit(),
        **extra,
    }


@torch.no_grad()
def validate(model: nn.Module, val_set: SSL3DDataset, args) -> float:
    """Mean foreground Dice over the validation volumes (sliding window)."""
    scores = []
    for i in range(len(val_set)):
        sample = val_set[i]
        prediction = predict_segmentation(
            model,
            sample["image"],
            (args.patch_size,) * 3,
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


def train_one_epoch(
    loader: DataLoader,
    forward: Callable[[torch.Tensor], object],
    criterion: Callable[[object, torch.Tensor], Sequence[torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    base_lrs: Sequence[float],
    epoch: int,
    args,
) -> tuple[np.ndarray, list[float]]:
    """One epoch of ``--iterations-per-epoch`` steps.

    ``forward`` runs under mixed precision; ``criterion`` returns one or more
    loss terms, which are summed. Label -1 (outside the image signal) is
    trained as background. Returns the mean of each loss term and the last
    learning rate of each parameter group.
    """
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    params = [p for group in optimizer.param_groups for p in group["params"]]
    total = args.epochs * args.iterations_per_epoch
    losses = []
    for step, batch in enumerate(loader):
        iteration = epoch * args.iterations_per_epoch + step
        lrs = [poly_lr(base, iteration, total) for base in base_lrs]
        for group, lr in zip(optimizer.param_groups, lrs):
            group["lr"] = lr

        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True).clamp(min=0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            outputs = forward(image)
        terms = criterion(outputs, mask)
        scaler.scale(sum(terms)).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        losses.append([term.item() for term in terms])
    return np.mean(losses, axis=0), lrs


def print_peak_gpu_memory(stage: str, device: torch.device) -> None:
    """Print and reset PyTorch's peak GPU memory."""
    if device.type != "cuda":
        return
    torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device) / 1024**3
    reserved = torch.cuda.max_memory_reserved(device) / 1024**3
    print(
        f"[GPU memory] {stage}: peak allocated {allocated:.2f} GiB, reserved {reserved:.2f} GiB"
    )
    torch.cuda.reset_peak_memory_stats(device)


def fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    val_set: SSL3DDataset,
    args: argparse.Namespace,
    config: dict,
    weights: Callable[[nn.Module], dict],
    load_weights: Callable[[nn.Module, dict], None],
    lr_columns: Sequence[str] = ("lr",),
) -> None:
    """Train a segmentation model and keep its best validation checkpoint.

    Args:
        weights: Returns the checkpoint entries holding the trained weights
            (e.g. ``{"model": ...}`` or ``{"decoder": ...}``).
        load_weights: Inverse of ``weights``, used by ``--resume``.
        lr_columns: Name of the learning rate of each parameter group in metrics.csv.
    """
    run_dir = args.output_dir / args.run_name
    device = torch.device(args.device)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and not args.no_amp
    )
    loss_fn = DiceCELoss()
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    paths = {
        name: run_dir / name
        for name in ("config.json", "metrics.csv", "best.pt", "last.pt")
    }

    start_epoch, best_dice = 0, -1.0
    if args.resume:
        saved = json.loads(paths["config.json"].read_text())
        for key in RESUME_KEYS:
            if saved.get(key) != config.get(key):
                raise RuntimeError(f"Resume configuration differs on {key}")
        state = torch.load(paths["last.pt"], map_location="cpu", weights_only=False)
        load_weights(model, state)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_dice = state["epoch"] + 1, state["best_val_dice"]
        config = state["config"]
        print(
            f"Resumed after epoch {state['epoch']} (best validation Dice {best_dice:.4f})"
        )
    else:
        paths["config.json"].write_text(json.dumps(config, indent=2))
        with paths["metrics.csv"].open("w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", *lr_columns, "val_mean_dice", "epoch_seconds"]
            )

    model.train()
    for epoch in range(start_epoch, args.epochs):
        start = time.time()
        losses, lrs = train_one_epoch(
            loader,
            model,
            lambda logits, mask: [loss_fn(logits, mask)],
            optimizer,
            scaler,
            base_lrs,
            epoch,
            args,
        )
        print_peak_gpu_memory(f"epoch {epoch + 1} training", device)

        val_dice = float("nan")
        last_epoch = epoch + 1 == args.epochs
        if not args.skip_validation and (
            (epoch + 1) % args.val_every == 0 or last_epoch
        ):
            val_dice = validate(model, val_set, args)
            print_peak_gpu_memory(f"epoch {epoch + 1} validation", device)
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(
                    {
                        **weights(model),
                        "epoch": epoch,
                        "val_mean_dice": val_dice,
                        "config": config,
                    },
                    paths["best.pt"],
                )

        seconds = time.time() - start
        with paths["metrics.csv"].open("a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, float(losses[0]), *lrs, val_dice, round(seconds, 1)]
            )
        print(
            f"epoch {epoch + 1}/{args.epochs}  loss {losses[0]:.4f}  "
            f"val Dice {val_dice:.4f}  ({seconds:.0f}s)",
            flush=True,
        )
        torch.save(
            {
                **weights(model),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_val_dice": best_dice,
                "config": config,
            },
            paths["last.pt"],
        )
    print(f"Done. Best validation mean Dice: {best_dice:.4f} ({paths['best.pt']})")
