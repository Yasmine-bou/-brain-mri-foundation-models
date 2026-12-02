"""Full fine-tuning of the SSL3D ResEncL encoder and decoder.

Uses the same data, augmentations, loss and validation protocol
as the existing frozen-decoder experiments.

Both encoder and decoder are trainable.

Only train/validation data are accessed. Test evaluation is separate.
GPU memory usage is monitored during training and validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from scripts.training.train_unet import (
    NUM_CLASSES,
    ROOT,
    git_commit,
    poly_lr,
    set_seed,
    validate,
)
from src.datasets.ssl3d_dataset import DATASET_IDS, SSL3DDataset
from src.datasets.subset_manifest import load_manifest
from src.models.finetune_encoder_decoder import FinetuneEncoderDecoder
from src.models.frozen_encoder_decoder import DEFAULT_CHECKPOINT
from src.training.losses import DiceCELoss
from src.training.nnunet_augmentation import (
    NnUNetAugmentedDataset,
    nnunet_training_transforms,
    seed_worker,
    use_mask_for_norm_from_plans,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)

    # Data
    p.add_argument(
        "--preprocessed-root",
        type=Path,
        default=ROOT / "data/nnUNet_preprocessed",
    )
    p.add_argument("--dataset", choices=["feta", "bobs"], default="feta")
    p.add_argument("--subset-manifest", type=Path)
    p.add_argument("--num-train-subjects", type=int, default=None)
    p.add_argument("--subset-seed", type=int, default=0)

    # Pretrained model
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)

    # Training
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--iterations-per-epoch", type=int, default=250)

    p.add_argument("--encoder-lr", type=float, default=1e-5)
    p.add_argument("--decoder-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=3e-5)

    p.add_argument("--foreground-prob", type=float, default=0.33)
    p.add_argument("--grad-clip", type=float, default=12.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-amp", action="store_true")

    # Validation and checkpointing
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--val-overlap", type=float, default=0.5)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/finetune",
    )
    p.add_argument("--run-name", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--skip-validation",
        action="store_true",
        help="For technical smoke tests only.",
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = p.parse_args()

    if args.patch_size % 32:
        p.error("ResEncL requires a patch size divisible by 32")

    if args.batch_size < 1 or args.epochs < 1:
        p.error("Batch size and epochs must be positive")

    if args.iterations_per_epoch < 1 or args.val_every < 1:
        p.error("Iterations per epoch and val-every must be positive")

    return args


def save_checkpoint(path, model, epoch, config, **extra):
    """Save both trainable encoder and decoder weights."""
    state = {
        "encoder": {
            k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()
        },
        "decoder": {
            k: v.detach().cpu().clone() for k, v in model.decoder_state_dict().items()
        },
        "epoch": epoch,
        "config": config,
        **extra,
    }

    torch.save(state, path)


def print_gpu_memory(stage: str, device: torch.device) -> None:
    """Print PyTorch peak GPU memory since the last reset."""
    if device.type != "cuda":
        return

    torch.cuda.synchronize(device)

    allocated = torch.cuda.max_memory_allocated(device) / 1024**3
    reserved = torch.cuda.max_memory_reserved(device) / 1024**3

    print(
        f"[GPU MEMORY] {stage} | "
        f"peak allocated={allocated:.2f} GiB | "
        f"peak reserved={reserved:.2f} GiB",
        flush=True,
    )


def main():
    args = parse_args()

    run_dir = args.output_dir / args.run_name
    if args.subset_manifest and (args.num_train_subjects is not None or args.resume):
        raise ValueError(
            "Manifest runs require a fresh run and no --num-train-subjects"
        )
    run_dir.mkdir(parents=True, exist_ok=args.subset_manifest is None)

    set_seed(args.seed)

    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp

    # -------------------------------------------------- data

    train_set = SSL3DDataset(
        args.preprocessed_root,
        args.dataset,
        "train",
        patch_size=args.patch_size,
        sampling="foreground",
        foreground_probability=args.foreground_prob,
    )

    case_ids = [p.name.removesuffix(".b2nd") for p in train_set.images]

    manifest = None
    if args.subset_manifest:
        manifest, chosen = load_manifest(args.subset_manifest, args.dataset, case_ids)
        train_set = Subset(train_set, chosen)
        case_ids = [case_ids[i] for i in chosen]
    elif args.num_train_subjects is not None:
        n = args.num_train_subjects

        if not 1 <= n <= len(train_set):
            raise ValueError("Invalid training subset size")

        rng = np.random.default_rng(args.subset_seed)
        chosen = sorted(rng.choice(len(train_set), n, replace=False).tolist())

        train_set = Subset(train_set, chosen)
        case_ids = [case_ids[i] for i in chosen]

    use_mask_for_norm = use_mask_for_norm_from_plans(
        args.preprocessed_root,
        DATASET_IDS[args.dataset],
    )

    transforms = nnunet_training_transforms(
        (args.patch_size,) * 3,
        NUM_CLASSES,
        use_mask_for_norm,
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
        args.preprocessed_root,
        args.dataset,
        "val",
        patch_size=None,
        sampling="center",
    )

    # Verify train/validation subject independence.
    train_subjects = {case.split("_")[0] for case in case_ids}
    val_subjects = {p.name.removesuffix(".b2nd").split("_")[0] for p in val_set.images}

    if train_subjects & val_subjects:
        raise RuntimeError("Train/validation subject leakage")

    # -------------------------------------------------- model

    model = FinetuneEncoderDecoder(
        checkpoint_path=args.checkpoint,
        num_classes=NUM_CLASSES,
        decoder_seed=args.seed,
    ).to(device)

    # The decoder references the same encoder object.
    # Separate parameters by identity to avoid duplicates.
    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}

    decoder_params = [p for p in model.decoder.parameters() if id(p) not in encoder_ids]

    assert encoder_params and decoder_params
    assert all(p.requires_grad for p in encoder_params)
    assert all(p.requires_grad for p in decoder_params)

    all_params = encoder_params + decoder_params

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": args.encoder_lr,
            },
            {
                "params": decoder_params,
                "lr": args.decoder_lr,
            },
        ],
        weight_decay=args.weight_decay,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = DiceCELoss()

    total_iterations = args.epochs * args.iterations_per_epoch

    n_encoder = sum(p.numel() for p in encoder_params)
    n_decoder = sum(p.numel() for p in decoder_params)

    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model": "ssl3d_full_finetune",
        "train_case_ids": case_ids,
        "training_subset": manifest,
        "git_commit": os.getenv("LABEL_TRAIN_COMMIT") or git_commit(),
        "encoder_parameters": n_encoder,
        "decoder_parameters": n_decoder,
    }

    config_path = run_dir / "config.json"
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    metrics_path = run_dir / "metrics.csv"

    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(last_path)

        old_config = json.loads(config_path.read_text())

        for key in (
            "dataset",
            "patch_size",
            "epochs",
            "iterations_per_epoch",
            "encoder_lr",
            "decoder_lr",
            "seed",
            "checkpoint",
        ):
            if config[key] != old_config[key]:
                raise RuntimeError(f"Resume config mismatch: {key}")

        state = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False,
        )

        model.encoder.load_state_dict(state["encoder"])
        model.load_decoder_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])

        start_epoch = state["epoch"] + 1
        best_dice = state["best_val_dice"]

    else:
        if any(p.exists() for p in (config_path, best_path, last_path, metrics_path)):
            raise FileExistsError("Run directory already contains training outputs")

        start_epoch = 0
        best_dice = -1.0

        config_path.write_text(json.dumps(config, indent=2))

        with metrics_path.open("w", newline="") as f:
            csv.writer(f).writerow(
                [
                    "epoch",
                    "train_loss",
                    "encoder_lr",
                    "decoder_lr",
                    "val_mean_dice",
                    "epoch_seconds",
                ]
            )

    print(
        f"Dataset: {args.dataset}; "
        f"train cases: {len(case_ids)}; "
        f"validation cases: {len(val_set)}",
        flush=True,
    )
    print(
        f"Trainable encoder: {n_encoder / 1e6:.2f}M; decoder: {n_decoder / 1e6:.2f}M",
        flush=True,
    )

    # -------------------------------------------------- training

    for epoch in range(start_epoch, args.epochs):
        model.train()

        start_time = time.time()
        losses = []

        # Reset memory peaks before this epoch's training.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        for step, batch in enumerate(loader):
            iteration = epoch * args.iterations_per_epoch + step

            enc_lr = poly_lr(
                args.encoder_lr,
                iteration,
                total_iterations,
            )
            dec_lr = poly_lr(
                args.decoder_lr,
                iteration,
                total_iterations,
            )

            optimizer.param_groups[0]["lr"] = enc_lr
            optimizer.param_groups[1]["lr"] = dec_lr

            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True).clamp(min=0)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp,
            ):
                logits = model(image)
                loss = loss_fn(logits, mask)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                all_params,
                args.grad_clip,
            )

            scaler.step(optimizer)
            scaler.update()

            losses.append(loss.item())

        # ------------------------------------------------ GPU training memory

        print_gpu_memory(
            f"Epoch {epoch + 1} TRAIN",
            device,
        )

        # -------------------------------------------------- validation

        val_dice = float("nan")

        should_validate = not args.skip_validation and (
            (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs
        )

        if should_validate:
            # Measure validation peaks separately from training.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            val_dice = validate(model, val_set, args)

            print_gpu_memory(
                f"Epoch {epoch + 1} VALIDATION",
                device,
            )

            if not np.isfinite(val_dice):
                raise RuntimeError("Non-finite validation Dice")

            if val_dice > best_dice:
                best_dice = val_dice

                save_checkpoint(
                    best_path,
                    model,
                    epoch,
                    config,
                    val_mean_dice=val_dice,
                )

        seconds = time.time() - start_time

        with metrics_path.open("a", newline="") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    float(np.mean(losses)),
                    enc_lr,
                    dec_lr,
                    val_dice,
                    round(seconds, 1),
                ]
            )

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"loss={np.mean(losses):.4f} | "
            f"val Dice={val_dice:.4f} | "
            f"time={seconds:.0f}s",
            flush=True,
        )

        # Full model + optimizer, for resuming training.
        save_checkpoint(
            last_path,
            model,
            epoch,
            config,
            optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),
            best_val_dice=best_dice,
        )

    print(
        f"Training finished. Best val Dice: {best_dice:.4f}",
        flush=True,
    )

    if best_path.exists():
        print(f"Best checkpoint: {best_path}", flush=True)
    else:
        print(
            "No best.pt: validation was skipped.",
            flush=True,
        )


if __name__ == "__main__":
    main()
