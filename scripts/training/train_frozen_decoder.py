"""Train a decoder on a frozen SSL3D encoder (pretrained or random) on FeTA/BOBs.

Research question: how much of the segmentation can be read out of a frozen
encoder, and does SSL3D pretraining reduce the number of labelled brains needed?
Two encoders with the same ResEncL architecture are compared (``--encoder
pretrained`` vs ``--encoder random``); only the decoder is trained
(``src/models/frozen_encoder_decoder.py``).

Everything except the model follows the training recipe of the from-scratch
U-Net baseline (``scripts/training/train_unet.py``) so that all models are
trained and evaluated the same way: foreground-oversampled 160^3 patches,
nnU-Net's default augmentation, cross-entropy + soft Dice with label -1 trained
as background, AdamW at 1e-4 with a poly schedule, sliding-window validation on
the full volumes, and the checkpoint with the best validation mean Dice kept.
The training subjects are chosen exactly as in ``train_unet.py``, so the same
``--num-train-subjects`` and ``--subset-seed`` give the same subjects.

Run from the repository root, on a GPU node:
    python -m scripts.training.train_frozen_decoder --encoder pretrained \
        --num-train-subjects 10 --subset-seed 0 --seed 0 --run-name pretrained_n10_seed0

Quick check (about one minute of training):
    python -m scripts.training.train_frozen_decoder --encoder random \
        --epochs 1 --iterations-per-epoch 3 --val-every 1 --skip-final-eval \
        --run-name dryrun

Outputs (in --output-dir/<run-name>/):
    config.json    all arguments, the training case IDs and the code version
    metrics.csv    one row per epoch (loss, learning rate, validation Dice)
    last.pt        latest decoder checkpoint (for --resume)
    best.pt        decoder checkpoint with the best validation mean Dice
    results.json   Dice and HD95 of best.pt on --final-split (unless skipped)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from scripts.training.train_unet import (
    FOREGROUND_LABELS,
    NUM_CLASSES,
    ROOT,
    git_commit,
    poly_lr,
    set_seed,
    validate,
)
from src.datasets.ssl3d_dataset import DATASET_IDS, SSL3DDataset
from src.models.frozen_encoder_decoder import DEFAULT_CHECKPOINT, FrozenEncoderDecoder
from src.training.inference import evaluate_prediction, predict_segmentation
from src.training.losses import DiceCELoss
from src.training.nnunet_augmentation import (
    NnUNetAugmentedDataset,
    nnunet_training_transforms,
    seed_worker,
    use_mask_for_norm_from_plans,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line (``argv=None`` uses ``sys.argv``) and check the patch size."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Data
    p.add_argument(
        "--preprocessed-root", type=Path, default=ROOT / "data/nnUNet_preprocessed"
    )
    p.add_argument("--dataset", choices=["feta", "bobs"], default="feta")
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
        "--encoder",
        choices=["pretrained", "random"],
        required=True,
        help="Weights of the frozen encoder.",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help="SSL3D checkpoint (used by --encoder pretrained).",
    )

    # Training (defaults = team recipe, as in train_unet.py)
    p.add_argument("--patch-size", type=int, default=160, help="Cubic patch size.")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--iterations-per-epoch", type=int, default=250)
    p.add_argument(
        "--lr", type=float, default=1e-4, help="Initial AdamW learning rate."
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
    p.add_argument(
        "--seed", type=int, default=0, help="Decoder initialisation and training seed."
    )

    # Validation and outputs
    p.add_argument("--val-every", type=int, default=10, help="Validate every N epochs.")
    p.add_argument("--val-overlap", type=float, default=0.5)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/frozen_decoder")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument(
        "--resume", action="store_true", help="Continue from last.pt of this run."
    )
    p.add_argument(
        "--final-split",
        choices=["val", "test"],
        default="val",
        help="Split on which best.pt is scored at the end (use test only once, "
        "when the experiments are final).",
    )
    p.add_argument(
        "--skip-final-eval",
        action="store_true",
        help="Skip the final Dice/HD95 evaluation.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = p.parse_args(argv)
    divisor = 2**5  # ResEncL has 6 stages, i.e. 5 downsamplings
    if args.patch_size % divisor:
        p.error(f"--patch-size must be a multiple of {divisor}")
    return args


@torch.no_grad()
def final_evaluation(
    model: FrozenEncoderDecoder, args: argparse.Namespace, split: str
) -> dict[str, float]:
    """Mean Dice and HD95 per foreground class over all volumes of a split."""
    dataset = SSL3DDataset(
        args.preprocessed_root, args.dataset, split, patch_size=None, sampling="center"
    )
    patch = (args.patch_size,) * 3
    model.eval()
    per_case = []
    for i in range(len(dataset)):
        sample = dataset[i]
        prediction = predict_segmentation(
            model,
            sample["image"],
            patch,
            NUM_CLASSES,
            args.val_overlap,
            args.device,
            not args.no_amp,
        )
        per_case.append(
            evaluate_prediction(prediction, sample["mask"].numpy(), FOREGROUND_LABELS)
        )

    summary: dict[str, float] = {"num_cases": len(per_case)}
    for key in per_case[0]:
        values = [
            m[key] for m in per_case if np.isfinite(m[key])
        ]  # HD95 is undefined for absent classes
        summary[key] = float(np.mean(values)) if values else float("nan")
    return summary


def main(argv: list[str] | None = None) -> None:
    """Train and evaluate one run; everything is written to ``--output-dir/<run-name>/``.

    Steps: build the training subset and the validation set (stop if a subject is
    in both), build the frozen-encoder model, optionally resume from ``last.pt``,
    train for ``--epochs`` epochs while validating every ``--val-every`` epochs
    (the best decoder is kept in ``best.pt``), check that the encoder weights did
    not change, then score ``best.pt`` on ``--final-split`` and write ``results.json``.

    With ``--resume`` on a finished run the training loop is skipped, so only the
    final evaluation runs: this is how ``best.pt`` is scored on the test split.
    """
    args = parse_args(argv)
    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    amp = (not args.no_amp) and device.type == "cuda"

    # ------------------------------------------------------------- data
    train_set = SSL3DDataset(
        args.preprocessed_root,
        args.dataset,
        "train",
        patch_size=args.patch_size,
        sampling="foreground",
        foreground_probability=args.foreground_prob,
    )
    # SSL3DDataset already selects the official training split.
    case_ids = [p.name.removesuffix(".b2nd") for p in train_set.images]

    if args.num_train_subjects is not None:
        if not 1 <= args.num_train_subjects <= len(train_set):
            raise ValueError(f"--num-train-subjects must be in [1, {len(train_set)}]")
        rng = np.random.default_rng(args.subset_seed)
        chosen = sorted(
            rng.choice(len(train_set), args.num_train_subjects, replace=False).tolist()
        )
        train_set = Subset(train_set, chosen)
        case_ids = [case_ids[i] for i in chosen]

    # nnU-Net's training augmentation, applied per sample in the workers.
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
    # Check participant IDs, not individual MRI sessions (important for BOBs).
    train_subjects = {case.split("_")[0] for case in case_ids}
    val_subjects = {p.name.removesuffix(".b2nd").split("_")[0] for p in val_set.images}
    overlap = train_subjects & val_subjects
    if overlap:
        raise RuntimeError(f"Train/validation leakage detected: {sorted(overlap)}")

    # ------------------------------------------------------------- model
    model = FrozenEncoderDecoder(
        args.encoder, args.checkpoint, NUM_CLASSES, decoder_seed=args.seed
    ).to(device)
    if any(p.requires_grad for p in model.encoder.parameters()):
        raise RuntimeError("The encoder must be frozen")
    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = DiceCELoss()  # -1 is mapped to 0 below, so no label is ignored
    total_iterations = args.epochs * args.iterations_per_epoch
    encoder_checksum = model.encoder_checksum()

    start_epoch, best_dice = 0, -1.0
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_decoder_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_dice = state["epoch"] + 1, state["best_val_dice"]
        print(f"Resumed from epoch {state['epoch']} (best val Dice {best_dice:.4f})")

    n_frozen = sum(p.numel() for p in model.encoder.parameters())
    n_trainable = sum(p.numel() for p in params)
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_case_ids": case_ids,
        "git_commit": git_commit(),
        "frozen_parameters": n_frozen,
        "trainable_parameters": n_trainable,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(
        f"{len(case_ids)} training subjects, {len(val_set)} validation volumes; "
        f"{args.encoder} encoder ({n_frozen / 1e6:.1f}M frozen), "
        f"decoder ({n_trainable / 1e6:.1f}M trainable)"
    )

    metrics_path = run_dir / "metrics.csv"
    if not (args.resume and metrics_path.exists()):
        with metrics_path.open("w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "lr", "val_mean_dice", "epoch_seconds"]
            )

    # ------------------------------------------------------------- training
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
            # Label -1 (outside the image signal, padding) is background; the
            # nnU-Net transforms already map it to 0, this is a safeguard.
            mask = batch["mask"].to(device, non_blocking=True).clamp(min=0)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp
            ):
                logits = model(image)
            loss = loss_fn(logits, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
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
                        "decoder": model.decoder_state_dict(),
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
                "decoder": model.decoder_state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_val_dice": best_dice,
                "config": config,
            },
            last_path,
        )

    if model.encoder_checksum() != encoder_checksum:
        raise RuntimeError("The frozen encoder changed during training")
    print("Frozen encoder weights unchanged.")
    print(f"Done. Best validation mean Dice: {best_dice:.4f} ({best_path})")

    # ------------------------------------------------------------- final evaluation
    if not args.skip_final_eval:
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_decoder_state_dict(best["decoder"])
        results = {
            "encoder": args.encoder,
            "dataset": args.dataset,
            "num_train_subjects": len(case_ids),
            "seed": args.seed,
            "subset_seed": args.subset_seed,
            "best_epoch": best["epoch"],
            "best_val_mean_dice": best["val_mean_dice"],
            "final_split": args.final_split,
            "final": final_evaluation(model, args, args.final_split),
        }
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
