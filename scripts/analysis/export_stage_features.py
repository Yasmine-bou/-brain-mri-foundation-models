"""Export voxel features of a frozen encoder, for a geometric analysis of the latent space.

For each validation volume, the whole volume goes through one encoder and the
feature vector of sampled voxels is saved at the chosen stages, with the
tissue of each voxel. The point clouds are small (a few tens of thousands of
points) and can be analysed anywhere, e.g. with implicit manifold diffusion.

Three encoders, all with the ResEncL architecture:
    random      random weights (as in model B; same seed)
    pretrained  SSL3D weights (as in model C)
    finetuned   the encoder of model D after fine-tuning (needs D's best.pt)

The sampled positions depend only on the ground truth and the seed, never on
the encoder, so the three point clouds describe the *same voxels* and can be
compared point by point.

A feature at stage s summarises a block of 2**s voxels per axis. Only
"pure" blocks are sampled: blocks where one class covers at least --purity of
the voxels, so that each point has a clear tissue label (boundary blocks are
left out). Only the validation split is used: the test set stays untouched.

Run from the repository root, on a GPU node (inside the container):
    python -m scripts.analysis.export_stage_features --encoder pretrained
    python -m scripts.analysis.export_stage_features --encoder random
    python -m scripts.analysis.export_stage_features --encoder finetuned \\
        --finetuned-checkpoint <D run>/best.pt

Output, one file per stage: <out-dir>/<dataset>_<encoder>_stage<s>.npz with
    features  (N, C) float16   feature vectors
    labels    (N,)   int8      class of each point (0 = background, 1..7 tissues)
    case_id   (N,)   str       volume of each point
    coords    (N, 3) int16     position at the stage's resolution
    purity    (N,)   float16   fraction of the block covered by the label
and the metadata encoder, dataset, split, stage, stride, seed, purity_threshold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets.ssl3d_dataset import SSL3DDataset
from src.models.frozen_resencl import DEFAULT_CHECKPOINT
from src.models.frozen_resencl_encoder import make_frozen_encoder
from src.training.engine import NUM_CLASSES, ROOT


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the encoder, the stages and the sampling options."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--preprocessed-root", type=Path, default=ROOT / "data/nnUNet_preprocessed"
    )
    p.add_argument("--dataset", choices=["feta", "bobs"], default="feta")
    p.add_argument("--split", choices=["train", "val"], default="val")
    p.add_argument(
        "--encoder", choices=["random", "pretrained", "finetuned"], required=True
    )
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="SSL3D weights.")
    p.add_argument(
        "--finetuned-checkpoint",
        type=Path,
        help="best.pt of model D (--encoder finetuned).",
    )
    p.add_argument(
        "--encoder-seed", type=int, default=42, help="Random encoder seed (as in B)."
    )
    p.add_argument(
        "--stages",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Encoder stages to export.",
    )
    p.add_argument(
        "--points-per-class",
        type=int,
        default=300,
        help="Per volume and class, at most.",
    )
    p.add_argument(
        "--include-background", action="store_true", help="Also sample class 0."
    )
    p.add_argument("--purity", type=float, default=0.9, help="Minimum block purity.")
    p.add_argument("--seed", type=int, default=0, help="Seed of the voxel sampling.")
    p.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Use only the first N (smoke tests).",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs/stage_features")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.encoder == "finetuned" and args.finetuned_checkpoint is None:
        p.error("--encoder finetuned needs --finetuned-checkpoint")
    return args


def build_encoder(args: argparse.Namespace) -> torch.nn.Module:
    """The requested encoder, frozen and in eval mode."""
    if args.encoder == "pretrained":
        return make_frozen_encoder("pretrained", args.checkpoint)
    encoder = make_frozen_encoder("random", seed=args.encoder_seed)
    if args.encoder == "finetuned":
        state = torch.load(
            args.finetuned_checkpoint, map_location="cpu", weights_only=False
        )
        if "encoder" not in state:
            raise RuntimeError(
                f"No fine-tuned encoder weights in {args.finetuned_checkpoint}"
            )
        encoder.load_state_dict(state["encoder"], strict=True)
    return encoder.eval()


def pad_to_multiple(
    image: torch.Tensor, multiple: int
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Zero-pad a (1, D, H, W) volume, centred, to a multiple of ``multiple``.

    Returns the padded (1, 1, D', H', W') tensor and the offset of the volume in it.
    """
    spatial = image.shape[1:]
    padded = [-(-s // multiple) * multiple for s in spatial]
    offset = tuple((p - s) // 2 for s, p in zip(spatial, padded))
    volume = torch.zeros((1, 1, *padded), dtype=torch.float32)
    volume[(0, 0, *(slice(o, o + s) for o, s in zip(offset, spatial)))] = image[
        0
    ].float()
    return volume, offset


def block_labels(
    target: torch.Tensor, offset: tuple[int, ...], padded: tuple[int, ...], stride: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Majority class and its fraction for every stride-sized block.

    The ground truth is placed in the padded frame (padding counts as background,
    as in training) and averaged over blocks that match the feature grid.
    """
    frame = torch.zeros(padded, dtype=torch.long)
    frame[tuple(slice(o, o + s) for o, s in zip(offset, target.shape))] = target
    onehot = F.one_hot(frame, NUM_CLASSES).permute(3, 0, 1, 2)[None].float()
    fractions = F.avg_pool3d(onehot, stride, stride)[0] if stride > 1 else onehot[0]
    purity, label = fractions.max(0)
    return label, purity


def main(argv: list[str] | None = None) -> None:
    """Sample pure blocks of every validation volume and save their features per stage."""
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    encoder = build_encoder(args).to(device)
    # Stride of every stage, read from a test input (same as in LayerProbes).
    with torch.no_grad():
        test = encoder(torch.zeros(1, 1, 64, 64, 64, device=device))
    strides = [64 // f.shape[2] for f in test]
    divisor = max(strides)
    if max(args.stages) >= len(strides):
        raise ValueError(
            f"The encoder has {len(strides)} stages (0..{len(strides) - 1})"
        )

    dataset = SSL3DDataset(
        args.preprocessed_root,
        args.dataset,
        args.split,
        patch_size=None,
        sampling="center",
    )
    count = (
        len(dataset) if args.max_cases is None else min(args.max_cases, len(dataset))
    )
    classes = list(range(0 if args.include_background else 1, NUM_CLASSES))
    collected = {
        s: {"features": [], "labels": [], "case_id": [], "coords": [], "purity": []}
        for s in args.stages
    }

    for index in range(count):
        sample = dataset[index]
        case_id = sample["case_id"]
        target = sample["mask"].clamp(min=0).long()  # -1 (no signal) is background
        volume, offset = pad_to_multiple(sample["image"], divisor)
        with torch.no_grad():
            features = encoder(volume.to(device))

        for stage in args.stages:
            label, purity = block_labels(
                target, offset, tuple(volume.shape[2:]), strides[stage]
            )
            stage_features = features[stage][0].float().cpu()  # (C, d, h, w)
            # Seeded per volume and stage only: identical positions for every encoder.
            rng = np.random.default_rng([args.seed, index, stage])
            for cls in classes:
                candidates = torch.nonzero(
                    (label == cls) & (purity >= args.purity)
                ).numpy()
                if len(candidates) == 0:
                    continue
                chosen = candidates[
                    rng.choice(
                        len(candidates),
                        min(args.points_per_class, len(candidates)),
                        replace=False,
                    )
                ]
                z, y, x = chosen.T
                bucket = collected[stage]
                bucket["features"].append(
                    stage_features[:, z, y, x].T.numpy().astype(np.float16)
                )
                bucket["labels"].append(np.full(len(chosen), cls, dtype=np.int8))
                bucket["case_id"].append(np.full(len(chosen), case_id))
                bucket["coords"].append(chosen.astype(np.int16))
                bucket["purity"].append(purity[z, y, x].numpy().astype(np.float16))
        print(f"{case_id}: done ({index + 1}/{count})", flush=True)

    for stage, bucket in collected.items():
        if not bucket["labels"]:
            print(
                f"stage {stage}: no block reaches purity {args.purity}, nothing saved "
                f"(try a shallower stage or a lower --purity)"
            )
            continue
        path = args.out_dir / f"{args.dataset}_{args.encoder}_stage{stage}.npz"
        np.savez_compressed(
            path,
            **{key: np.concatenate(values) for key, values in bucket.items()},
            encoder=args.encoder,
            dataset=args.dataset,
            split=args.split,
            stage=stage,
            stride=strides[stage],
            seed=args.seed,
            purity_threshold=args.purity,
        )
        values, counts = np.unique(np.concatenate(bucket["labels"]), return_counts=True)
        print(
            f"stage {stage} (stride {strides[stage]}): {counts.sum()} points, "
            f"{bucket['features'][0].shape[1]} features, points per class "
            f"{dict(zip(values.tolist(), counts.tolist()))} -> {path}"
        )


if __name__ == "__main__":
    main()
