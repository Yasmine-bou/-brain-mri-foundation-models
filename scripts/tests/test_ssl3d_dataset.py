"""Check one batch per FeTA and BOBs split with the actual dataset loader.

Run inside the nnSSL environment. The check uses preprocessed data and runs on
CPU. Validation and test patches must be identical when loaded twice.

    python -m scripts.tests.test_ssl3d_dataset --patch-size 160
"""

import argparse
from pathlib import Path

EXPECTED_COUNTS = {
    "feta": {"train": 48, "val": 16, "test": 16},
    "bobs": {"train": 42, "val": 15, "test": 14},
}


def check_batch(batch, dataset_name, split, patch_size, batch_size):
    """Verify tensor shapes, data types, label values and case identifiers."""
    import torch

    from src.datasets.ssl3d_dataset import ALLOWED_LABELS

    images, masks = batch["image"], batch["mask"]
    shape = (patch_size,) * 3
    context = f"{dataset_name}/{split}"
    assert images.shape == (batch_size, 1, *shape), (
        f"{context}: MRI shape {images.shape}"
    )
    assert masks.shape == (batch_size, *shape), f"{context}: mask shape {masks.shape}"
    assert images.dtype == torch.float32, f"{context}: MRI dtype {images.dtype}"
    assert masks.dtype == torch.int64, f"{context}: mask dtype {masks.dtype}"
    assert bool(torch.isfinite(images).all()), f"{context}: MRI contains NaN or Inf"
    labels = set(torch.unique(masks).tolist())
    assert labels <= ALLOWED_LABELS, f"{context}: unexpected labels {labels}"
    assert len(batch["case_id"]) == batch_size, f"{context}: missing case identifiers"
    print(f"{context}: {batch_size} sample(s), labels {sorted(labels)}", flush=True)


def main():
    """Validate the fixed splits and deterministic center cropping."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preprocessed-root", type=Path, default=Path("data/nnUNet_preprocessed")
    )
    parser.add_argument(
        "--patch-size", type=int, default=160, help="Cubic patch edge in voxels."
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Samples in the inspected batch."
    )
    args = parser.parse_args()
    if args.patch_size <= 0 or args.batch_size <= 0:
        parser.error("--patch-size and --batch-size must be positive")

    import torch
    from torch.utils.data import DataLoader

    from src.datasets.ssl3d_dataset import SSL3DDataset

    for dataset_name, splits in EXPECTED_COUNTS.items():
        for split, count in splits.items():
            dataset = SSL3DDataset(
                args.preprocessed_root, dataset_name, split, args.patch_size
            )
            assert len(dataset) == count, (
                f"{dataset_name}/{split}: expected {count} cases, got {len(dataset)}"
            )
            batch = next(iter(DataLoader(dataset, batch_size=args.batch_size)))
            check_batch(
                batch, dataset_name, split, args.patch_size, min(args.batch_size, count)
            )
            if split != "train":
                repeat = dataset[0]
                for key in ("image", "mask"):
                    assert torch.equal(repeat[key], batch[key][0]), (
                        f"{dataset_name}/{split}: repeated center crop differs for {key}"
                    )
    print("All SSL3DDataset checks passed.", flush=True)


if __name__ == "__main__":
    main()
