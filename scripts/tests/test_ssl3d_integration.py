"""Check that FeTA and BOBs validation patches run through both frozen encoders.

Run in the project's GPU-enabled nnSSL environment. The check combines the
dataset and encoder assertions on one real validation patch per dataset.

    python -m scripts.tests.test_ssl3d_integration --checkpoint PATH_TO_CHECKPOINT
"""

import argparse
from pathlib import Path

from scripts.tests.test_frozen_encoder import check_encoder
from scripts.tests.test_ssl3d_dataset import check_batch


def main():
    """Run the dataset-to-encoder checks on CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preprocessed-root", type=Path, default=Path("data/nnUNet_preprocessed")
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Original SSL3D encoder initializer.",
    )
    parser.add_argument(
        "--patch-size", type=int, default=160, help="Cubic patch edge, divisible by 32."
    )
    args = parser.parse_args()
    if args.patch_size <= 0 or args.patch_size % 32:
        parser.error("--patch-size must be a positive multiple of 32")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    import torch
    from torch.utils.data import DataLoader

    from src.datasets.ssl3d_dataset import SSL3DDataset

    if not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use the GPU-enabled nnSSL environment.")
    for name in ("feta", "bobs"):
        dataset = SSL3DDataset(args.preprocessed_root, name, "val", args.patch_size)
        batch = next(iter(DataLoader(dataset, batch_size=1)))
        check_batch(batch, name, "val", args.patch_size, 1)
        image = batch["image"].to("cuda")
        for mode in ("pretrained", "random"):
            check_encoder(mode, image, args.checkpoint)
            torch.cuda.empty_cache()
        del image
    print("All SSL3D integration checks passed.", flush=True)


if __name__ == "__main__":
    main()
