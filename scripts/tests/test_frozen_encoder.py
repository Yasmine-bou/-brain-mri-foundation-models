"""Smoke-test both frozen ResEncL initializations on a synthetic MRI patch.

Run in the project's nnSSL environment with the original SSL3D initializer:
    python -m scripts.tests.test_frozen_encoder --checkpoint PATH_TO_CHECKPOINT
"""

import argparse
from pathlib import Path

CHANNELS = (32, 64, 128, 256, 320, 320)


def check_encoder(mode, image, checkpoint):
    """Check encoder freezing, evaluation mode and all six feature scales."""
    import torch

    from src.models.frozen_resencl_encoder import make_frozen_encoder

    encoder = make_frozen_encoder(
        mode, checkpoint_path=checkpoint if mode == "pretrained" else None
    ).to(image.device)
    assert not encoder.training, f"{mode}: encoder must be in eval mode"
    assert not any(p.requires_grad for p in encoder.parameters()), (
        f"{mode}: encoder parameters must be frozen"
    )

    on_cuda = image.device.type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(image.device)
    with torch.inference_mode():
        features = encoder(image)

    assert isinstance(features, (tuple, list)) and len(features) == len(CHANNELS), (
        f"{mode}: expected six multiscale feature maps"
    )
    for level, (feature, channels) in enumerate(zip(features, CHANNELS)):
        expected = (
            image.shape[0],
            channels,
            *(size // 2**level for size in image.shape[2:]),
        )
        assert tuple(feature.shape) == expected, (
            f"{mode} level {level}: expected {expected}, got {tuple(feature.shape)}"
        )
        assert bool(torch.isfinite(feature).all()), f"{mode} level {level}: NaN or Inf"

    if on_cuda:
        peak = torch.cuda.max_memory_allocated(image.device) / 1024**3
        print(f"{mode}: passed (peak allocated GPU memory: {peak:.2f} GiB)", flush=True)
    else:
        print(f"{mode}: passed", flush=True)


def main():
    """Run the encoder check without loading any project data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Original SSL3D encoder initializer.",
    )
    parser.add_argument(
        "--device", default="cuda", help="PyTorch device (default: cuda)."
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA unavailable. Use the GPU-enabled nnSSL environment or --device cpu."
        )
    generator = torch.Generator().manual_seed(0)
    image = torch.randn(1, 1, 96, 96, 96, generator=generator).to(device)
    for mode in ("pretrained", "random"):
        check_encoder(mode, image, args.checkpoint)


if __name__ == "__main__":
    main()
