"""Whole-volume prediction and evaluation.

Volumes are predicted with a sliding window: overlapping patches are run
through the model and their logits are blended with a Gaussian weight that
favours patch centres (as in nnU-Net). If a volume fits in one patch, this
is a single forward pass.

Evaluation follows the preprocessing convention: label -1 marks background
outside the image signal, so it is mapped back to 0 before computing
metrics (the network is trained to predict background there). Metrics are
computed in the preprocessed space (1 mm, cropped).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.metrics.segmentation_metrics import evaluate_segmentation


def _gaussian_weight(
    patch_size: tuple[int, int, int], sigma_scale: float = 0.125
) -> torch.Tensor:
    """Gaussian importance map, maximal at the patch centre."""
    axes = []
    for size in patch_size:
        coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
        sigma = size * sigma_scale
        axes.append(torch.exp(-(coords**2) / (2 * sigma**2)))
    weight = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    weight = weight / weight.max()
    return weight.clamp(min=1e-3)


def _starts(dim: int, patch: int, step: int) -> list[int]:
    """Window start positions covering [0, dim) with the last window flush."""
    if dim <= patch:
        return [0]
    starts = list(range(0, dim - patch + 1, step))
    if starts[-1] != dim - patch:
        starts.append(dim - patch)
    return starts


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    image: torch.Tensor,
    patch_size: tuple[int, int, int],
    num_classes: int,
    overlap: float = 0.5,
    device: str | torch.device = "cuda",
    use_amp: bool = True,
) -> torch.Tensor:
    """Sliding-window logits for one volume.

    Args:
        model: Segmentation network, (B, 1, d, h, w) -> (B, K, d, h, w).
        image: (1, D, H, W) MRI volume (CPU or GPU).
        patch_size: Window size; each entry must be a multiple of the model's
            ``size_divisor`` (16 for the default classic U-Net).
        num_classes: K.
        overlap: Fraction of overlap between neighbouring windows.
        device: Inference device; the model must already be placed on it.
        use_amp: Enable mixed precision on CUDA.

    Returns:
        (K, D, H, W) float32 logits on CPU.
    """
    divisor = getattr(model, "size_divisor", 1)
    if any(p % divisor for p in patch_size):
        raise ValueError(f"Each patch dimension must be a multiple of {divisor}")

    model.eval()
    device = torch.device(device)
    spatial = tuple(image.shape[1:])

    # Pad up to at least one patch per axis (zeros = background intensity).
    # The volume is centred in the padding, as SSL3DDataset does for training
    # patches, so a brain smaller than the patch sits where the model saw it.
    padded = tuple(max(s, p) for s, p in zip(spatial, patch_size))
    offset = tuple((p - s) // 2 for s, p in zip(spatial, padded))
    inside = tuple(slice(o, o + s) for o, s in zip(offset, spatial))
    volume = torch.zeros((1, 1, *padded), dtype=torch.float32)
    volume[(0, slice(None), *inside)] = image.float().cpu()

    weight = _gaussian_weight(patch_size).to(device)
    logits_sum = torch.zeros((num_classes, *padded), dtype=torch.float32, device=device)
    weight_sum = torch.zeros(padded, dtype=torch.float32, device=device)

    steps = [max(1, int(p * (1 - overlap))) for p in patch_size]
    amp = use_amp and device.type == "cuda"
    for z in _starts(padded[0], patch_size[0], steps[0]):
        for y in _starts(padded[1], patch_size[1], steps[1]):
            for x in _starts(padded[2], patch_size[2], steps[2]):
                window = (
                    slice(z, z + patch_size[0]),
                    slice(y, y + patch_size[1]),
                    slice(x, x + patch_size[2]),
                )
                patch = volume[(0, slice(None), *window)][None].to(device)
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=amp
                ):
                    out = model(patch)[0].float()
                logits_sum[(slice(None), *window)] += out * weight
                weight_sum[window] += weight

    logits = logits_sum / weight_sum
    return logits[(slice(None), *inside)].cpu()


def predict_segmentation(
    model: nn.Module,
    image: torch.Tensor,
    patch_size: tuple[int, int, int],
    num_classes: int,
    overlap: float = 0.5,
    device: str | torch.device = "cuda",
    use_amp: bool = True,
) -> np.ndarray:
    """Label map (D, H, W) for one volume (argmax of the sliding-window logits).

    No mask is applied: the network itself is trained to predict background
    outside the image signal (label -1), as in nnU-Net. That region is about
    0 after normalisation, but so are many real voxels, so it is not masked
    out by a rule on the image.
    """
    logits = predict_logits(
        model, image, patch_size, num_classes, overlap, device, use_amp
    )
    return logits.argmax(0).numpy().astype(np.int16)


def evaluate_prediction(
    prediction: np.ndarray,
    target: np.ndarray,
    labels: list[int],
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    compute_hd95: bool = True,
) -> dict[str, float]:
    """Dice, VS, HD95 and ASSD per label for one volume.

    Ground-truth -1 (background outside the image signal) is mapped to 0, so
    tissue predicted there counts as a false positive.

    Returns:
        Per-label metrics and mean foreground Dice for checkpoint selection.
    """
    target = np.where(target == -1, 0, target)
    by_label = evaluate_segmentation(
        prediction, target, labels, spacing, compute_distances=compute_hd95
    )
    results = {
        f"{metric}_{label}": value
        for label, metrics in by_label.items()
        for metric, value in metrics.items()
    }
    results["mean_dice"] = float(
        np.nanmean([results[f"dice_{label}"] for label in labels])
    )
    return results
