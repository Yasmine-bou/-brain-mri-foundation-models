"""Evaluation metrics for 3D brain MRI segmentation.

Computes per-class Dice, volume similarity (VS), HD95 and average symmetric
surface distance (ASSD) for FeTA and BOBs segmentations.
"""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice_score(
    pred: np.ndarray,
    target: np.ndarray,
    label: int,
    ignore_index: int = -1,
) -> float:
    """Compute the Dice coefficient for one segmentation class.

    Voxels with the ignore label in the ground truth are excluded.

    Args:
        pred: Predicted segmentation with integer class labels.
        target: Ground-truth segmentation with the same shape as pred.
        label: Class ID to evaluate.
        ignore_index: Ground-truth label to exclude (default: -1).

    Returns:
        Dice score between 0 and 1, or NaN if the class is absent
        from both valid segmentations.
    """
    if pred.shape != target.shape:
        raise ValueError("Prediction and target shapes must match.")

    valid = target != ignore_index

    pred_mask = (pred == label) & valid
    target_mask = (target == label) & valid

    intersection = np.logical_and(pred_mask, target_mask).sum()
    total = pred_mask.sum() + target_mask.sum()

    if total == 0:
        return float("nan")

    return float(2 * intersection / total)


def surface_distances(
    pred: np.ndarray,
    target: np.ndarray,
    label: int,
    spacing: tuple[float, ...],
    ignore_index: int = -1,
) -> np.ndarray:
    """Pool nearest boundary distances in both directions, in millimeters."""
    if pred.shape != target.shape:
        raise ValueError("Prediction and target shapes must match.")

    if len(spacing) != pred.ndim or any(s <= 0 or not np.isfinite(s) for s in spacing):
        raise ValueError("Invalid voxel spacing.")

    if np.any(target == ignore_index):
        raise ValueError(
            "Surface distances require a full-volume mask without ignored voxels. "
            "Do not evaluate directly on padded patches."
        )

    pred_mask = pred == label
    target_mask = target == label

    if not pred_mask.any() and not target_mask.any():
        return np.array([np.nan])

    if not pred_mask.any() or not target_mask.any():
        return np.array([np.inf])

    # Outside the joint bounding box both masks are background. Cropping here
    # preserves the surfaces and their distances while shrinking the transforms.
    union = pred_mask | target_mask
    bounds = []
    for axis in range(union.ndim):
        other_axes = tuple(i for i in range(union.ndim) if i != axis)
        occupied = np.flatnonzero(union.any(axis=other_axes))
        bounds.append(slice(occupied[0], occupied[-1] + 1))
    pred_mask = pred_mask[tuple(bounds)]
    target_mask = target_mask[tuple(bounds)]

    # Extract boundaries and measure distances in physical units (mm).
    pred_boundary = pred_mask & ~binary_erosion(pred_mask)
    target_boundary = target_mask & ~binary_erosion(target_mask)

    dist_to_target = distance_transform_edt(~target_boundary, sampling=spacing)
    dist_to_pred = distance_transform_edt(~pred_boundary, sampling=spacing)

    return np.concatenate(
        [
            dist_to_target[pred_boundary],
            dist_to_pred[target_boundary],
        ]
    )


def hd95_score(pred, target, label, spacing, ignore_index=-1) -> float:
    """Return the pooled 95th percentile, NaN for both empty or Inf for one empty."""
    distances = surface_distances(pred, target, label, spacing, ignore_index)
    return float(distances[0] if distances.size == 1 else np.percentile(distances, 95))


def volume_similarity(prediction, target, label):
    """Return 1 - |pred - truth| / (pred + truth) for class voxel counts."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes must match.")
    predicted = np.count_nonzero(prediction == label)
    reference = np.count_nonzero(target == label)
    total = predicted + reference
    return 1 - abs(predicted - reference) / total if total else float("nan")


def assd_score(prediction, target, label, spacing):
    """Average the pooled nearest-surface distances in both directions."""
    return float(np.mean(surface_distances(prediction, target, label, spacing)))


def evaluate_segmentation(
    pred: np.ndarray,
    target: np.ndarray,
    labels: list[int],
    spacing: tuple[float, ...],
    *,
    compute_distances: bool = True,
) -> dict:
    """Evaluate the standard segmentation metrics for each foreground class.

    Pass full-volume masks with any ignored voxels already resolved. The
    experiment evaluator in src.training.inference handles this conversion.

    Args:
        pred: Predicted segmentation with integer class labels.
        target: Ground-truth segmentation with the same shape as pred.
        labels: Class IDs to evaluate (typically 1-7, excluding background).
        spacing: Voxel spacing in mm.
        compute_distances: Include HD95 and ASSD.

    Returns:
        Dictionary mapping each class ID to its metrics.
    """
    results = {}

    for label in labels:
        results[label] = {
            "dice": dice_score(pred, target, label),
            "vs": volume_similarity(pred, target, label),
        }
        if compute_distances:
            distances = surface_distances(pred, target, label, spacing)
            results[label]["hd95"] = float(
                distances[0] if distances.size == 1 else np.percentile(distances, 95)
            )
            results[label]["assd"] = float(np.mean(distances))

    return results


def summarize_metrics(rows, split):
    """Summarize finite case values and count absent or undefined measurements."""
    summary = {"split": split, "num_cases": len(rows)}
    for key in rows[0]:
        if key == "case_id":
            continue
        values = np.array([float(row[key]) for row in rows])
        finite = values[np.isfinite(values)]
        summary[key] = {
            "mean": float(finite.mean()) if finite.size else None,
            "std": float(finite.std()) if finite.size else None,
            "num_valid": int(finite.size),
            "num_nonfinite": int(values.size - finite.size),
            "num_nan": int(np.isnan(values).sum()),
            "num_inf": int(np.isinf(values).sum()),
        }
    return summary
