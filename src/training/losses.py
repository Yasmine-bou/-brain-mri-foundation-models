"""Segmentation loss: cross-entropy + soft Dice

Cross-entropy is computed per voxel; the soft Dice term counters class
imbalance (small tissues such as the brainstem).

Note on label -1: in the preprocessed data, -1 marks background outside the
image signal. It must be trained as background (mapped to 0 before the
loss, as nnU-Net does); ignoring it lets the network predict tissue in more
than half of each volume.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DiceCELoss(nn.Module):
    """Segmentation loss = cross-entropy + dice_weight * (1 - soft Dice).

    The two terms:
        Cross-entropy: for every voxel, how confident the network is in the
            correct class, averaged over all voxels. Large classes (background,
            white matter) dominate it, because they have the most voxels.
        Soft Dice: overlap between the predicted probabilities and the true
            mask, computed separately for each tissue (classes 1..K-1, not
            background) and then averaged. Every tissue weighs the same, so
            small ones (e.g. brainstem) matter as much as large ones.
            "Soft" = it uses probabilities instead of hard labels, so it can
            be differentiated. Each class's Dice is computed over all patches
            of the batch together ("batch Dice", as in nnU-Net).

    A perfect prediction gives 0 + (1 - 1) = 0.

    Args:
        ignore_index: A label whose voxels are left out of both terms.
            Default None: every voxel counts (what we want; label -1 is
            mapped to 0 before the loss).
        smooth: Tiny number added to the Dice fraction, so it never divides
            by 0 when a tissue is absent from the batch.
        dice_weight: How much the Dice term counts relative to
            cross-entropy (1.0 = equally).
    """

    def __init__(
        self,
        ignore_index: int | None = None,
        smooth: float = 1e-5,
        dice_weight: float = 1.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, K, D, H, W) raw class scores.
            target: (B, D, H, W) integer labels in {0, ..., K-1}
        """
        logits = logits.float()  # stable under mixed precision
        num_classes = logits.shape[1]

        if self.ignore_index is None:
            ce = F.cross_entropy(logits, target)
            valid_f = torch.ones_like(target, dtype=torch.float32).unsqueeze(1)
        else:
            valid = target != self.ignore_index
            if not valid.any():
                return logits.sum() * 0.0  # nothing to learn from
            ce = F.cross_entropy(logits, target, ignore_index=self.ignore_index)
            valid_f = valid.unsqueeze(1).float()

        probs = logits.softmax(dim=1) * valid_f
        onehot = F.one_hot(target.clamp(min=0), num_classes)  # (B, D, H, W, K)
        onehot = onehot.permute(0, 4, 1, 2, 3).float() * valid_f  # (B, K, D, H, W)

        dims = (0, 2, 3, 4)
        intersection = (probs * onehot).sum(dims)
        denominator = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)

        return ce + self.dice_weight * (1 - dice[1:].mean())
