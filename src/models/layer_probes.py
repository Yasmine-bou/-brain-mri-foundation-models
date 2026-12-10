"""Linear probes on every stage of a frozen ResEncL encoder.

Question: which encoder stage holds the most segmentation information, and
does SSL3D pretraining change that? For each of the encoder's stages, a
*linear* classifier (a 1x1x1 convolution) predicts the tissue of every voxel
from that stage's features alone. Its logits are upsampled (trilinearly) to
the input size. The encoder is frozen, so the probes are independent: they
are trained together, in one run, by summing their losses.

A linear probe can only read out what the features already make linearly
separable, so a higher probe Dice means more directly usable information at
that stage. Deep stages have a coarse resolution (up to 32x downsampled),
which limits their Dice on its own: see ``resolution_ceiling``.

Following the MAE linear-probing protocol, each probe starts with a
non-learnable BatchNorm, so that the scale of the features (very different
between random and pretrained encoders) does not decide the result. At test
time it is a fixed affine map, so the probe stays linear.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LayerProbes(nn.Module):
    """A frozen encoder with one linear probe per stage.

    Args:
        encoder: Frozen encoder; ``encoder(x)`` returns one feature map per
            stage, shallowest first.
        num_classes: Number of output classes (background + tissues).
        input_size: Size of a test input used once to read the number of
            channels and the downsampling factor of each stage.
    """

    def __init__(
        self, encoder: nn.Module, num_classes: int, input_size: int = 64
    ) -> None:
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        with torch.no_grad():
            features = self.encoder(
                torch.zeros(1, 1, input_size, input_size, input_size)
            )
        self.channels = [f.shape[1] for f in features]
        self.strides = [input_size // f.shape[2] for f in features]
        self.num_classes = num_classes
        self.probes = nn.ModuleList(
            nn.Sequential(nn.BatchNorm3d(c, affine=False), nn.Conv3d(c, num_classes, 1))
            for c in self.channels
        )
        # Inputs must be divisible by the coarsest stage (used by the sliding window).
        self.size_divisor = max(self.strides)

    @property
    def num_stages(self) -> int:
        return len(self.probes)

    def train(self, mode: bool = True) -> "LayerProbes":
        """Switch train/eval mode; the encoder always stays in eval mode."""
        super().train(mode)
        self.encoder.eval()
        return self

    def stage_logits(self, x: torch.Tensor) -> list[torch.Tensor]:
        """(B, 1, D, H, W) -> one (B, K, D, H, W) logit map per stage."""
        with torch.no_grad():
            features = self.encoder(x)
        return [
            F.interpolate(
                probe(f), size=x.shape[2:], mode="trilinear", align_corners=False
            )
            for probe, f in zip(self.probes, features)
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """All stages stacked along the channels: (B, num_stages * K, D, H, W).

        This lets the standard sliding-window inference predict every stage
        in a single pass; split the result with ``torch.chunk(.., num_stages)``.
        """
        return torch.cat(self.stage_logits(x), dim=1)


def resolution_ceiling(
    target: torch.Tensor, stride: int, num_classes: int
) -> torch.Tensor:
    """Best label map a probe could produce at a stage's resolution.

    The one-hot ground truth is averaged over ``stride``-sized blocks (the
    resolution of the stage) and upsampled back like the probe's logits. Its
    Dice tells how much is lost to the resolution alone, whatever the features.

    Args:
        target: (D, H, W) integer labels in 0..K-1.
    Returns:
        (D, H, W) label map.
    """
    if stride == 1:
        return target
    onehot = F.one_hot(target.long(), num_classes).permute(3, 0, 1, 2)[None].float()
    coarse = F.avg_pool3d(onehot, stride, stride, ceil_mode=True)
    fine = F.interpolate(
        coarse, size=target.shape, mode="trilinear", align_corners=False
    )
    return fine[0].argmax(0)
