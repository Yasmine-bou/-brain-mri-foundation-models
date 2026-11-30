"""Classic 3D U-Net for brain tissue segmentation, trained from scratch.

A plain (non-residual) 3D U-Net in the style of Çiçek et al. (2016) and
nnU-Net's PlainConvUNet, independent of the SSL3D foundation model.

    input ─► [level 0] ───────────────────────────── skip ──► [up 0] ─► 1×1×1 conv ─► logits
                └─► [level 1] ───────────────── skip ──► [up 1] ─┘
                       └─► ...  ─► [level L-1] (bottleneck) ─┘

Encoder level i:  2 × (3×3×3 conv → InstanceNorm → LeakyReLU); the first conv
                  has stride 2 for i > 0 (downsampling by 2).
Decoder level i:  transposed conv (kernel = stride = 2) from level i+1 to the
                  channels of level i → concatenate with the encoder skip →
                  2 × (3×3×3 conv → InstanceNorm → LeakyReLU).
Output:           1×1×1 conv to the class logits, at input resolution.

With the default channels (32, 64, 128, 256, 320), the input size must be a
multiple of 2**4 = 16 along each axis.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

DEFAULT_CHANNELS: tuple[int, ...] = (32, 64, 128, 256, 320)


class ConvBlock(nn.Sequential):
    """3×3×3 convolution → instance normalisation → LeakyReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=True,
            ),
            nn.InstanceNorm3d(out_channels, eps=1e-5, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )


def conv_stack(
    in_channels: int, out_channels: int, n_convs: int, stride: int = 1
) -> nn.Sequential:
    """``n_convs`` ConvBlocks; only the first one may downsample."""
    blocks = [ConvBlock(in_channels, out_channels, stride)]
    blocks += [ConvBlock(out_channels, out_channels) for _ in range(n_convs - 1)]
    return nn.Sequential(*blocks)


class ClassicUNet(nn.Module):
    """Plain 3D U-Net.

    Args:
        in_channels: Input channels (1: T2-weighted MRI).
        num_classes: Output classes including background (8 for FeTA).
        channels: Feature channels per level, shallowest first.
        n_convs_per_level: Conv blocks per encoder and decoder level.

    Forward:
        (B, in_channels, D, H, W) -> (B, num_classes, D, H, W) logits,
        with D, H, W multiples of ``self.size_divisor``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 8,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        n_convs_per_level: int = 2,
    ) -> None:
        super().__init__()
        if len(channels) < 2:
            raise ValueError("Need at least two levels")
        if n_convs_per_level < 1:
            raise ValueError("n_convs_per_level must be at least 1")

        self.channels = tuple(channels)
        self.size_divisor = 2 ** (len(channels) - 1)

        # Encoder: level 0 at full resolution, each next level halves it.
        self.encoder = nn.ModuleList()
        previous = in_channels
        for level, width in enumerate(self.channels):
            stride = 1 if level == 0 else 2
            self.encoder.append(conv_stack(previous, width, n_convs_per_level, stride))
            previous = width

        # Decoder: one block per level except the bottleneck, deepest first.
        self.upsample = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for level in range(len(self.channels) - 2, -1, -1):
            below, width = self.channels[level + 1], self.channels[level]
            self.upsample.append(
                nn.ConvTranspose3d(below, width, kernel_size=2, stride=2)
            )
            self.decoder.append(conv_stack(2 * width, width, n_convs_per_level))

        self.output = nn.Conv3d(self.channels[0], num_classes, kernel_size=1)
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if any(size % self.size_divisor for size in x.shape[2:]):
            raise ValueError(
                f"Input size {tuple(x.shape[2:])} must be a multiple of {self.size_divisor}"
            )

        skips = []
        for level in self.encoder:
            x = level(x)
            skips.append(x)

        x = skips.pop()  # bottleneck
        for upsample, block in zip(self.upsample, self.decoder):
            x = upsample(x)
            x = block(torch.cat([x, skips.pop()], dim=1))
        return self.output(x)


def count_parameters(module: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _init_weights(module: nn.Module) -> None:
    """He (Kaiming) initialisation for LeakyReLU, as nnU-Net's InitWeights_He(1e-2)."""
    if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
        nn.init.kaiming_normal_(module.weight, a=1e-2)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
