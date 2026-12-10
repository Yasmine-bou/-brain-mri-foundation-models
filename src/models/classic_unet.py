"""Classic 3D U-Net for brain tissue segmentation, trained from scratch.

A plain (non-residual) 3D U-Net in the style of Çiçek et al. (2016) and
nnU-Net's PlainConvUNet, independent of the SSL3D foundation model.

Input to output:
    1. downsample by stride = 2 using a 3x3x3 convolution, double the channels
    2. instance normalisation
    3. LeakyReLU
    ...
    4. get to the bottleneck
    5. upsample by transposed convolution
    6. concatenate with the skip connection from the encoder
    7. repeat 2-6 until the full resolution is reached
    8. final 1x1x1 convolution to the class logits at input resolution

With the default channels (32, 64, 128, 256, 320), the input size must be a multiple of 2**4 = 16 along each axis.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

DEFAULT_CHANNELS: tuple[int, ...] = (32, 64, 128, 256, 320)


class ConvBlock(nn.Sequential):
    """3x3x3 convolution → instance normalisation → LeakyReLU"""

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
    """Build a convolution stack whose first block applies the given stride."""
    blocks = [ConvBlock(in_channels, out_channels, stride)]
    blocks += [ConvBlock(out_channels, out_channels) for _ in range(n_convs - 1)]
    return nn.Sequential(*blocks)


def build_plain_encoder(
    in_channels: int, channels: Sequence[int], n_convs_per_level: int
) -> nn.ModuleList:
    """Build successive encoder stages from full resolution to the bottleneck."""
    if len(channels) < 2:
        raise ValueError("Need at least two levels")
    if n_convs_per_level < 1:
        raise ValueError("n_convs_per_level must be at least 1")

    stages = nn.ModuleList()
    previous = in_channels
    for level, width in enumerate(channels):
        stride = 1 if level == 0 else 2
        stages.append(conv_stack(previous, width, n_convs_per_level, stride))
        previous = width
    return stages


class ClassicUNet(nn.Module):
    """Plain 3D U-Net

    Args:
        in_channels: Input channels (1 for FeTA)
        num_classes: Output classes including background (8 for FeTA)
        channels: Feature channels per level, shallowest first
        n_convs_per_level: Conv blocks per encoder and decoder level

    Forward:
        (B, in_channels, D, H, W) -> (B, num_classes, D, H, W) logits,
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 8,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        n_convs_per_level: int = 2,
    ) -> None:
        super().__init__()
        self.channels = tuple(channels)
        self.size_divisor = 2 ** (len(channels) - 1)

        # Encoder: level 0 at full resolution, each next level halves it.
        self.encoder = build_plain_encoder(
            in_channels, self.channels, n_convs_per_level
        )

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
