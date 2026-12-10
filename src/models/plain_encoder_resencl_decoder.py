"""Model A: a plain convolutional encoder and the shared ResEncL decoder, trained from scratch.

The encoder is a non-residual 3D U-Net encoder (Çiçek et al. 2016, nnU-Net's
PlainConvUNet): six stages of two (3x3x3 convolution, instance norm, LeakyReLU)
blocks, the first block of every stage after the first using stride 2. Its six
feature maps have the channels of the ResEncL encoder (32 to 320), so the
ResEncL decoder of models B-D can be reused unchanged.
"""

from collections.abc import Sequence

import torch
from torch import nn

from src.models.frozen_resencl import build_resencl_decoder

CHANNELS = (32, 64, 128, 256, 320, 320)
N_CONVS_PER_STAGE = 2
SIZE_DIVISOR = 2 ** (len(CHANNELS) - 1)


class ConvBlock(nn.Sequential):
    """3x3x3 convolution -> instance normalisation -> LeakyReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.InstanceNorm3d(out_channels, eps=1e-5, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )


def build_plain_encoder(
    in_channels: int, channels: Sequence[int], n_convs: int
) -> nn.ModuleList:
    """Encoder stages from full resolution to the bottleneck (stride 2 after stage 0)."""
    stages = nn.ModuleList()
    previous = in_channels
    for stage, width in enumerate(channels):
        blocks = [ConvBlock(previous, width, stride=1 if stage == 0 else 2)]
        blocks += [ConvBlock(width, width) for _ in range(n_convs - 1)]
        stages.append(nn.Sequential(*blocks))
        previous = width
    return stages


def init_weights(module: nn.Module) -> None:
    """He initialisation for LeakyReLU, as nnU-Net's InitWeights_He(1e-2)."""
    if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
        nn.init.kaiming_normal_(module.weight, a=1e-2)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class PlainEncoderResEncLDecoder(nn.Module):
    """Model A: (B, 1, D, H, W) image -> (B, num_classes, D, H, W) logits."""

    def __init__(self, num_classes: int, decoder_seed: int) -> None:
        super().__init__()
        self.encoder = build_plain_encoder(1, CHANNELS, N_CONVS_PER_STAGE)
        self.encoder.apply(init_weights)
        self.decoder = build_resencl_decoder(num_classes, decoder_seed)
        self.decoder.encoder = self.encoder
        self.size_divisor = SIZE_DIVISOR

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if any(size % SIZE_DIVISOR for size in x.shape[2:]):
            raise ValueError(
                f"Input spatial dimensions must be multiples of {SIZE_DIVISOR}"
            )
        skips = []
        for stage in self.encoder:
            x = stage(x)
            skips.append(x)
        out = self.decoder(skips)
        return out[0] if isinstance(out, (list, tuple)) else out
