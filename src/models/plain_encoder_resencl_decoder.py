"""Model A with a plain U-Net encoder and the shared ResEncL decoder."""

import torch
from torch import nn

from src.models.classic_unet import DEFAULT_CHANNELS, _init_weights, build_plain_encoder
from src.models.frozen_resencl import build_resencl_decoder

CHANNELS = (*DEFAULT_CHANNELS, DEFAULT_CHANNELS[-1])
SIZE_DIVISOR = 2 ** (len(CHANNELS) - 1)


class PlainEncoderResEncLDecoder(nn.Module):
    """Train a plain 3D encoder and the shared ResEncL decoder from scratch."""

    def __init__(
        self,
        num_classes: int,
        n_convs_per_level: int,
        decoder_seed: int,
    ) -> None:
        super().__init__()
        self.encoder = build_plain_encoder(1, CHANNELS, n_convs_per_level)
        self.encoder.apply(_init_weights)
        self.decoder = build_resencl_decoder(num_classes, decoder_seed)
        self.decoder.encoder = self.encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return full-resolution logits for a batch of single-channel volumes."""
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
