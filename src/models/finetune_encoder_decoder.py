"""Fully fine-tunable SSL3D ResEncL segmentation model.

Unlike FrozenEncoderDecoder, both the pretrained encoder
and the segmentation decoder are trained.
"""

from __future__ import annotations

import torch

from src.models.frozen_encoder_decoder import (
    DEFAULT_CHECKPOINT,
    FrozenEncoderDecoder,
)


class FinetuneEncoderDecoder(FrozenEncoderDecoder):
    """SSL3D-pretrained encoder + trainable segmentation decoder."""

    def __init__(
        self,
        checkpoint_path: str = DEFAULT_CHECKPOINT,
        num_classes: int = 8,
        decoder_seed: int = 0,
    ) -> None:
        super().__init__(
            mode="pretrained",
            checkpoint_path=checkpoint_path,
            num_classes=num_classes,
            decoder_seed=decoder_seed,
        )

        # Unfreeze all pretrained encoder parameters.
        self.encoder.requires_grad_(True)

    def train(self, mode: bool = True) -> "FinetuneEncoderDecoder":
        # The parent forces the encoder into eval mode.
        super().train(mode)

        # For fine-tuning, the encoder follows the requested mode.
        self.encoder.train(mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep the computation graph through the encoder.
        skips = self.encoder(x)

        # Same segmentation decoder as Models B and C.
        out = self.decoder(skips)

        return out[0] if isinstance(out, (list, tuple)) else out
