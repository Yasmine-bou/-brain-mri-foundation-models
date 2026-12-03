"""Model D with joint fine-tuning of the SSL3D encoder and ResEncL decoder."""

from __future__ import annotations

import torch

from src.models.frozen_resencl import (
    DEFAULT_CHECKPOINT,
    FrozenEncoderDecoder,
)


class FinetuneEncoderDecoder(FrozenEncoderDecoder):
    """Initialize the encoder from SSL3D weights and train both components."""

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

        self.encoder.requires_grad_(True)

    def train(self, mode: bool = True) -> FinetuneEncoderDecoder:
        """Apply the requested mode to the decoder and the unfrozen encoder."""
        super().train(mode)
        self.encoder.train(mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return full-resolution logits with gradients through both components."""
        skips = self.encoder(x)
        out = self.decoder(skips)
        return out[0] if isinstance(out, (list, tuple)) else out
