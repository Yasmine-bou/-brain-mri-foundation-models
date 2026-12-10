"""Models B and C with a frozen ResEncL encoder and a trainable decoder.

The encoder is either the pretrained SSL3D encoder or the same architecture with
random weights (see ``src/models/frozen_resencl_encoder.py``). It is never updated:
its parameters have ``requires_grad=False``, it always stays in eval mode and
its forward pass runs without gradients. Only the decoder is trained.

Run in the project's nnSSL environment, where ``nnunetv2`` is installed.
"""

from __future__ import annotations

from pathlib import Path

import torch
from nnunetv2.utilities.get_network_via_name import get_network_from_name
from torch import nn

from src.models.frozen_resencl_encoder import EncoderMode, make_frozen_encoder

# SSL3D pretrained checkpoint inside the project's container.
DEFAULT_CHECKPOINT = (
    "/opt/nnunet_resources/models/BaseMAETrainerExtendedHealth__nnsslPlans__onemmiso"
    "/fold_all/checkpoint_best.pth"
)


def build_resencl_decoder(num_classes: int, decoder_seed: int) -> nn.Module:
    """Build the decoder shared by A–D without advancing the caller's RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(decoder_seed)
        network = get_network_from_name(
            arch_class_name="ResEncL",
            input_channels=1,
            output_channels=num_classes,
            allow_init=True,
            deep_supervision=False,
        )
    return network.decoder


class FrozenEncoderDecoder(nn.Module):
    """Frozen ResEncL encoder followed by a trainable ResEncL decoder.

    Args:
        mode: ``"pretrained"`` (SSL3D weights) or ``"random"`` (seeded random
            weights) for the frozen encoder.
        checkpoint_path: SSL3D checkpoint; required for ``"pretrained"`` only.
        num_classes: Number of output channels (background + tissues).
        decoder_seed: Seed of the decoder initialisation. The same seed gives
            the same decoder weights for both modes, so the encoder is the only
            difference between a pretrained and a random run.
        encoder_seed: Seed of the random encoder (``"random"`` mode only).
    """

    def __init__(
        self,
        mode: EncoderMode,
        checkpoint_path: str | Path | None = None,
        num_classes: int = 8,
        decoder_seed: int = 0,
        encoder_seed: int = 42,
    ) -> None:
        super().__init__()
        self.encoder = make_frozen_encoder(
            mode,
            checkpoint_path if mode == "pretrained" else None,
            seed=encoder_seed,
        )

        self.decoder = build_resencl_decoder(num_classes, decoder_seed)
        # Share the frozen encoder with the decoder instead of keeping a second copy.
        self.decoder.encoder = self.encoder
        self.size_divisor = 2**5  # six stages, five downsamplings

    def train(self, mode: bool = True) -> FrozenEncoderDecoder:
        """Switch train/eval mode; the encoder always stays in eval mode."""
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 1, D, H, W) image -> (B, num_classes, D, H, W) logits."""
        with torch.no_grad():
            skips = self.encoder(x)
        out = self.decoder(skips)
        return out[0] if isinstance(out, (list, tuple)) else out

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Parameters to optimise (the decoder only)."""
        return [p for p in self.parameters() if p.requires_grad]

    def decoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Decoder weights without the shared encoder (small checkpoints)."""
        return {
            k: v
            for k, v in self.decoder.state_dict().items()
            if not k.startswith("encoder.")
        }

    def load_decoder_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Load weights saved by :meth:`decoder_state_dict`."""
        missing, unexpected = self.decoder.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith("encoder.") for k in missing):
            raise RuntimeError(
                f"Decoder weights mismatch: missing={missing}, unexpected={unexpected}"
            )

    def encoder_checksum(self) -> float:
        """Sum of all encoder weights, to check that training left them unchanged."""
        return sum(p.double().sum().item() for p in self.encoder.parameters())
