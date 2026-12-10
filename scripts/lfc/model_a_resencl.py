"""Model A of the main study: plain U-Net encoder + the shared ResEncL decoder.

The main-study Model A (``decoder: "resencl"`` in its ``config.json``) was trained
with the code of the ``model-a-shared-decoder`` branch. This module rebuilds the same
network so that ``infer_lfc.py`` can load its ``best.pt`` on a branch that does not
contain that code. It only defines the architecture; nothing here trains a model.

When ``src/models/plain_encoder_resencl_decoder.py`` exists (after merging
``model-a-shared-decoder``), ``infer_lfc.py`` imports the team's class instead and this
file is not used. The module is deliberately kept outside ``src/`` so that it cannot
clash with the team's file of the same name.

Architecture: a plain (non-residual) 3D encoder with channels
``DEFAULT_CHANNELS + (DEFAULT_CHANNELS[-1],)``, ``n_convs_per_level`` convolutions per
level, and the decoder of nnU-Net's ``ResEncL`` network, which receives the encoder
stages as skip connections. The decoder is initialised with ``decoder_seed`` and the
state dict is loaded strictly, so any mismatch with the checkpoint raises an error.
"""

import torch
from nnunetv2.utilities.get_network_via_name import get_network_from_name
from torch import nn

from src.models.classic_unet import DEFAULT_CHANNELS, _init_weights, conv_stack

CHANNELS = (*DEFAULT_CHANNELS, DEFAULT_CHANNELS[-1])
SIZE_DIVISOR = 2 ** (len(CHANNELS) - 1)


def build_plain_encoder(
    in_channels: int, channels: tuple[int, ...], n_convs_per_level: int
) -> nn.ModuleList:
    """One stack of convolutions per level; every level after the first halves the size."""
    stages = nn.ModuleList()
    previous = in_channels
    for level, width in enumerate(channels):
        stride = 1 if level == 0 else 2
        stages.append(conv_stack(previous, width, n_convs_per_level, stride))
        previous = width
    return stages


def build_resencl_decoder(num_classes: int, decoder_seed: int) -> nn.Module:
    """Decoder of nnU-Net's ResEncL network, initialised with ``decoder_seed``."""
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


class PlainEncoderResEncLDecoder(nn.Module):
    """Plain 3D encoder and ResEncL decoder, both trained from scratch."""

    def __init__(
        self, num_classes: int, n_convs_per_level: int, decoder_seed: int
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
