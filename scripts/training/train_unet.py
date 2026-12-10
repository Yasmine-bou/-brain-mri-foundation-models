"""Train model A: a plain encoder and the shared ResEncL decoder, from scratch.

Both components are randomly initialised and trained with the shared recipe of
src/training/engine.py (AdamW, learning rate 1e-4).

Run from the repository root, inside the nnSSL container on a GPU node:
    python -m scripts.training.train_unet --dataset feta --run-name A

Outputs (in --output-dir/<run-name>/):
    config.json   all arguments, the training case IDs and the code version
    metrics.csv   one row per epoch (loss, learning rate, validation Dice, duration)
    best.pt       weights with the best validation mean Dice
    last.pt       latest weights and optimizer state (for --resume)
"""

from __future__ import annotations

import argparse

import torch

from src.models.plain_encoder_resencl_decoder import (
    CHANNELS,
    N_CONVS_PER_STAGE,
    PlainEncoderResEncLDecoder,
)
from src.training import engine


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    engine.add_training_arguments(parser, output_dir="outputs/unet")
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Initial AdamW learning rate."
    )
    args = parser.parse_args(argv)
    engine.check_training_arguments(parser, args)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = args.output_dir / args.run_name
    engine.prepare_run_directory(
        run_dir, args.resume, fresh=args.subset_manifest is not None
    )
    engine.set_seed(args.seed)
    loader, val_set, case_ids, manifest = engine.training_data(args)

    model = PlainEncoderResEncLDecoder(engine.NUM_CLASSES, decoder_seed=args.seed)
    model.to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config = engine.run_config(
        args,
        case_ids,
        manifest,
        # Architecture fields, as in the archived runs.
        decoder="resencl",
        channels=list(CHANNELS[:-1]),
        convs_per_level=N_CONVS_PER_STAGE,
        optimizer="adamw",
        parameters=n_parameters,
    )
    print(
        f"{len(case_ids)} training and {len(val_set)} validation volumes; "
        f"model A with {n_parameters:,} parameters"
    )
    engine.fit(
        model,
        optimizer,
        loader,
        val_set,
        args,
        config,
        weights=lambda m: {"model": m.state_dict()},
        load_weights=lambda m, state: m.load_state_dict(state["model"]),
    )


if __name__ == "__main__":
    main()
