"""Train model D: fine-tune the SSL3D ResEncL encoder together with the decoder.

The encoder starts from the SSL3D weights and the decoder from the same seeded
initialisation as models A-C. Both are trained with the shared recipe of
src/training/engine.py, with a smaller learning rate for the pretrained encoder
(1e-5) than for the decoder (1e-4).

Run from the repository root, inside the nnSSL container on a GPU node:
    python -m scripts.training.train_finetune --dataset feta --run-name D

Outputs (in --output-dir/<run-name>/): config.json, metrics.csv, best.pt and
last.pt (encoder and decoder weights).
"""

from __future__ import annotations

import argparse

import torch

from src.models.finetuned_resencl import FinetuneEncoderDecoder
from src.models.frozen_resencl import DEFAULT_CHECKPOINT
from src.training import engine


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    engine.add_training_arguments(parser, output_dir="outputs/finetune")
    model = parser.add_argument_group("model")
    model.add_argument(
        "--checkpoint", default=DEFAULT_CHECKPOINT, help="SSL3D weights."
    )
    model.add_argument("--encoder-lr", type=float, default=1e-5)
    model.add_argument("--decoder-lr", type=float, default=1e-4)
    args = parser.parse_args(argv)
    engine.check_training_arguments(parser, args)
    return args


def weights(model: FinetuneEncoderDecoder) -> dict:
    """Encoder and decoder weights, copied to the CPU."""
    return {
        "encoder": {
            k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()
        },
        "decoder": {
            k: v.detach().cpu().clone() for k, v in model.decoder_state_dict().items()
        },
    }


def load_weights(model: FinetuneEncoderDecoder, state: dict) -> None:
    model.encoder.load_state_dict(state["encoder"])
    model.load_decoder_state_dict(state["decoder"])


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = args.output_dir / args.run_name
    engine.prepare_run_directory(
        run_dir, args.resume, fresh=args.subset_manifest is not None
    )
    engine.set_seed(args.seed)
    loader, val_set, case_ids, manifest = engine.training_data(args)

    model = FinetuneEncoderDecoder(
        checkpoint_path=args.checkpoint,
        num_classes=engine.NUM_CLASSES,
        decoder_seed=args.seed,
    ).to(args.device)
    # The decoder holds a reference to the encoder: split the parameters by identity.
    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    decoder_params = [p for p in model.decoder.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": args.encoder_lr},
            {"params": decoder_params, "lr": args.decoder_lr},
        ],
        weight_decay=args.weight_decay,
    )
    n_encoder = sum(p.numel() for p in encoder_params)
    n_decoder = sum(p.numel() for p in decoder_params)
    config = engine.run_config(
        args,
        case_ids,
        manifest,
        model="ssl3d_full_finetune",
        encoder_parameters=n_encoder,
        decoder_parameters=n_decoder,
    )
    print(
        f"{len(case_ids)} training and {len(val_set)} validation volumes; "
        f"trainable encoder {n_encoder / 1e6:.2f}M, decoder {n_decoder / 1e6:.2f}M"
    )
    engine.fit(
        model,
        optimizer,
        loader,
        val_set,
        args,
        config,
        weights=weights,
        load_weights=load_weights,
        lr_columns=("encoder_lr", "decoder_lr"),
    )


if __name__ == "__main__":
    main()
