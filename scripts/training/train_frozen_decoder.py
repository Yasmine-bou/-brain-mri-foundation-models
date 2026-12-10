r"""Train models B and C: a frozen ResEncL encoder and a trainable ResEncL decoder.

Model B uses seeded random encoder weights, model C the SSL3D weights. Only the
decoder is trained, with the shared recipe of src/training/engine.py. At the end
the script checks that the encoder weights did not change.

Run from the repository root, inside the nnSSL container on a GPU node:
    python -m scripts.training.train_frozen_decoder --dataset feta --encoder random \
        --run-name B --skip-final-eval

Outputs (in --output-dir/<run-name>/): config.json, metrics.csv, best.pt and last.pt
(decoder weights only), and results.json unless --skip-final-eval. For the per-case
test metrics of the study, use scripts/training/evaluate.py.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from src.datasets.ssl3d_dataset import SSL3DDataset, ssl3d_spacing
from src.models.frozen_resencl import DEFAULT_CHECKPOINT, FrozenEncoderDecoder
from src.training import engine
from src.training.inference import evaluate_prediction, predict_segmentation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    engine.add_training_arguments(parser, output_dir="outputs/frozen_decoder")
    model = parser.add_argument_group("model")
    model.add_argument(
        "--encoder",
        choices=["pretrained", "random"],
        required=True,
        help="Weights of the frozen encoder (C: pretrained, B: random).",
    )
    model.add_argument(
        "--checkpoint", default=DEFAULT_CHECKPOINT, help="SSL3D weights (model C)."
    )
    model.add_argument(
        "--lr", type=float, default=1e-4, help="Initial AdamW learning rate."
    )
    model.add_argument(
        "--final-split",
        choices=["val", "test"],
        default="val",
        help="Split on which best.pt is scored at the end.",
    )
    model.add_argument(
        "--skip-final-eval", action="store_true", help="Skip that final evaluation."
    )
    args = parser.parse_args(argv)
    engine.check_training_arguments(parser, args)
    return args


@torch.no_grad()
def final_evaluation(model: FrozenEncoderDecoder, args: argparse.Namespace) -> dict:
    """Mean of every per-class metric over the volumes of --final-split."""
    dataset = SSL3DDataset(
        args.preprocessed_root,
        args.dataset,
        args.final_split,
        patch_size=None,
        sampling="center",
    )
    spacing = ssl3d_spacing(dataset.folder.parent)
    per_case = []
    for i in range(len(dataset)):
        sample = dataset[i]
        prediction = predict_segmentation(
            model,
            sample["image"],
            (args.patch_size,) * 3,
            engine.NUM_CLASSES,
            args.val_overlap,
            args.device,
            not args.no_amp,
        )
        per_case.append(
            evaluate_prediction(
                prediction, sample["mask"].numpy(), engine.FOREGROUND_LABELS, spacing
            )
        )
    summary = {"num_cases": len(per_case)}
    for key in per_case[0]:
        # Surface distances are infinite when a class is missing from one mask.
        values = [m[key] for m in per_case if np.isfinite(m[key])]
        summary[key] = float(np.mean(values)) if values else float("nan")
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = args.output_dir / args.run_name
    engine.prepare_run_directory(
        run_dir, args.resume, fresh=args.subset_manifest is not None
    )
    engine.set_seed(args.seed)
    loader, val_set, case_ids, manifest = engine.training_data(args)

    model = FrozenEncoderDecoder(
        args.encoder, args.checkpoint, engine.NUM_CLASSES, decoder_seed=args.seed
    ).to(args.device)
    if any(p.requires_grad for p in model.encoder.parameters()):
        raise RuntimeError("The encoder must be frozen")
    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    encoder_checksum = model.encoder_checksum()

    n_frozen = sum(p.numel() for p in model.encoder.parameters())
    n_trainable = sum(p.numel() for p in params)
    config = engine.run_config(
        args,
        case_ids,
        manifest,
        frozen_parameters=n_frozen,
        trainable_parameters=n_trainable,
    )
    print(
        f"{len(case_ids)} training and {len(val_set)} validation volumes; "
        f"{args.encoder} encoder ({n_frozen / 1e6:.1f}M frozen), "
        f"decoder ({n_trainable / 1e6:.1f}M trainable)"
    )
    engine.fit(
        model,
        optimizer,
        loader,
        val_set,
        args,
        config,
        weights=lambda m: {"decoder": m.decoder_state_dict()},
        load_weights=lambda m, state: m.load_decoder_state_dict(state["decoder"]),
    )
    if model.encoder_checksum() != encoder_checksum:
        raise RuntimeError("The frozen encoder changed during training")
    print("Frozen encoder weights unchanged.")

    if not args.skip_final_eval:
        best = torch.load(
            run_dir / "best.pt", map_location=args.device, weights_only=False
        )
        model.load_decoder_state_dict(best["decoder"])
        results = {
            "encoder": args.encoder,
            "dataset": args.dataset,
            "num_train_cases": len(case_ids),
            "seed": args.seed,
            "best_epoch": best["epoch"] + 1,
            "best_val_mean_dice": best["val_mean_dice"],
            "final_split": args.final_split,
            "final": final_evaluation(model, args),
        }
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
