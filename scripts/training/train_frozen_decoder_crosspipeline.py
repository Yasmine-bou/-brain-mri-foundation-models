"""Cross-pipeline validation of the frozen-encoder decoders (FeTA, Models B and C).

FeTA volumes come from two reconstruction pipelines (MIAL and IRTK). The official
split mixes them. Here the decoder is trained and validated on ONE pipeline only
and scored on the OTHER one, which the model never saw, as an external check of
generalisation. Training, validation and the best checkpoint come from the source
pipeline only (``--train-pipeline``), so the target pipeline plays no role in model
selection. ``--eval-pipeline`` restricts the final test scoring to one pipeline.

This is a thin wrapper around ``train_frozen_decoder.py``: all its arguments and
its training recipe are unchanged. It only (1) filters the volumes of a split by
reconstruction pipeline (``data/splits/feta_reconstruction.json``) and (2) saves
the Dice/HD95 of every volume, which the standard final evaluation does not keep
(needed for paired bootstrap confidence intervals).

Train on MIAL only (24 training volumes), validate on the 8 MIAL validation volumes:
    python -m scripts.training.train_frozen_decoder_crosspipeline \
        --train-pipeline mial --encoder pretrained --seed 0 \
        --run-name xp_mial_pretrained_seed0 --output-dir outputs/crosspipeline

Score a finished run on the test split of one pipeline (copy the run folder first
and use the copy as --output-dir, as for the standard test scoring):
    python -m scripts.training.train_frozen_decoder_crosspipeline \
        --train-pipeline mial --eval-pipeline irtk --encoder pretrained --seed 0 \
        --resume --final-split test --run-name xp_mial_pretrained_seed0 \
        --output-dir outputs/crosspipeline_test

Extra outputs in the run folder for each scoring:
    eval_<split>_<pipeline>_cases.csv    one row per volume (Dice and HD95 per class)
    eval_<split>_<pipeline>_summary.json mean over the volumes
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch

import scripts.training.train_frozen_decoder as base
from src.training.inference import evaluate_prediction, predict_segmentation

PIPELINES = ("all", "mial", "irtk")
RECONSTRUCTION_FILE = base.ROOT / "data" / "splits" / "feta_reconstruction.json"
OFFICIAL_SPLITS_FILE = base.ROOT / "data" / "splits" / "feta_splits.json"

# Pipeline kept for each split; filled in main() from the command line.
_PIPELINE_OF_SPLIT = {"train": "all", "val": "all", "test": "all"}


def _reconstruction_of_subject() -> dict[str, str]:
    """Subject id -> reconstruction pipeline ("mial" or "irtk")."""
    groups = json.loads(RECONSTRUCTION_FILE.read_text(encoding="utf-8"))
    return {subject: name for name, subjects in groups.items() for subject in subjects}


class PipelineDataset(base.SSL3DDataset):
    """SSL3DDataset restricted to the volumes of one reconstruction pipeline."""

    def __init__(self, preprocessed_root, dataset, split, *args, **kwargs):
        super().__init__(preprocessed_root, dataset, split, *args, **kwargs)
        pipeline = _PIPELINE_OF_SPLIT.get(split, "all")
        if dataset != "feta":
            if pipeline != "all":
                raise ValueError("Pipeline filtering is only defined for FeTA")
            return
        # Keep only the subjects of the OFFICIAL split (older copies of the dataset
        # class take every volume of the preprocessed training folder, which also
        # holds the validation subjects), then filter by reconstruction pipeline.
        official = set(
            json.loads(OFFICIAL_SPLITS_FILE.read_text(encoding="utf-8"))[split]
        )
        reconstruction = _reconstruction_of_subject()
        self.images = [
            p
            for p in self.images
            if (subject := p.name.removesuffix(".b2nd")) in official
            and pipeline in ("all", reconstruction[subject])
        ]
        if not self.images:
            raise RuntimeError(f"No {pipeline} volume in the {split} split")


@torch.no_grad()
def final_evaluation_with_cases(model, args, split):
    """Same scores as the standard final evaluation, and saves every volume's."""
    dataset = PipelineDataset(
        args.preprocessed_root, args.dataset, split, patch_size=None, sampling="center"
    )
    patch = (args.patch_size,) * 3
    model.eval()
    rows = []
    for i in range(len(dataset)):
        sample = dataset[i]
        prediction = predict_segmentation(
            model,
            sample["image"],
            patch,
            base.NUM_CLASSES,
            args.val_overlap,
            args.device,
            not args.no_amp,
        )
        metrics = evaluate_prediction(
            prediction, sample["mask"].numpy(), base.FOREGROUND_LABELS
        )
        rows.append({"case_id": sample["case_id"], **metrics})

    pipeline = _PIPELINE_OF_SPLIT.get(split, "all")
    run_dir = args.output_dir / args.run_name
    stem = f"eval_{split}_{pipeline}"
    with (run_dir / f"{stem}_cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, float] = {"num_cases": len(rows)}
    for key in list(rows[0])[1:]:
        values = [
            r[key] for r in rows if np.isfinite(r[key])
        ]  # HD95 undefined if absent
        summary[key] = float(np.mean(values)) if values else float("nan")
    (run_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--train-pipeline", choices=PIPELINES, default="all")
    parser.add_argument("--eval-pipeline", choices=PIPELINES, default="all")
    own, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    _PIPELINE_OF_SPLIT.update(
        train=own.train_pipeline, val=own.train_pipeline, test=own.eval_pipeline
    )
    base.SSL3DDataset = PipelineDataset
    base.final_evaluation = final_evaluation_with_cases

    # The base script insists on finding every official training case; with a
    # pipeline filter the expected set is the official one restricted to the
    # source pipeline.
    original_official = base.official_train_case_ids

    def official_in_pipeline(preprocessed_root, dataset):
        official = set(original_official(preprocessed_root, dataset))
        if dataset != "feta" or own.train_pipeline == "all":
            return official
        reconstruction = _reconstruction_of_subject()
        return {c for c in official if reconstruction[c] == own.train_pipeline}

    base.official_train_case_ids = official_in_pipeline
    base.main(rest)


if __name__ == "__main__":
    main()
