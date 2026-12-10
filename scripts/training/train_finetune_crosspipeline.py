"""Cross-pipeline validation of the fully fine-tuned SSL3D model (FeTA, Model D).

Same protocol as ``train_unet_crosspipeline.py`` (Model A) and
``train_frozen_decoder_crosspipeline.py`` (Models B and C), so that A, B, C and D can
be compared on the same volumes. FeTA volumes come from two reconstruction pipelines
(MIAL and IRTK). Model D is trained and validated on ONE pipeline only (24 training
and 8 validation volumes) and scored once on the 8 test volumes of each pipeline. The
best checkpoint is selected on the source pipeline's validation volumes only.

This is a thin wrapper around ``train_finetune.py`` and ``evaluate_finetune.py``:
their arguments and the training recipe are unchanged. It only filters the volumes of
a split by official split and reconstruction pipeline
(``data/splits/feta_splits.json``, ``data/splits/feta_reconstruction.json``).

Train on MIAL only (same 160^3 patches as A, B and C):
    python -m scripts.training.train_finetune_crosspipeline train \
        --train-pipeline mial --seed 0 --patch-size 160 \
        --run-name xp_mial_finetune_seed0 --output-dir outputs/crosspipeline

Score the finished run on the test split of one pipeline (best.pt, never trained on):
    python -m scripts.training.train_finetune_crosspipeline eval \
        --eval-pipeline irtk --run-dir outputs/crosspipeline/xp_mial_finetune_seed0

``eval`` writes eval_test_<pipeline>_cases.csv and eval_test_<pipeline>_summary.json in
the run folder (one row per volume: Dice and HD95 per class). Run it once per
pipeline, one after the other (both write through the same temporary file names).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import scripts.training.evaluate_finetune as evaluate
import scripts.training.train_finetune as train
from scripts.training.train_unet import ROOT
from src.datasets.ssl3d_dataset import SSL3DDataset

PIPELINES = ("all", "mial", "irtk")
RECONSTRUCTION_FILE = ROOT / "data" / "splits" / "feta_reconstruction.json"
OFFICIAL_SPLITS_FILE = ROOT / "data" / "splits" / "feta_splits.json"

# Pipeline kept for each split; filled in main() from the command line.
_PIPELINE_OF_SPLIT = {"train": "all", "val": "all", "test": "all"}


def _reconstruction_of_subject() -> dict[str, str]:
    groups = json.loads(RECONSTRUCTION_FILE.read_text(encoding="utf-8"))
    return {subject: name for name, subjects in groups.items() for subject in subjects}


class PipelineDataset(SSL3DDataset):
    """SSL3DDataset restricted to the volumes of one reconstruction pipeline."""

    def __init__(self, preprocessed_root, dataset, split, *args, **kwargs):
        super().__init__(preprocessed_root, dataset, split, *args, **kwargs)
        pipeline = _PIPELINE_OF_SPLIT.get(split, "all")
        if dataset != "feta":
            if pipeline != "all":
                raise ValueError("Pipeline filtering is only defined for FeTA")
            return
        # Keep only the subjects of the OFFICIAL split (older copies of the dataset
        # class take every volume of the preprocessed training folder), then filter
        # by reconstruction pipeline.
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
        print(
            f"[crosspipeline] {split}: {len(self.images)} {pipeline} volumes",
            flush=True,
        )


def run_train(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--train-pipeline", choices=PIPELINES, default="all")
    own, rest = parser.parse_known_args(argv)
    _PIPELINE_OF_SPLIT.update(train=own.train_pipeline, val=own.train_pipeline)
    train.SSL3DDataset = PipelineDataset
    # train_finetune.main() reads sys.argv itself.
    sys.argv = [sys.argv[0], *rest]
    train.main()


def run_eval(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--eval-pipeline", choices=PIPELINES, default="all")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--run-dir", type=str, required=True)
    own, rest = parser.parse_known_args(argv)
    _PIPELINE_OF_SPLIT[own.split] = own.eval_pipeline
    evaluate.SSL3DDataset = PipelineDataset
    sys.argv = [sys.argv[0], "--run-dir", own.run_dir, "--split", own.split, *rest]
    evaluate.main()

    # evaluate_finetune always writes eval_<split>_*; rename so the two pipelines coexist.
    run_dir = Path(own.run_dir)
    for suffix in ("cases.csv", "summary.json"):
        src = run_dir / f"eval_{own.split}_{suffix}"
        src.replace(run_dir / f"eval_{own.split}_{own.eval_pipeline}_{suffix}")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("train", "eval") or "-h" in argv or "--help" in argv:
        print(__doc__)
        return
    (run_train if argv[0] == "train" else run_eval)(argv[1:])


if __name__ == "__main__":
    main()
