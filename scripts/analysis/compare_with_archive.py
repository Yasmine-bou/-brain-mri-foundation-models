"""Compare re-evaluated checkpoints with the archived per-case test scores.

After scripts/training/evaluate_checkpoints.sbatch, run from the repository root
(standard library only, so the cluster's python3 or the container both work):
    python scripts/analysis/compare_with_archive.py

Prints, for every run in outputs/reevaluation/<dataset>/<run>, the largest
difference of per-case mean Dice from results/raw, and exits with an error if a
run differs by more than --tolerance or does not cover the same test cases.
"""

import argparse
import csv
import sys
from pathlib import Path


def archived_folder(raw: Path, dataset: str, run: str) -> Path:
    """results/raw folder of a run name such as A_full or D_5."""
    model, budget = run.split("_")
    if budget == "full":
        return raw / "full_data" / dataset / model
    return raw / "label_efficiency" / dataset / f"{run}_seed0"


def mean_dice(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            row["case_id"]: float(row["mean_dice"]) for row in csv.DictReader(stream)
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-root", type=Path, default=Path("outputs/reevaluation"))
    parser.add_argument("--raw-root", type=Path, default=Path("results/raw"))
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    new_files = sorted(args.new_root.glob("*/*/eval_test_cases.csv"))
    if not new_files:
        sys.exit(
            f"No evaluation found in {args.new_root}: run evaluate_checkpoints.sbatch first."
        )
    failed = 0
    for path in new_files:
        dataset, run = path.parts[-3], path.parts[-2]
        reference = mean_dice(
            archived_folder(args.raw_root, dataset, run) / "eval_test_cases.csv"
        )
        new = mean_dice(path)
        if new.keys() != reference.keys():
            print(f"{dataset:5} {run:7} DIFFERENT TEST CASES")
            failed += 1
            continue
        gap = max(abs(new[case] - reference[case]) for case in reference)
        ok = gap <= args.tolerance
        failed += not ok
        print(
            f"{dataset:5} {run:7} {len(new):2} cases  max Dice difference {gap:.1e}  {'OK' if ok else 'DIFFERS'}"
        )
    print(
        f"\n{len(new_files) - failed}/{len(new_files)} runs reproduce the archived scores."
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
