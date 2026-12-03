"""Generate the shared A/D label-budget manifests from the official training split.

For the chosen seed, larger budgets retain all cases from smaller budgets.
All sessions of a selected BOBs participant are included, so the realized
session count can differ from the target. An existing manifest is accepted
only if its contents match exactly.
"""

import argparse
import json
from pathlib import Path

from src.datasets.subset_manifest import nested_manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["feta", "bobs"], required=True)
    parser.add_argument(
        "--preprocessed-root",
        type=Path,
        required=True,
        help="Root directory containing the preprocessed datasets.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where the JSON manifests are written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Subset selection seed (default: 0, as used in the study).",
    )
    args = parser.parse_args()

    from src.datasets.ssl3d_dataset import SSL3DDataset

    train = SSL3DDataset(
        args.preprocessed_root,
        args.dataset,
        "train",
        patch_size=None,
        sampling="center",
    )
    # The training loader validates the split; selection only needs the case IDs.
    case_ids = [path.name.removesuffix(".b2nd") for path in train.images]
    manifests = list(nested_manifests(args.dataset, case_ids, args.seed))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for manifest in manifests:
        target = manifest["target_cases"]
        path = args.out_dir / f"{args.dataset}_{target}_seed{args.seed}.json"
        content = json.dumps(manifest, indent=2) + "\n"
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Existing manifest differs: {path}") from None
        print(
            f"{path}: {manifest['num_cases']} cases, {manifest['num_participants']} participants"
        )


if __name__ == "__main__":
    main()
