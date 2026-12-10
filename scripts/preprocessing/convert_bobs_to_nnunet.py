"""
Convert BOBs T2-weighted MRI volumes and BOBs9 segmentation masks
to the nnU-Net raw dataset format (Dataset102_BOBs).

The conversion pipeline:
    1. Load the predefined participant-level train/val/test splits.
    2. Find corresponding MRI and segmentation files.
    3. Validate expected scan counts and MRI/mask pairs.
    4. Verify that case identifiers are unique.
    5. Create the standard and custom nnU-Net split directories.
    6. Copy original T2w MRI volumes without modifying their contents.
    7. Remap segmentation labels using the BOBs label mapping.
    8. Generate dataset metadata and a conversion manifest.

The script does not perform spatial resampling, intensity normalization,
or any other MRI preprocessing.

Output structure:
    Dataset102_BOBs/
        imagesTr/                Training MRI volumes
        labelsTr/                Training segmentation masks
        imagesVal/               Validation MRI volumes
        labelsVal/               Validation segmentation masks
        imagesTs/                Test MRI volumes
        labelsTs/                Test segmentation masks
        dataset.json             nnU-Net dataset description
        label_mapping.json       Original-to-target label mapping
        conversion_manifest.json Source file and split information

Run from the project root:
    python scripts/preprocessing/convert_bobs_to_nnunet.py --bobs-dir data/bobs/resampled75

Set --bobs-dir to the directory containing the actual sub-* folders.

Use --dry-run to validate the dataset without writing output files.

Important:
    - Existing non-empty output directories are not overwritten.
    - Input files are never modified.
    - The label mapping comes from configs/labels.json (via src.datasets.bobs_utils).
    - dataset.json names the classes class_1..class_7; their tissues are listed
      in configs/labels.json and data/README.md.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib

# Locate the project root and make project modules importable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.bobs_utils import (  # noqa: E402
    EXPECTED_COUNTS,
    LABEL_MAP,
    find_pairs,
    load_splits,
    make_case_id,
    remap_mask,
    validated_arrays,
)


def convert(bobs_dir: Path, splits_file: Path, output: Path, dry_run: bool = False):
    """
    Convert validated BOBs MRI/segmentation pairs to nnU-Net raw format.

    Parameters
    ----------
    bobs_dir : Path
        Directory containing the original BOBs participant folders.

    splits_file : Path
        JSON file defining the participant-level train/val/test splits.

    output : Path
        Destination directory for Dataset102_BOBs.

    dry_run : bool, default=False
        If True, validate all MRI/mask pairs without creating output files.

    Notes
    -----
    MRI volumes are copied without preprocessing.

    Segmentation masks are validated and remapped to the target
    label convention defined in src.datasets.bobs_utils.

    The conversion aborts if scan counts are unexpected, case
    identifiers are duplicated, or the destination is non-empty.
    """

    groups = load_splits(splits_file)

    print("Participants:", {k: len(v) for k, v in groups.items()}, flush=True)

    pairs = find_pairs(bobs_dir, groups)

    counts = {k: len(v) for k, v in pairs.items()}
    print("Scans:", counts, flush=True)

    # Ensure the discovered dataset matches the expected scan counts.
    # Stop before creating any output if the counts are inconsistent.
    if counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Expected {EXPECTED_COUNTS} scans; found {counts}. No output written."
        )

    folders = {
        "train": ("imagesTr", "labelsTr"),
        "val": ("imagesVal", "labelsVal"),
        "test": ("imagesTs", "labelsTs"),
    }

    cases = []
    seen = set()

    # Validate the WHOLE input before copying any files.
    for split, items in pairs.items():
        for participant, mri, mask in items:
            case_id = make_case_id(participant, mri)

            if case_id in seen:
                raise ValueError(
                    f"Duplicate case ID: {case_id}; check sessions and filenames"
                )

            seen.add(case_id)

            validated_arrays(mri, mask)

            cases.append((split, participant, case_id, mri, mask))

    if dry_run:
        print(f"DRY RUN OK: {len(cases)} valid scan/mask pairs; nothing written.")
        return

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Output folder is not empty: {output}. Refusing to overwrite."
        )

    for names in folders.values():
        for folder in names:
            (output / folder).mkdir(parents=True, exist_ok=True)

    manifest = []

    for split, participant, case_id, mri_path, seg_path in cases:
        img_folder, seg_folder = folders[split]

        # nnU-Net uses the _0000 suffix for the first imaging channel.
        out_mri = output / img_folder / f"{case_id}_0000.nii.gz"
        out_seg = output / seg_folder / f"{case_id}.nii.gz"

        shutil.copy2(mri_path, out_mri)  # unchanged MRI, no preprocessing here

        seg, raw = validated_arrays(mri_path, seg_path)

        new_seg = nib.Nifti1Image(remap_mask(raw), seg.affine, seg.header.copy())

        new_seg.set_data_dtype("uint8")

        nib.save(new_seg, str(out_seg))

        manifest.append(
            {
                "case_id": case_id,
                "participant": participant,
                "split": split,
                "original_mri": str(mri_path),
                "original_seg": str(seg_path),
            }
        )

    # Generic class names, as in the archived preprocessing (names do not affect nnU-Net).
    dataset = {
        "channel_names": {"0": "T2w"},
        "labels": {"background": 0, **{f"class_{i}": i for i in range(1, 8)}},
        "numTraining": counts["train"],
        "file_ending": ".nii.gz",
        "description": "BOBs9; numeric labels remapped to 0..7; see label_mapping.json",
    }

    (output / "dataset.json").write_text(
        json.dumps(dataset, indent=2) + "\n", encoding="utf-8"
    )

    (output / "label_mapping.json").write_text(
        json.dumps({str(k): v for k, v in LABEL_MAP.items()}, indent=2) + "\n",
        encoding="utf-8",
    )

    (output / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    print(f"CONVERSION COMPLETE: {counts} -> {output}")


def main():
    """
    Parse command-line arguments and run the BOBs conversion.

    The optional --dry-run flag performs the complete validation
    procedure without creating files.
    """

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--bobs-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "bobs" / "resampled75",
        help="Directory containing the T2w images and derived BOBs9 masks.",
    )

    parser.add_argument(
        "--splits",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits" / "bobs_splits.json",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "nnUNet_raw" / "Dataset102_BOBs",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate pairs, splits and labels without writing",
    )

    args = parser.parse_args()

    convert(args.bobs_dir, args.splits, args.output, args.dry_run)


if __name__ == "__main__":
    main()
