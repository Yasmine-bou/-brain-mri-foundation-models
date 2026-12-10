"""
Preprocess BOBs validation and test volumes using existing SSL3D plans.

This script applies the nnU-Net preprocessing configuration previously
created for the BOBs training dataset to validation and test cases.

The procedure:
    1. Locate the raw and preprocessed BOBs dataset directories.
    2. Load the existing SSL3D_BOBs plans file.
    3. Initialize the configured nnU-Net preprocessor.
    4. Identify and validate MRI/segmentation pairs.
    5. Verify the expected number of validation and test cases.
    6. Preprocess each case using the existing training-derived plans.
    7. Save the preprocessed image, segmentation, and metadata files.

Expected split sizes:
    Validation: 15 MRI sessions
    Test:       14 MRI sessions

Output directories:
    Dataset102_BOBs/SSL3D_val/
    Dataset102_BOBs/SSL3D_test/

Expected output files per case:
    <case_id>.b2nd
    <case_id>_seg.b2nd
    <case_id>.pkl

Run inside the nnSSL Docker environment, with nnUNet_raw and
nnUNet_preprocessed mounted:

    python /tmp/preprocess_bobs_val_test.py

Important:
    - Existing training-derived plans are reused.
    - No fingerprint extraction or experiment planning is performed.
    - Training cases are not reprocessed.
    - Complete outputs are skipped unless --overwrite is supplied.
    - Incomplete outputs trigger an error unless overwriting is enabled.
"""

import argparse
import json
from pathlib import Path

from nnunetv2.preprocessing.preprocessors.default_preprocessor import (
    DefaultPreprocessor,
)
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager


DEFAULT_RAW_ROOT = Path("/opt/nnunet_resources/nnUNet_raw")
DEFAULT_PREPROCESSED_ROOT = Path("/opt/nnunet_resources/nnUNet_preprocessed")

EXPECTED_COUNTS = {"val": 15, "test": 14}


def cases_from_raw(raw: Path, image_folder: str, label_folder: str):
    """
    Discover and validate MRI/segmentation pairs in a raw nnU-Net split.

    Parameters
    ----------
    raw : Path
        Root directory of the raw BOBs nnU-Net dataset.

    image_folder : str
        Name of the image directory, such as imagesVal or imagesTs.

    label_folder : str
        Name of the corresponding segmentation directory.

    Returns
    -------
    list
        List of tuples containing:
            - Case identifier.
            - List containing the MRI image path.
            - Corresponding segmentation path.

    Raises
    ------
    FileNotFoundError
        If the requested image or label directory does not exist.

    ValueError
        If image and segmentation identifiers do not match.

    Notes
    -----
    The MRI filename suffix _0000 indicates the first image channel
    in the nnU-Net naming convention.
    """

    image_dir, label_dir = raw / image_folder, raw / label_folder

    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Missing {image_dir} or {label_dir}")

    cases = []

    images = sorted(image_dir.glob("*_0000.nii.gz"))

    image_ids = {p.name[: -len("_0000.nii.gz")] for p in images}

    label_ids = {p.name[: -len(".nii.gz")] for p in label_dir.glob("*.nii.gz")}

    if image_ids != label_ids:
        raise ValueError(
            f"{image_folder}/{label_folder} mismatch: "
            f"images without labels={sorted(image_ids - label_ids)}, "
            f"labels without images={sorted(label_ids - image_ids)}"
        )

    for image in images:
        case_id = image.name[: -len("_0000.nii.gz")]
        cases.append((case_id, [str(image)], str(label_dir / (case_id + ".nii.gz"))))

    return cases


def main():
    """
    Preprocess BOBs validation and test cases using existing SSL3D plans.

    The script reuses the training-derived nnU-Net configuration and
    processes validation and test cases independently.

    Command-line options allow overriding dataset directories,
    choosing a configuration, and enabling output replacement.
    """

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)

    parser.add_argument(
        "--preprocessed-root", type=Path, default=DEFAULT_PREPROCESSED_ROOT
    )

    parser.add_argument("--dataset", default="Dataset102_BOBs")

    parser.add_argument("--configuration", default="3d_fullres")

    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing val/test cases"
    )

    args = parser.parse_args()

    raw = args.raw_root / args.dataset
    preprocessed = args.preprocessed_root / args.dataset

    if not raw.is_dir() or not preprocessed.is_dir():
        raise FileNotFoundError(
            f"Raw or preprocessed dataset missing: {raw}, {preprocessed}"
        )

    plan_files = sorted(preprocessed.glob("ptPlans__SSL3D_BOBs*.json"))

    if len(plan_files) != 1:
        raise RuntimeError(
            f"Expected exactly one SSL3D_BOBs plans file; found: {plan_files}"
        )

    plans_manager = PlansManager(str(plan_files[0]))
    configuration_manager = plans_manager.get_configuration(args.configuration)

    dataset_json = json.loads((raw / "dataset.json").read_text(encoding="utf-8"))

    preprocessor = configuration_manager.preprocessor_class(verbose=False)

    # Ensure the configured preprocessor is compatible with the
    # expected nnU-Net DefaultPreprocessor implementation.
    if not isinstance(preprocessor, DefaultPreprocessor):
        raise TypeError(f"Unexpected preprocessor: {type(preprocessor)}")

    splits = {
        "val": ("imagesVal", "labelsVal", "SSL3D_val"),
        "test": ("imagesTs", "labelsTs", "SSL3D_test"),
    }

    for split, (images_name, labels_name, destination) in splits.items():
        cases = cases_from_raw(raw, images_name, labels_name)

        if len(cases) != EXPECTED_COUNTS[split]:
            raise ValueError(
                f"{split}: expected {EXPECTED_COUNTS[split]} cases, got {len(cases)}"
            )

        out_dir = preprocessed / destination
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"{split.upper()}: {len(cases)} cases -> {out_dir}", flush=True)

        for i, (case_id, images, seg_path) in enumerate(cases, start=1):
            target = out_dir / case_id

            outputs = [
                target.with_suffix(".b2nd"),
                out_dir / f"{case_id}_seg.b2nd",
                target.with_suffix(".pkl"),
            ]

            already = [p.exists() for p in outputs]

            if all(already) and not args.overwrite:
                print(
                    f"  [{i}/{len(cases)}] {case_id}: already exists, skipping",
                    flush=True,
                )
                continue

            # Prevent silent reuse of partially written results.
            if any(already) and not args.overwrite:
                raise FileExistsError(
                    f"Incomplete output for {case_id}: {outputs}. Use --overwrite to redo."
                )

            print(f"  [{i}/{len(cases)}] {case_id}", flush=True)

            # Apply the official nnU-Net preprocessing procedure.
            # The existing plans determine spatial and intensity processing.
            preprocessor.run_case_save(
                str(target),
                images,
                seg_path,
                plans_manager,
                configuration_manager,
                dataset_json,
            )

        print(f"{split.upper()} COMPLETE: {len(cases)}/{len(cases)}", flush=True)

    print("BOBs VALIDATION + TEST PREPROCESSING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
