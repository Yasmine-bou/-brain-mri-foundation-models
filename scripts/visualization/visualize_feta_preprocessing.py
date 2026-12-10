"""Render three orthogonal FeTA MRI views and reference-mask overlays.

By default, selects the first, middle and last subject in each archived split.
Use --all for every subject. Only PNG overlays are written."""

import argparse
import json
from pathlib import Path

import blosc2
import matplotlib

# Use the non-interactive Agg backend.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap


ROOT = Path("/opt/nnunet_resources/nnUNet_preprocessed/Dataset101_FeTA")

SPLITS_FILE = Path("/opt/project_splits/feta_splits.json")

OUTPUT_DIR = Path("/opt/qa_output")

SPLIT_DIRS = {
    "train": "Spacing__1.00_1.00_1.00___Norm__Z",
    "val": "SSL3D_val",
    "test": "SSL3D_test",
}


COLORS = [
    "#000000",  # 0 background
    "#36c8dc",  # 1
    "#ffa500",  # 2
    "#56c271",  # 3
    "#e95858",  # 4
    "#a16fe0",  # 5
    "#f0df55",  # 6
    "#f57cc0",  # 7
]

LABEL_CMAP = ListedColormap(COLORS)

LABEL_NORM = BoundaryNorm(np.arange(-0.5, 8.5, 1), LABEL_CMAP.N)


def read_array(path):
    """Read a single-channel Blosc2 volume and remove its channel axis."""

    array = np.asarray(blosc2.open(urlpath=str(path), mode="r")[:])
    if array.ndim != 4 or array.shape[0] != 1:
        raise ValueError(f"{path}: expected shape (1, D, H, W), got {array.shape}")
    return array[0]


def choose_subjects(ids, show_all):
    """Select all subjects or the first, middle and last sorted IDs."""

    ids = sorted(ids)

    if show_all:
        return ids

    return [
        ids[0],
        ids[len(ids) // 2],
        ids[-1],
    ]


def get_plane(volume, axis, index):
    """Extract and orient one 2D slice for display."""

    if axis == 0:
        return volume[index, :, :]

    if axis == 1:
        return volume[:, index, :]

    return volume[:, :, index]


def visualize_case(subject, split_name, input_dir, output_dir=OUTPUT_DIR):
    """Save an MRI and reference-mask panel through the median foreground coordinates."""

    image_path = input_dir / f"{subject}.b2nd"
    mask_path = input_dir / f"{subject}_seg.b2nd"

    image = read_array(image_path)
    mask = read_array(mask_path)

    if image.shape != mask.shape:
        raise ValueError(f"{subject}: MRI and mask shapes differ")
    if not np.isfinite(image).all() or not np.isin(np.unique(mask), range(-1, 8)).all():
        raise ValueError(f"{subject}: nonfinite MRI or unexpected mask labels")

    foreground = np.argwhere((mask >= 1) & (mask <= 7))

    if len(foreground) == 0:
        raise ValueError(f"{subject}: no foreground labels")

    center = np.median(foreground, axis=0).astype(int)

    # Excluding zero intensities reduces the influence of empty
    valid = image[np.isfinite(image) & (image != 0)]

    if valid.size == 0:
        raise ValueError(f"{subject}: empty MRI")

    vmin, vmax = np.percentile(valid, [1, 99])

    if vmax <= vmin:
        vmax = vmin + 1

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 9),
        constrained_layout=True,
    )

    view_names = [
        "Axis 0",
        "Axis 1",
        "Axis 2",
    ]

    for axis in range(3):
        index = int(center[axis])

        img_slice = get_plane(image, axis, index)
        seg_slice = get_plane(mask, axis, index)

        axes[0, axis].imshow(
            img_slice,
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )

        axes[0, axis].set_title(f"{view_names[axis]} | slice {index} | MRI")

        axes[1, axis].imshow(
            img_slice,
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )

        overlay = np.ma.masked_where(
            (seg_slice <= 0) | (seg_slice > 7),
            seg_slice,
        )

        axes[1, axis].imshow(
            overlay,
            cmap=LABEL_CMAP,
            norm=LABEL_NORM,
            alpha=0.45,
            interpolation="nearest",
        )

        axes[1, axis].set_title(f"{view_names[axis]} | MRI + segmentation")

        for row in range(2):
            axes[row, axis].axis("off")

    labels = sorted(set(np.unique(mask).astype(int).tolist()))

    fig.suptitle(
        f"{split_name.upper()} | {subject}\nShape: {image.shape} | Labels: {labels}",
        fontsize=13,
    )

    split_output = output_dir / split_name
    split_output.mkdir(parents=True, exist_ok=True)

    output_path = split_output / f"{subject}_visual_check.png"

    fig.savefig(
        output_path,
        dpi=130,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[OK] {subject} -> {output_path}")


def main():
    """Render the selected FeTA examples from all three splits."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT, help="Preprocessed FeTA dataset."
    )
    parser.add_argument(
        "--splits", type=Path, default=SPLITS_FILE, help="FeTA subject partitions."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR, help="PNG output directory."
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Visualize all 80 subjects instead of 9 samples",
    )

    args = parser.parse_args()

    with args.splits.open(encoding="utf-8") as f:
        splits = json.load(f)

    total = 0

    for split_name, folder in SPLIT_DIRS.items():
        selected = choose_subjects(
            splits[split_name],
            show_all=args.all,
        )

        print(f"\n===== {split_name.upper()} =====")

        for subject in selected:
            visualize_case(
                subject,
                split_name,
                args.input_dir / folder,
                args.output_dir,
            )

            total += 1

    print("\n===== VISUALIZATION COMPLETE =====")
    print(f"Generated {total} PNG images")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
