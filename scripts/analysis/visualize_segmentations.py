"""Render selected test scans from real, score-verified A/B/C/D predictions."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_anatomical_classes import class_names
from generate_final_results import FULL_SIZES, MODELS, inspect_runs, load_csv, save_plot
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

DATASETS = {"feta": "Dataset101_FeTA", "bobs": "Dataset102_BOBs"}
# Masks re-exported on a GPU differ from the archived run by a few voxels (mixed
# precision): up to 3e-4 per-class Dice for model A on the shared checkpoints.
# A mask from another model or scan differs by more than 1e-2.
DICE_TOLERANCE = 1e-3
# One colour per tissue, shared by both datasets (BOBs "cortical grey matter" is
# drawn as FeTA "grey matter"). Red is kept for error voxels only.
TISSUE_COLORS = {
    "external csf": "#54b4e9",
    "grey matter": "#efa62a",
    "white matter": "#fbf28a",
    "ventricles": "#007b59",
    "cerebellum": "#2f55cf",
    "deep grey matter": "#ab4b88",
    "brainstem": "#8c6d31",
    "hippocampus and amygdala": "#b8e186",
}
ERROR_COLOR = "#ff3b57"
DATASET_NAMES = {"feta": "FeTA", "bobs": "BOBs"}
FIGURE_WIDTH = 7.2  # inches, full page width of the report
CROP_MARGIN = 4  # voxels kept around the reference mask


def tissue(name):
    return "grey matter" if name == "cortical grey matter" else name


def plot_case(axes, image, target, predictions, names, difficult, plane=0):
    """Draw one scan: MRI, reference, A-D, and for difficult cases A and D errors."""
    if image.shape != target.shape or not np.isfinite(image).all() or not target.any():
        raise ValueError("Expected aligned MRI and nonempty reference mask")
    reference = np.moveaxis(target, plane, 0)
    index = int(np.argmax(np.count_nonzero(reference, axis=(1, 2))))
    sl = np.take(image, index, axis=plane)
    gt = reference[index]
    slices = {
        model: np.take(array, index, axis=plane) for model, array in predictions.items()
    }
    limits = np.percentile(sl[gt > 0], [1, 99])
    rows, cols = np.nonzero(gt)
    half = (max(np.ptp(rows), np.ptp(cols)) + 1) / 2 + CROP_MARGIN
    centre = ((rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2)
    cmap = ListedColormap([TISSUE_COLORS[tissue(names[v])] for v in range(1, 8)])
    for axis in axes:
        axis.imshow(sl, cmap="gray", vmin=limits[0], vmax=limits[1], origin="lower")
        axis.set_xlim(centre[1] - half, centre[1] + half)
        axis.set_ylim(centre[0] - half, centre[0] + half)
        axis.axis("off")
    for axis, mask in zip(axes[1:], [gt, *(slices[m] for m in MODELS)]):
        axis.imshow(
            np.ma.masked_equal(mask, 0),
            cmap=cmap,
            vmin=0.5,
            vmax=7.5,
            alpha=0.78,
            interpolation="nearest",
            origin="lower",
        )
    if difficult:
        for axis, model in zip(axes[6:], ("A", "D")):
            axis.imshow(
                np.ma.masked_where(slices[model] == gt, np.ones_like(gt)),
                cmap=ListedColormap([ERROR_COLOR]),
                alpha=0.8,
                interpolation="nearest",
                origin="lower",
            )


def draw_figure(cases, difficult, plane=0):
    """cases: list of (dataset, image, target, {model: prediction}). Returns the figure."""
    titles = ["T2w MRI", "Reference", *MODELS]
    if difficult:
        titles += ["A errors", "D errors"]
    side = FIGURE_WIDTH / len(titles)
    fig, axes = plt.subplots(
        len(cases),
        len(titles),
        figsize=(FIGURE_WIDTH, side * len(cases)),
        squeeze=False,
        gridspec_kw={"wspace": 0.03, "hspace": 0.03},
    )
    # Edges at the figure border: save_plot uses a tight bounding box, which
    # keeps the titles above and the legend below.
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    for axis, title in zip(axes[0], titles):
        axis.set_title(title, fontsize=8)
    shown = {}
    for (dataset, image, target, predictions), panel in zip(cases, axes):
        names = class_names(dataset)
        plot_case(panel, image, target, predictions, names, difficult, plane)
        panel[0].text(
            -0.06,
            0.5,
            DATASET_NAMES[dataset],
            transform=panel[0].transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=8,
        )
        for name in names.values():
            shown.setdefault(tissue(name), set()).add(DATASET_NAMES[dataset])
    datasets = {DATASET_NAMES[case[0]] for case in cases}
    handles = [
        Patch(
            color=color,
            label=name
            if shown[name] == datasets
            else f"{name} ({min(shown[name])} only)",
        )
        for name, color in TISSUE_COLORS.items()
        if name in shown
    ]
    if difficult:
        handles.append(Patch(color=ERROR_COLOR, label="error (differs from reference)"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        fontsize=7,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.2,
    )
    return fig


def verified_prediction(path, target, row):
    with np.load(path, allow_pickle=False) as payload:
        predicted = payload["prediction"]
    if predicted.shape != target.shape or not np.isin(predicted, range(8)).all():
        raise ValueError(f"Invalid array shape or labels in {path}")
    for label in range(1, 8):
        p, t = predicted == label, target == label
        total = np.count_nonzero(p) + np.count_nonzero(t)
        score = 2 * np.count_nonzero(p & t) / total if total else np.nan
        if not np.isclose(
            score,
            float(row[f"dice_{label}"]),
            atol=DICE_TOLERANCE,
            rtol=0,
            equal_nan=True,
        ):
            raise ValueError(
                f"{path} does not reproduce the saved Dice for class {label}: "
                f"{score:.6f} instead of {float(row[f'dice_{label}']):.6f}"
            )
    return predicted


def quality_review(runs, data, figures):
    """Export three central MRI planes per test case for blinded review."""
    import blosc2
    from matplotlib.backends.backend_pdf import PdfPages

    figures.mkdir(parents=True, exist_ok=True)
    for dataset, size in FULL_SIZES.items():
        source = data / "nnUNet_preprocessed" / DATASETS[dataset] / "SSL3D_test"
        with PdfPages(figures / f"qualitative_quality_review_{dataset}.pdf") as pdf:
            for case in sorted(runs[dataset, "full", "A", size]["ids"]):
                image = np.asarray(
                    blosc2.open(str(source / f"{case}.b2nd"), mode="r")[0]
                )
                valid = image[np.isfinite(image) & (image != 0)]
                if image.ndim != 3 or not valid.size:
                    raise ValueError(f"Invalid review MRI for {case}")
                limits = np.percentile(valid, [1, 99])
                fig, axes = plt.subplots(1, 3, figsize=(8, 3), layout="constrained")
                for plane, axis in enumerate(axes):
                    sl = np.take(image, image.shape[plane] // 2, axis=plane)
                    axis.imshow(
                        sl, cmap="gray", vmin=limits[0], vmax=limits[1], origin="lower"
                    )
                    axis.set_title(f"Array axis {plane}")
                    axis.axis("off")
                fig.suptitle(case)
                pdf.savefig(fig)
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction-root",
        type=Path,
        help="Folder containing <dataset>/<model>/<case_id>.npz",
    )
    parser.add_argument("--raw-root", type=Path, default=Path("results/raw"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-root", type=Path, default=Path("results/shared_decoder"))
    parser.add_argument("--selection", type=Path, help="CSV with dataset,role,case_id.")
    parser.add_argument(
        "--quality-review",
        action="store_true",
        help="Render blinded MRI-only review PDFs for both test splits.",
    )
    parser.add_argument(
        "--plane",
        type=int,
        choices=range(3),
        default=0,
        help="Axis of the preprocessed array perpendicular to the plotted slice.",
    )
    args = parser.parse_args()
    if args.quality_review:
        runs, _ = inspect_runs(args.raw_root)
        quality_review(runs, args.data_root, args.out_root / "figures")
        return
    if args.prediction_root is None:
        parser.error("--prediction-root is required for segmentation comparisons")
    selection = load_csv(
        args.selection or args.out_root / "tables/qualitative_selection.csv"
    )
    roles = sorted({row["role"] for row in selection})
    if not roles or any(not role.replace("_", "").isalnum() for role in roles):
        raise ValueError(
            "Expected nonempty selection and roles made of letters, digits or underscores"
        )
    missing = [
        path
        for row in selection
        for model in MODELS
        if not (
            path := args.prediction_root
            / row["dataset"]
            / model
            / f"{row['case_id']}.npz"
        ).is_file()
    ]
    if missing:
        raise SystemExit("Missing prediction files:\n" + "\n".join(map(str, missing)))
    import blosc2

    runs, _ = inspect_runs(args.raw_root)
    for role in roles:
        cases = []
        for row in (row for row in selection if row["role"] == role):
            dataset, case = row["dataset"], row["case_id"]
            source = (
                args.data_root
                / "nnUNet_preprocessed"
                / DATASETS[dataset]
                / "SSL3D_test"
            )
            image = np.asarray(blosc2.open(str(source / f"{case}.b2nd"), mode="r")[0])
            target = np.maximum(
                np.asarray(blosc2.open(str(source / f"{case}_seg.b2nd"), mode="r")[0]),
                0,
            )
            predictions = {}
            for model in MODELS:
                cases_run = runs[dataset, "full", model, FULL_SIZES[dataset]]["cases"]
                metrics = next(entry for entry in cases_run if entry["case_id"] == case)
                predictions[model] = verified_prediction(
                    args.prediction_root / dataset / model / f"{case}.npz",
                    target,
                    metrics,
                )
            cases.append((dataset, image, target, predictions))
        fig = draw_figure(cases, role != "median", args.plane)
        name = {
            "difficult": "qualitative_difficult_cases",
            "median": "qualitative_comparison",
        }.get(role, f"qualitative_{role}")
        if args.plane:
            name += f"_axis{args.plane}"
        save_plot(fig, args.out_root / "figures" / name)
        plt.close(fig)


if __name__ == "__main__":
    main()
