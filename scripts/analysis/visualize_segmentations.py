"""Render selected test scans from real, score-verified A/B/C/D predictions."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from analyze_anatomical_classes import class_names
from generate_final_results import FULL_SIZES, MODELS, inspect_runs, load_csv, save_plot

DATASETS = {"feta": "Dataset101_FeTA", "bobs": "Dataset102_BOBs"}
COLORS = ("#54b4e9", "#efa62a", "#fbf28a", "#007b59", "#2f55cf", "#ab4b88", "#dc5342")


def plot_case(axes, image, target, predictions, difficult):
    index = int(np.argmax(np.count_nonzero(target, axis=(1, 2))))
    sl = image[index]
    gt = target[index]
    limits = np.percentile(sl[gt > 0], [1, 99])
    for axis in axes:
        axis.imshow(sl, cmap="gray", vmin=limits[0], vmax=limits[1], origin="lower")
        axis.axis("off")
    cmap = ListedColormap(COLORS)
    for axis, mask in zip(axes[1:], [gt, *(predictions[m][index] for m in MODELS)]):
        axis.imshow(
            np.ma.masked_equal(mask, 0),
            cmap=cmap,
            vmin=1,
            vmax=7,
            alpha=0.78,
            interpolation="nearest",
            origin="lower",
        )
    if difficult:
        for axis, model in zip(axes[6:], ("A", "D")):
            prediction = predictions[model][index]
            axis.imshow(
                np.ma.masked_where(prediction == gt, np.ones_like(gt)),
                cmap=ListedColormap(["#ff3b57"]),
                alpha=0.7,
                origin="lower",
            )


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
            score, float(row[f"dice_{label}"]), atol=1e-6, rtol=0, equal_nan=True
        ):
            raise ValueError(
                f"{path} does not reproduce the saved Dice for class {label}"
            )
    return predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction-root",
        type=Path,
        required=True,
        help="Folder containing <dataset>/<model>/<case_id>.npz",
    )
    parser.add_argument("--raw-root", type=Path, default=Path("results/raw"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-root", type=Path, default=Path("results/shared_decoder"))
    args = parser.parse_args()
    selection = load_csv(args.out_root / "tables/qualitative_selection.csv")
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

    runs, _ = inspect_runs(args.raw_root, new_model_a=True)
    for role in ("median", "difficult"):
        difficult = role == "difficult"
        selected = [row for row in selection if row["role"] == role]
        titles = ["T2w MRI", "Reference", *MODELS]
        if difficult:
            titles += ["A errors", "D errors"]
        fig, axes = plt.subplots(
            len(selected),
            len(titles),
            figsize=(1.35 * len(titles), 4.8),
            layout="constrained",
            squeeze=False,
        )
        for axis, title in zip(axes[0], titles):
            axis.set_title(title, fontsize=9)
        for index, (row, panel) in enumerate(zip(selected, axes)):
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
                cases = runs[dataset, "full", model, FULL_SIZES[dataset]]["cases"]
                metrics = next(entry for entry in cases if entry["case_id"] == case)
                predictions[model] = verified_prediction(
                    args.prediction_root / dataset / model / f"{case}.npz",
                    target,
                    metrics,
                )
            plot_case(panel, image, target, predictions, difficult)
            panel[0].text(
                0,
                1.02,
                "FeTA" if dataset == "feta" else "BOBs",
                transform=panel[0].transAxes,
                fontsize=8,
            )
            names = class_names(dataset)
            axes[index, -1].legend(
                handles=[
                    Patch(color=color, label=names[label])
                    for label, color in enumerate(COLORS, 1)
                ],
                loc="upper right",
                bbox_to_anchor=(1.0, -0.02),
                ncol=2,
                fontsize=6,
                frameon=False,
            )
        name = "qualitative_difficult_cases" if difficult else "qualitative_comparison"
        save_plot(fig, args.out_root / "figures" / name)
        plt.close(fig)


if __name__ == "__main__":
    main()
