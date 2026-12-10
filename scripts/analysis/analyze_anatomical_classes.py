"""Foreground Dice and HD95 on the full-data test sets."""

from pathlib import Path
from statistics import mean

from generate_final_results import FULL_SIZES, MODELS, load_json, number, save_csv


def class_names(dataset):
    """Resolve tissue names (BOBs9 follows the dHCP DrawEM9 convention)."""
    labels = load_json(Path(__file__).resolve().parents[2] / "configs/labels.json")
    if dataset == "feta":
        return {
            value: name.replace("_", " ")
            for name, value in labels["feta"].items()
            if value
        }
    return {
        value: labels["bobs9_names"][source].replace("_", " ")
        for source, value in labels["bobs9"].items()
        if value
    }


def analyze(runs, tables, dice_axes, hd_axes):
    """Export class-level averages, finite HD95 counts and Dice contrasts."""
    classes, comparisons, hd_summary = [], [], []
    for (dataset, size), dice_axis, hd_axis in zip(
        FULL_SIZES.items(), dice_axes, hd_axes
    ):
        names = class_names(dataset)
        labels = sorted(names)
        model_rows = {}
        all_hd = {}
        for model in MODELS:
            rows = runs[dataset, "full", model, size]["cases"]
            finite_hd = []
            for label in labels:
                dice = [
                    v for row in rows if (v := number(row[f"dice_{label}"])) is not None
                ]
                hd = [
                    v for row in rows if (v := number(row[f"hd95_{label}"])) is not None
                ]
                finite_hd.extend(hd)
                entry = dict(
                    dataset=dataset,
                    model=model,
                    class_id=label,
                    structure=names[label],
                    dice_mean=mean(dice) if dice else "",
                    hd95_mean=mean(hd) if hd else "",
                    cases=len(rows),
                    dice_finite=len(dice),
                    hd95_finite=len(hd),
                    hd95_nonfinite=len(rows) - len(hd),
                )
                classes.append(entry)
                model_rows[model, label] = entry
            all_hd[model] = mean(finite_hd)
            hd_summary.append(
                dict(
                    dataset=dataset,
                    model=model,
                    mean_test_dice=mean(float(row["mean_dice"]) for row in rows),
                    hd95_mean_finite_mm=all_hd[model],
                    hd95_difference_from_a_mm=all_hd[model] - all_hd["A"],
                    hd95_finite=len(finite_hd),
                    hd95_nonfinite=len(labels) * len(rows) - len(finite_hd),
                )
            )

        def delta(left, right, label):
            x, y = (model_rows[model, label]["dice_mean"] for model in (left, right))
            return x - y if x != "" and y != "" else float("nan")

        for label in labels:
            comparisons.append(
                dict(
                    dataset=dataset,
                    class_id=label,
                    structure=names[label],
                    dice_a=model_rows["A", label]["dice_mean"],
                    dice_b=model_rows["B", label]["dice_mean"],
                    dice_c=model_rows["C", label]["dice_mean"],
                    dice_d=model_rows["D", label]["dice_mean"],
                    d_minus_a=delta("D", "A", label),
                    c_minus_b=delta("C", "B", label),
                )
            )
        for offset, (left, right) in zip((-0.17, 0.17), (("D", "A"), ("C", "B"))):
            dice_axis.barh(
                [i + offset for i in range(len(labels))],
                [delta(left, right, label) for label in labels],
                height=0.3,
                label=f"{left} − {right}",
            )
        dice_axis.axvline(0, color="0.4", linewidth=1)
        for model in MODELS:
            distances = [model_rows[model, label]["hd95_mean"] for label in labels]
            hd_axis.plot(
                [v if v != "" else float("nan") for v in distances],
                range(len(labels)),
                "o",
                label=model,
            )
        for axis, xlabel in (
            (dice_axis, "Mean Dice difference"),
            (hd_axis, "Mean finite HD95 (mm)"),
        ):
            axis.set(
                yticks=range(len(labels)),
                yticklabels=[names[label] for label in labels],
                title="FeTA" if dataset == "feta" else "BOBs",
                xlabel=xlabel,
            )
            axis.invert_yaxis()
            axis.legend(fontsize=8)
    for name, records in (
        ("anatomical_class_metrics", classes),
        ("per_class_comparison", comparisons),
        ("hd95_summary", hd_summary),
    ):
        save_csv(tables / f"{name}.csv", records, list(records[0]))
