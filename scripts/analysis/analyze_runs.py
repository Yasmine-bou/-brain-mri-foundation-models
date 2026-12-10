"""Inspect validation and test metrics from explicitly selected run directories."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    """Write records using the first row's field order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_cases(run, split, rows):
    """Summarize finite values while retaining counts of undefined metrics."""
    if not rows:
        raise ValueError(f"{run}: empty {split} case CSV")
    case_ids = [row["case_id"] for row in rows]
    if any(not case_id for case_id in case_ids) or len(set(case_ids)) != len(rows):
        raise ValueError(f"{run}: missing or duplicate {split} case IDs")

    summary = []
    for metric in [
        "mean_dice",
        *(
            f"{kind}_{label}"
            for kind in ("dice", "hd95", "vs", "assd")
            for label in range(1, 8)
        ),
    ]:
        if metric not in rows[0]:
            continue
        values = [float(row[metric]) for row in rows]
        finite = [value for value in values if math.isfinite(value)]
        summary.append(
            {
                "run": run,
                "split": split,
                "metric": metric,
                "mean": statistics.mean(finite) if finite else "",
                "case_sd": statistics.pstdev(finite) if finite else "",
                "n_cases": len(rows),
                "n_finite": len(finite),
                "n_nan": sum(math.isnan(value) for value in values),
                "n_inf": sum(math.isinf(value) for value in values),
            }
        )
    return summary


def plot_run(destination, curves, split_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
        for axis, key, label in zip(
            axes,
            ("train_loss", "val_mean_dice"),
            ("Training loss", "Validation mean Dice"),
        ):
            points = [
                (int(row["epoch"]) + 1, float(row[key]))
                for row in curves
                if row.get(key) and math.isfinite(float(row[key]))
            ]
            if points:
                axis.plot(*zip(*points), marker="o" if key == "val_mean_dice" else None)
                axis.set(xlabel="Epoch", ylabel=label)
                axis.grid(alpha=0.25)
            else:
                axis.set_visible(False)
        fig.savefig(destination / "training.pdf")
        plt.close(fig)

    for split, rows in split_rows.items():
        metrics = [
            (kind, name)
            for kind, name in (
                ("dice", "Dice"),
                ("hd95", "HD95 (mm)"),
                ("vs", "Volume similarity"),
                ("assd", "ASSD (mm)"),
            )
            if any(f"{kind}_{label}" in rows[0] for label in range(1, 8))
        ]
        if not metrics:
            continue
        fig, axes = plt.subplots(
            1,
            len(metrics),
            figsize=(3.5 * len(metrics), 2.8),
            layout="constrained",
            squeeze=False,
        )
        for axis, (kind, label) in zip(axes[0], metrics):
            samples = {}
            for tissue in range(1, 8):
                key = f"{kind}_{tissue}"
                values = [
                    float(row[key])
                    for row in rows
                    if row.get(key) and math.isfinite(float(row[key]))
                ]
                if values:
                    samples[tissue] = values
            if samples:
                axis.boxplot(list(samples.values()), positions=list(samples))
                axis.set(xlabel="Class ID", ylabel=label, xticks=range(1, 8))
                axis.grid(axis="y", alpha=0.25)
            else:
                axis.set_visible(False)
        fig.savefig(destination / f"{split}_per_class.pdf")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, default=Path("results/run_analysis"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if len({run.name for run in args.runs}) != len(args.runs):
        parser.error("Run directory names must be unique.")

    summary = []
    for run in args.runs:
        config_path = run / "config.json"
        metrics_path = run / "metrics.csv"
        config = (
            json.loads(config_path.read_text(encoding="utf-8"))
            if config_path.is_file()
            else {}
        )
        curves = read_csv(metrics_path) if metrics_path.is_file() else []
        split_rows = {}
        for split in ("val", "test"):
            source = run / f"eval_{split}_cases.csv"
            if source.is_file():
                split_rows[split] = read_csv(source)
            else:
                print(f"{run.name}: no {split} case CSV")
        if not curves and not split_rows:
            parser.error(f"No analysis inputs found in {run}.")
        destination = args.out_dir / run.name
        for split, rows in split_rows.items():
            split_summary = summarize_cases(run.name, split, rows)
            metadata = {
                key: config.get(key, "") for key in ("dataset", "patch_size", "seed")
            }
            summary.extend(
                {"source": str(run / f"eval_{split}_cases.csv"), **metadata, **row}
                for row in split_summary
            )
            ranked = sorted(
                (row for row in rows if math.isfinite(float(row["mean_dice"]))),
                key=lambda row: (float(row["mean_dice"]), row["case_id"]),
            )
            if ranked:
                destination.mkdir(parents=True, exist_ok=True)
                write_csv(destination / f"{split}_cases_ranked.csv", ranked)
        if not args.no_plots:
            destination.mkdir(parents=True, exist_ok=True)
            plot_run(destination, curves, split_rows)
    if summary:
        write_csv(args.out_dir / "metrics_by_run.csv", summary)
    print(f"Analysis output directory: {args.out_dir}")


if __name__ == "__main__":
    main()
