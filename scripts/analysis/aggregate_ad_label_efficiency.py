"""Aggregate per-case test artifacts from A/D label-efficiency runs."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scripts.analysis.analyze_runs import read_csv, summarize_cases, write_csv
from src.datasets.subset_manifest import group_cases

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {"feta": (48, 16, 128), "bobs": (42, 14, 160)}


def collect(model, run):
    """Validate split membership and collect per-run and per-class test metrics."""
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    dataset, seed = config["dataset"], config["seed"]
    full_count, test_count, patch = EXPECTED[dataset]
    split_file = ROOT / "data/splits" / f"{dataset}_splits.json"
    official = json.loads(split_file.read_text(encoding="utf-8"))
    if config["patch_size"] != patch:
        raise ValueError(f"{run}: expected patch size {patch}")
    train = set(config["train_case_ids"])
    train_groups = group_cases(dataset, train)
    subset = config.get("training_subset")
    if (
        not set(train_groups) <= set(official["train"])
        or len(train) != len(config["train_case_ids"])
        or (
            subset is None
            and (
                len(train) != full_count or set(train_groups) != set(official["train"])
            )
        )
        or (subset is not None and set(subset["case_ids"]) != train)
    ):
        raise ValueError(f"{run}: incompatible training case IDs")

    cases = read_csv(run / "eval_test_cases.csv")
    test = {row["case_id"] for row in cases}
    if len(test) != test_count or set(group_cases(dataset, test)) != set(
        official["test"]
    ):
        raise ValueError(f"{run}: test cases disagree with the official split")
    if not all(f"hd95_{i}" in cases[0] for i in range(1, 8)):
        raise ValueError(f"{run}: missing per-class HD95 columns")
    metrics = summarize_cases(run.name, "test", cases)
    dice = next(row for row in metrics if row["metric"] == "mean_dice")
    hd95 = [row for row in metrics if row["metric"].startswith("hd95_")]
    class_means = [row["mean"] for row in hd95 if row["n_finite"]]
    record = {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "subset_seed": subset["subset_seed"] if subset is not None else "",
        "target_cases": subset["target_cases"] if subset is not None else full_count,
        "actual_cases": len(train),
        "participants": len(train_groups),
        "full_data": subset is None,
        "test_cases": len(test),
        "test_dice_mean": dice["mean"],
        "test_dice_case_sd": dice["case_sd"],
        "test_dice_n_finite": dice["n_finite"],
        "hd95_mm_mean_of_finite_class_means": statistics.mean(class_means)
        if class_means
        else "",
        "hd95_classes_with_finite_values": len(class_means),
        "hd95_nan": sum(row["n_nan"] for row in hd95),
        "hd95_inf": sum(row["n_inf"] for row in hd95),
        "run": str(run),
    }
    return record, metrics, train, test


def plot(records, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = sorted({row["dataset"] for row in records})
    fig, axes = plt.subplots(
        1,
        len(datasets),
        squeeze=False,
        figsize=(4 * len(datasets), 3.4),
        layout="constrained",
    )
    for axis, dataset in zip(axes[0], datasets):
        series = defaultdict(list)
        for row in records:
            if row["dataset"] == dataset and row["test_dice_mean"] != "":
                series[(row["model"], row["seed"], row["subset_seed"])].append(row)
        for (model, seed, subset_seed), rows in sorted(
            series.items(), key=lambda item: str(item[0])
        ):
            ordered = sorted(rows, key=lambda row: row["actual_cases"])
            label = f"{model}, seed {seed}"
            label += " (full)" if subset_seed == "" else f", subset {subset_seed}"
            axis.plot(
                [r["actual_cases"] for r in ordered],
                [r["test_dice_mean"] for r in ordered],
                marker="o" if subset_seed != "" else "s",
                label=label,
            )
        axis.set(
            title={"feta": "FeTA", "bobs": "BOBs"}[dataset],
            xlabel="Labeled training volumes"
            if dataset == "feta"
            else "Labeled training sessions",
            ylabel="Test mean Dice",
        )
        axis.grid(alpha=0.25)
        if series:
            axis.legend(fontsize="small")
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", metavar="MODEL=RUN_DIR")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    compared = defaultdict(dict)
    records, details = [], []
    for spec in args.runs:
        model, _, directory = spec.partition("=")
        if model not in ("A", "D") or not directory:
            parser.error(f"Expected A=RUN_DIR or D=RUN_DIR, got {spec}")
        record, metrics, train, test = collect(model, Path(directory))
        key = tuple(
            record[field]
            for field in ("dataset", "seed", "subset_seed", "target_cases")
        )
        pair = compared[key]
        if model in pair or (pair and (train, test) != next(iter(pair.values()))[:2]):
            parser.error(f"Duplicate run or A/D case mismatch at {key}")
        pair[model] = (train, test, record)
        records.append(record)
        details.extend(
            {**record, **metric, "run": str(Path(directory))} for metric in metrics
        )

    gaps = []
    for pair in compared.values():
        if set(pair) == {"A", "D"}:
            a, d = (pair[model][2] for model in ("A", "D"))
            if all(
                isinstance(r["test_dice_mean"], (int, float))
                and math.isfinite(r["test_dice_mean"])
                for r in (a, d)
            ):
                gaps.append(
                    {
                        key: a[key]
                        for key in (
                            "dataset",
                            "seed",
                            "subset_seed",
                            "target_cases",
                            "actual_cases",
                            "participants",
                        )
                    }
                    | {"test_dice_D_minus_A": d["test_dice_mean"] - a["test_dice_mean"]}
                )
    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.out_dir / "test_by_run.csv", records)
    write_csv(args.out_dir / "test_by_class.csv", details)
    if gaps:
        write_csv(args.out_dir / "paired_dice.csv", gaps)
    if not args.no_plot:
        plot(records, args.out_dir / "test_dice_vs_labels.pdf")


if __name__ == "__main__":
    main()
