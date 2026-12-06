"""Join archived epoch times, optional Slurm metadata and test performance."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

from generate_final_results import (
    FULL_SIZES,
    MODELS,
    inspect_runs,
    load_csv,
    load_json,
    metric,
    save_csv,
)

from src.analysis.computational_cost import epoch_cost


def analyze(runs, hardware):
    records = []
    for dataset, size in FULL_SIZES.items():
        for model in MODELS:
            run = runs[dataset, "full", model, size]
            seconds, median_seconds = epoch_cost(
                run["folder"] / "metrics.csv", run["config"]["epochs"]
            )
            entry = hardware.get((dataset, model), {})
            gpu = entry.get("gpu", "")
            gpus = int(entry["gpu_count"]) if gpu else None
            if gpus is not None and (gpus < 1 or not entry.get("source")):
                raise ValueError(
                    f"Missing hardware provenance or valid GPU count: {dataset}/{model}"
                )
            hd95 = [metric(run["summary"], f"hd95_{i}") for i in range(1, 8)]
            finite_hd95 = [value for value in hd95 if value is not None]
            records.append(
                dict(
                    dataset=dataset,
                    model=model,
                    epochs=run["config"]["epochs"],
                    logged_epoch_hours=seconds / 3600,
                    median_epoch_seconds=median_seconds,
                    gpu=gpu,
                    gpu_count=gpus,
                    hardware_source=entry.get("source", ""),
                    gpu_hours_during_logged_epochs=seconds * gpus / 3600
                    if gpus
                    else None,
                    test_dice=metric(run["summary"], "mean_dice"),
                    hd95_mean_of_finite_class_means=mean(finite_hd95)
                    if finite_hd95
                    else None,
                )
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("results/raw"))
    parser.add_argument(
        "--hardware-csv", type=Path, help="dataset,model,gpu,gpu_count,source"
    )
    parser.add_argument(
        "--timing-root", type=Path, help="<dataset>/<model>/inference_timings.json"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/shared_decoder/computational_cost"),
    )
    args = parser.parse_args()
    runs, warnings = inspect_runs(args.raw_root, new_model_a=True)
    if warnings:
        raise ValueError("\n".join(warnings))
    hardware = {}
    for row in load_csv(args.hardware_csv) if args.hardware_csv else []:
        key = row["dataset"], row["model"]
        if key in hardware or key[0] not in FULL_SIZES or key[1] not in MODELS:
            raise ValueError(f"Invalid or duplicate hardware row: {key}")
        hardware[key] = row
    records = analyze(runs, hardware)
    save_csv(args.out_dir / "training_cost.csv", records, list(records[0]))
    if args.timing_root:
        inference = benchmark_summary(runs, args.timing_root)
        save_csv(args.out_dir / "inference_cost.csv", inference, list(inference[0]))


def benchmark_summary(runs, root):
    records = []
    conditions = (
        "device_type",
        "gpu",
        "cuda",
        "torch_version",
        "patch",
        "overlap",
        "amp",
    )
    for dataset, size in FULL_SIZES.items():
        reference = None
        for model in MODELS:
            measured = load_json(root / dataset / model / "inference_timings.json")
            setup = {field: measured[field] for field in conditions}
            if reference is None:
                reference = setup
            if setup != reference:
                raise ValueError(
                    f"Different inference conditions for {dataset}/{model}"
                )
            times = measured["seconds_by_case"]
            run = runs[dataset, "full", model, size]
            if (
                set(times) != run["ids"]
                or setup["patch"] != [run["config"]["patch_size"]] * 3
                or setup["overlap"] != run["config"]["val_overlap"]
                or not all(
                    math.isfinite(value) and value > 0 for value in times.values()
                )
            ):
                raise ValueError(f"Invalid inference benchmark for {dataset}/{model}")
            records.append(
                dict(
                    dataset=dataset,
                    model=model,
                    cases=len(times),
                    mean_seconds=mean(times.values()),
                    median_seconds=median(times.values()),
                    **setup,
                )
            )
    return records


if __name__ == "__main__":
    main()
