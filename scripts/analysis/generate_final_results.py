#!/usr/bin/env python3
"""Generate concise, publication-ready tables and figures for 28 MRI runs.

Usage (from repository root):
    python scripts/analysis/generate_final_results.py
    python scripts/analysis/generate_final_results.py --raw-root results/raw --out-root results
    python scripts/analysis/generate_final_results.py --new-model-a

Dependencies: matplotlib (plots); the CSV analysis uses only Python standard library.
Writes four CSV tables and four figures in PNG and PDF formats.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

# The analysis scripts are run as files (python scripts/analysis/<name>.py) and all import this
# module first: make the repository root importable so that their `from src...` imports work.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SIZES = (5, 10, 15, 20, 30)
FULL_SIZES = {"feta": 48, "bobs": 42}
MODELS = ("A", "B", "C", "D")
SEGMENTATION_METRICS = {
    "dice": "Dice",
    "hd95": "HD95 (mm)",
    "vs": "Volume similarity",
    "assd": "ASSD (mm)",
}
MODEL_NAMES = {
    "A": "U-Net from scratch",
    "B": "Random frozen encoder + decoder",
    "C": "SSL3D frozen encoder + decoder",
    "D": "SSL3D fully fine-tuned",
}
COLORS = {"A": "#2471A3", "B": "#8C6BB1", "C": "#D18D31", "D": "#D04E4E"}


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def stats(values):
    values = [v for v in values if v is not None]
    return (
        (mean(values), stdev(values) if len(values) > 1 else 0.0)
        if values
        else (None, None)
    )


def metric(summary, key, field="mean"):
    item = summary.get(key)
    return number(item.get(field)) if isinstance(item, dict) else None


def fmt(x, precision=4):
    return "—" if x is None else f"{x:.{precision}f}"


def load_json(path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def save_csv(path, records, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    print(f"  CSV: {path}")


def save_plot(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"  FIG: {path.with_suffix('.png')} / .pdf")


def required_runs(raw, new_model_a=False):
    output = {}
    for dataset, full_size in FULL_SIZES.items():
        for model in MODELS:
            output[(dataset, "full", model, full_size)] = (
                raw / "full_data" / dataset / model
            )
        for n in SIZES:
            for model in ("A", "D"):
                output[(dataset, "low", model, n)] = (
                    raw / "label_efficiency" / dataset / f"{model}_{n}_seed0"
                )
    if new_model_a:
        for dataset, full_size in FULL_SIZES.items():
            model_a = raw / "new_model_A" / dataset
            output[(dataset, "full", "A", full_size)] = model_a / "A_full_seed0"
            for n in SIZES:
                output[(dataset, "low", "A", n)] = model_a / f"A_{n}_seed0"
    assert len(output) == 28
    return output


def inspect_runs(raw, new_model_a=False):
    runs = {}
    missing = []
    warnings = []
    for key, folder in required_runs(raw, new_model_a).items():
        dataset, regime, model, target = key
        summary_path = folder / "eval_test_summary.json"
        cases_path = folder / "eval_test_cases.csv"
        if not summary_path.is_file() or not cases_path.is_file():
            missing.append(
                f"{key}: missing {summary_path if not summary_path.is_file() else cases_path}"
            )
            continue
        summary = load_json(summary_path)
        cases = load_csv(cases_path)
        if not cases:
            missing.append(f"{key}: empty {cases_path}")
            continue
        if "case_id" not in cases[0] or "mean_dice" not in cases[0]:
            missing.append(f"{key}: expected 'case_id' and 'mean_dice' in {cases_path}")
            continue
        ids = [r["case_id"] for r in cases]
        if len(set(ids)) != len(ids):
            missing.append(f"{key}: duplicate case IDs")
            continue
        case_means = [number(r["mean_dice"]) for r in cases]
        if any(v is None for v in case_means):
            warnings.append(f"{key}: nonfinite per-case mean Dice values")
        summary_mean = metric(summary, "mean_dice")
        valid_cases = [v for v in case_means if v is not None]
        if summary_mean is None:
            missing.append(f"{key}: missing summary mean_dice.mean")
            continue
        if valid_cases and abs(mean(valid_cases) - summary_mean) > 1e-4:
            warnings.append(f"{key}: per-case mean differs from summary by > 0.0001")
        config = (
            load_json(folder / "config.json")
            if (folder / "config.json").exists()
            else {}
        )
        if new_model_a and model == "A" and config.get("decoder") != "resencl":
            missing.append(f"{key}: expected a plain encoder with the ResEncL decoder")
            continue
        val_path = folder / "eval_val_summary.json"
        validation = load_json(val_path) if val_path.exists() else {}
        real_n = FULL_SIZES[dataset] if regime == "full" else None
        if regime == "low":
            selected = config.get("train_case_ids")
            if isinstance(selected, list):
                real_n = len(selected)
            else:
                # A manifest is an independent source for realized BOBs session counts.
                manifest = raw / "manifests" / f"{dataset}_{target}_seed0.json"
                if manifest.is_file():
                    real_n = len(load_json(manifest).get("case_ids", []))
                else:
                    warnings.append(
                        f"{key}: missing actual train count; using target {target}"
                    )
                    real_n = target
        if summary.get("num_cases") is not None and summary["num_cases"] != len(cases):
            warnings.append(f"{key}: summary num_cases != per-case CSV row count")
        runs[key] = {
            "folder": folder,
            "summary": summary,
            "cases": cases,
            "ids": set(ids),
            "actual_n": real_n,
            "config": config,
            "validation": validation,
        }
    if missing:
        raise RuntimeError(
            "Missing/invalid experiment artifacts:\n" + "\n".join(missing)
        )
    return runs, warnings


def shared_test_checks(runs):
    warnings = []
    for dataset in FULL_SIZES:
        reference = runs[(dataset, "full", "A", FULL_SIZES[dataset])]["ids"]
        for key, run in runs.items():
            if key[0] != dataset:
                continue
            if run["ids"] != reference:
                warnings.append(f"Different test case IDs: {key} vs {dataset} full A")
        if len(reference) != (16 if dataset == "feta" else 14):
            warnings.append(f"Unexpected {dataset} test-set size: {len(reference)}")
    for dataset in FULL_SIZES:
        for n in (*SIZES, FULL_SIZES[dataset]):
            regime = "full" if n == FULL_SIZES[dataset] else "low"
            run_a = runs[(dataset, regime, "A", n)]
            run_d = runs[(dataset, regime, "D", n)]
            a = run_a["actual_n"]
            d = run_d["actual_n"]
            if a != d:
                warnings.append(
                    f"Different actual training set sizes for {dataset} {n}: A {a}, D {d}"
                )
            a_ids = run_a["config"].get("train_case_ids")
            d_ids = run_d["config"].get("train_case_ids")
            if (
                isinstance(a_ids, list)
                and isinstance(d_ids, list)
                and set(a_ids) != set(d_ids)
            ):
                warnings.append(f"Different training cases for {dataset} {n}: A vs D")
    return warnings


def build_tables(runs, tables):
    full, low, per_class, paired = [], [], [], []
    for (dataset, regime, model, target), info in sorted(runs.items()):
        s = info["summary"]
        entry = {
            "dataset": dataset,
            "regime": regime,
            "model": model,
            "model_description": MODEL_NAMES[model],
            "target_cases": target,
            "actual_train_cases": info["actual_n"],
            "test_cases": len(info["cases"]),
            "mean_dice": metric(s, "mean_dice"),
            "std_dice": metric(s, "mean_dice", "std"),
            "validation_mean_dice": metric(info["validation"], "mean_dice"),
            "validation_std_dice": metric(info["validation"], "mean_dice", "std"),
            "source": (info["folder"] / "eval_test_summary.json").as_posix(),
        }
        for name in ("hd95", "vs", "assd"):
            values = [metric(s, f"{name}_{label}") for label in range(1, 8)]
            finite = [value for value in values if value is not None]
            entry[f"mean_{name}"] = mean(finite) if finite else None
            entry[f"{name}_finite_classes"] = len(finite)
        if regime == "full":
            full.append(entry)
        else:
            low.append(entry)
        for k in s:
            if not k.startswith("dice_") or not k[5:].isdigit():
                continue
            class_id = int(k[5:])
            per_class.append(
                {
                    "dataset": dataset,
                    "regime": regime,
                    "model": model,
                    "target_cases": target,
                    "actual_train_cases": info["actual_n"],
                    "class_id": class_id,
                    **{
                        f"{name}_{field}": metric(s, f"{name}_{class_id}", field)
                        for name in SEGMENTATION_METRICS
                        for field in ("mean", "std")
                    },
                }
            )
    # Paired comparisons are computed only when matching subjects exist in both runs.
    for dataset, full_size in FULL_SIZES.items():
        for regime, targets in (("full", (full_size,)), ("low", SIZES)):
            for n in targets:
                key_a, key_d = (dataset, regime, "A", n), (dataset, regime, "D", n)
                a, d = runs[key_a], runs[key_d]
                a_by_id = {r["case_id"]: r for r in a["cases"]}
                d_by_id = {r["case_id"]: r for r in d["cases"]}
                if set(a_by_id) != set(d_by_id):
                    raise RuntimeError(
                        f"Cannot pair A/D test cases for {dataset} {regime} {n}"
                    )
                diffs = []
                for cid in sorted(a_by_id):
                    av = number(a_by_id[cid]["mean_dice"])
                    dv = number(d_by_id[cid]["mean_dice"])
                    if av is None or dv is None:
                        continue
                    diff = dv - av
                    diffs.append(diff)
                    paired.append(
                        {
                            "dataset": dataset,
                            "regime": regime,
                            "target_cases": n,
                            "actual_train_cases": a["actual_n"],
                            "case_id": cid,
                            "A_dice": av,
                            "D_dice": dv,
                            "D_minus_A_dice": diff,
                        }
                    )
                paired_mean, paired_sd = stats(diffs)
                for e in full if regime == "full" else low:
                    if (
                        e["dataset"] == dataset
                        and e["model"] == "D"
                        and e["target_cases"] == n
                    ):
                        e["paired_mean_D_minus_A"] = paired_mean
                        e["paired_std_D_minus_A"] = paired_sd
    full.sort(key=lambda x: (x["dataset"], x["model"]))
    low.sort(key=lambda x: (x["dataset"], x["target_cases"], x["model"]))
    common_fields = [
        "dataset",
        "regime",
        "model",
        "model_description",
        "target_cases",
        "actual_train_cases",
        "test_cases",
        "mean_dice",
        "std_dice",
        *(
            field
            for name in ("hd95", "vs", "assd")
            for field in (f"mean_{name}", f"{name}_finite_classes")
        ),
        "validation_mean_dice",
        "validation_std_dice",
        "source",
    ]
    save_csv(
        tables / "full_data_comparison.csv",
        full,
        common_fields + ["paired_mean_D_minus_A", "paired_std_D_minus_A"],
    )
    for ds in FULL_SIZES:
        save_csv(
            tables / f"label_efficiency_{ds}.csv",
            [r for r in low if r["dataset"] == ds],
            common_fields + ["paired_mean_D_minus_A", "paired_std_D_minus_A"],
        )
    save_csv(
        tables / "per_class_metrics.csv",
        per_class,
        [
            "dataset",
            "regime",
            "model",
            "target_cases",
            "actual_train_cases",
            "class_id",
            *(
                f"{name}_{field}"
                for name in SEGMENTATION_METRICS
                for field in ("mean", "std")
            ),
        ],
    )
    return full, low, paired, per_class


def make_plots(full, low, paired, figures, per_class):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        print(
            f"WARNING: matplotlib unavailable ({exc}); CSV files are ready; install with 'pip install matplotlib numpy'."
        )
        return
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), layout="constrained")
    for ax, ds in zip(axes, FULL_SIZES):
        data = {r["model"]: r for r in full if r["dataset"] == ds}
        positions = np.arange(4)
        for pos, m in zip(positions, MODELS):
            r = data[m]
            ax.bar(pos, r["mean_dice"], color=COLORS[m], width=0.72)
            ax.text(
                pos,
                r["mean_dice"] + 0.007,
                fmt(r["mean_dice"]),
                ha="center",
                fontsize=9,
            )
        ax.set_xticks(positions, MODELS)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Mean test Dice")
        ax.set_title(f"{ds.upper()} — full-data (n={FULL_SIZES[ds]})")
        ax.grid(axis="y", alpha=0.2)
    save_plot(fig, figures / "full_data_comparison")
    plt.close(fig)

    for ds, full_size in FULL_SIZES.items():
        by_model = defaultdict(list)
        for r in low + full:
            if r["dataset"] == ds and r["model"] in ("A", "D"):
                by_model[r["model"]].append(r)
        fig, ax = plt.subplots(figsize=(7.6, 4.7), layout="constrained")
        for model in ("A", "D"):
            ordered = sorted(by_model[model], key=lambda r: r["actual_train_cases"])
            ax.plot(
                [r["actual_train_cases"] for r in ordered],
                [r["mean_dice"] for r in ordered],
                "o-",
                lw=2,
                markersize=6,
                color=COLORS[model],
                label=f"{model} — {MODEL_NAMES[model]}",
            )
        ax.set_title(f"{ds.upper()} — label efficiency (test set)")
        ax.set_xlabel("Labeled training " + ("MRIs" if ds == "feta" else "sessions"))
        ax.set_ylabel("Mean test Dice")
        ax.set_xticks(list(SIZES) + [full_size])
        ax.grid(alpha=0.22)
        ax.legend(frameon=False, fontsize=9)
        save_plot(fig, figures / f"label_efficiency_{ds}")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), layout="constrained")
    for ax, ds in zip(axes, FULL_SIZES):
        a_rows = {
            r["actual_train_cases"]: r
            for r in low + full
            if r["dataset"] == ds and r["model"] == "A"
        }
        d_rows = {
            r["actual_train_cases"]: r
            for r in low + full
            if r["dataset"] == ds and r["model"] == "D"
        }
        ns = sorted(set(a_rows) & set(d_rows))
        gains = [d_rows[n]["mean_dice"] - a_rows[n]["mean_dice"] for n in ns]
        ax.axhline(0, color="#333333", lw=0.8)
        ax.bar(
            [str(n) for n in ns],
            gains,
            color=["#2E9273" if g >= 0 else "#D04E4E" for g in gains],
        )
        for i, gain in enumerate(gains):
            ax.annotate(
                f"{gain:+.4f}",
                (i, gain),
                xytext=(0, 4 if gain >= 0 else -13),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        ax.set_title(ds.upper())
        ax.set_ylabel("Difference in mean test Dice (D − A)")
        ax.set_xlabel("Labeled training cases/sessions")
        ax.grid(axis="y", alpha=0.18)
        ax.margins(y=0.2)
    save_plot(fig, figures / "dice_gain_D_minus_A")
    plt.close(fig)

    for dataset in FULL_SIZES:
        fig, axes = plt.subplots(2, 2, figsize=(8, 5), layout="constrained")
        for axis, (name, title) in zip(axes.flat, SEGMENTATION_METRICS.items()):
            for model in MODELS:
                rows = sorted(
                    (
                        row
                        for row in per_class
                        if row["dataset"] == dataset
                        and row["regime"] == "full"
                        and row["model"] == model
                    ),
                    key=lambda row: row["class_id"],
                )
                values = [row[f"{name}_mean"] for row in rows]
                if any(value is not None for value in values):
                    axis.plot(
                        [row["class_id"] for row in rows],
                        values,
                        marker="o",
                        color=COLORS[model],
                        label=model,
                    )
            axis.set(title=title, xticks=range(1, 8), xlabel="Class ID")
            if axis.lines:
                axis.legend()
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No evaluated masks",
                    ha="center",
                    transform=axis.transAxes,
                )
        save_plot(fig, figures / f"{dataset}_metrics_per_structure")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("results/raw"))
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    model_a_options = parser.add_mutually_exclusive_group()
    model_a_options.add_argument(
        "--new-model-a",
        action="store_true",
        help="Use Model A runs with the shared ResEncL decoder.",
    )
    model_a_options.add_argument(
        "--legacy-model-a",
        action="store_true",
        help="Rebuild the historical comparison using the original Classic U-Net.",
    )
    args = parser.parse_args()
    new_model_a = not args.legacy_model_a
    if args.out_root is None:
        args.out_root = Path(
            "results/shared_decoder" if new_model_a else "results/old_A"
        )
    if new_model_a:
        MODEL_NAMES["A"] = "Plain encoder + ResEncL decoder from scratch"
    figures, tables = args.out_root / "figures", args.out_root / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    runs, warnings = inspect_runs(args.raw_root, new_model_a)
    warnings.extend(shared_test_checks(runs))
    print(f"Loaded {len(runs)}/28 required experiments")
    full, low, paired, per_class = build_tables(runs, tables)
    if not args.no_plot:
        make_plots(full, low, paired, figures, per_class)
    if warnings:
        print("\nData quality warnings (please review):")
        for w in warnings:
            print(" -", w)
    print("\nDONE. Raw inputs unchanged. Tables/figures in", args.out_root)


if __name__ == "__main__":
    main()
