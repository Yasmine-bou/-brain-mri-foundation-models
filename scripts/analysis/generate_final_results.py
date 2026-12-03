#!/usr/bin/env python3
"""Generate concise, publication-ready tables and figures for 28 MRI runs.

Usage (from repository root):
    python scripts/analysis/generate_final_results.py
    python scripts/analysis/generate_final_results.py --raw-root results/raw --out-root results

Dependencies: matplotlib (plots); the CSV analysis uses only Python standard library.
Never modifies raw data. Writes four CSV tables, four PNG/PDF figures and one summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SIZES = (5, 10, 15, 20, 30)
FULL_SIZES = {"feta": 48, "bobs": 42}
MODELS = ("A", "B", "C", "D")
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
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"  CSV: {path}")


def save_plot(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"  FIG: {path.with_suffix('.png')} / .pdf")


def required_runs(raw):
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
    assert len(output) == 28
    return output


def inspect_runs(raw):
    runs = {}
    missing = []
    warnings = []
    for key, folder in required_runs(raw).items():
        dataset, regime, _, target = key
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
        for n in SIZES:
            a = runs[(dataset, "low", "A", n)]["actual_n"]
            d = runs[(dataset, "low", "D", n)]["actual_n"]
            if a != d:
                warnings.append(
                    f"Different actual training set sizes for {dataset} {n}: A {a}, D {d}"
                )
            a_ids = runs[(dataset, "low", "A", n)]["config"].get("train_case_ids")
            d_ids = runs[(dataset, "low", "D", n)]["config"].get("train_case_ids")
            if (
                isinstance(a_ids, list)
                and isinstance(d_ids, list)
                and set(a_ids) != set(d_ids)
            ):
                warnings.append(f"Different training cases for {dataset} {n}: A vs D")
    return warnings


def build_tables(runs, tables):
    full, low, per_class, per_case, paired = [], [], [], [], []
    class_names = defaultdict(set)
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
            "source": str(info["folder"] / "eval_test_summary.json"),
        }
        if regime == "full":
            full.append(entry)
        else:
            low.append(entry)
        for k in s:
            if not k.startswith("dice_") or not k[5:].isdigit():
                continue
            class_id = int(k[5:])
            class_names[dataset].add(class_id)
            per_class.append(
                {
                    "dataset": dataset,
                    "regime": regime,
                    "model": model,
                    "target_cases": target,
                    "actual_train_cases": info["actual_n"],
                    "class_id": class_id,
                    "dice_mean": metric(s, k),
                    "dice_std": metric(s, k, "std"),
                    "hd95_mean": metric(s, f"hd95_{class_id}"),
                    "hd95_std": metric(s, f"hd95_{class_id}", "std"),
                }
            )
        for r in info["cases"]:
            row = {
                "dataset": dataset,
                "regime": regime,
                "model": model,
                "target_cases": target,
                "actual_train_cases": info["actual_n"],
                "case_id": r["case_id"],
            }
            for key, val in r.items():
                if key != "case_id":
                    row[key] = number(val)
            per_case.append(row)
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
            "dice_mean",
            "dice_std",
            "hd95_mean",
            "hd95_std",
        ],
    )
    return full, low, per_class, paired


def make_plots(full, low, per_class, paired, figures):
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


def write_report(path, runs, full, low, warnings, legacy_model_a):
    lines = [
        "# Segmentation experiments — 28-run results",
        "",
        "Generated from the original per-run JSON and per-case CSV files.",
        "",
    ]
    if legacy_model_a:
        lines += [
            (
                "**Analysis pipeline preview.** Model A uses the original Classic "
                "3D U-Net. These results were used to check the analysis and the "
                "generation of figures and tables. The comparison with the shared "
                "ResEncL decoder will use the new Model A runs."
            ),
            "",
        ]
    lines += [
        "## Full-data comparison (mean test Dice ± case-level std)",
        "",
        "| Dataset | A | B | C | D |",
        "|---|---:|---:|---:|---:|",
    ]
    for ds in FULL_SIZES:
        entries = {r["model"]: r for r in full if r["dataset"] == ds}
        values = [
            f"{fmt(entries[m]['mean_dice'])} ± {fmt(entries[m]['std_dice'])}"
            for m in MODELS
        ]
        lines.append(f"| {ds.upper()} | " + " | ".join(values) + " |")
    lines += ["", "## Label efficiency (test set)", ""]
    for ds in FULL_SIZES:
        lines += [
            f"### {ds.upper()}",
            "",
            "| Labeled cases/sessions | A Dice | D Dice | D − A |",
            "|---:|---:|---:|---:|",
        ]
        a = {
            r["actual_train_cases"]: r
            for r in full + low
            if r["dataset"] == ds and r["model"] == "A"
        }
        d = {
            r["actual_train_cases"]: r
            for r in full + low
            if r["dataset"] == ds and r["model"] == "D"
        }
        for n in sorted(set(a) & set(d)):
            av, dv = a[n]["mean_dice"], d[n]["mean_dice"]
            lines.append(f"| {n} | {fmt(av)} | {fmt(dv)} | {dv - av:+.4f} |")
        lines.append("")
    lines += [
        "## Interpretation & caveats",
        "",
        "- A and D use different architectures, so D − A is not a causal estimate of pretraining alone.",
        "- This study uses one low-data subset seed (0); these points are not averages across subset seeds.",
        "- The same original test set is used at every labeled-data budget; differences are paired by test case.",
        "- Mean Dice is an average over segmentation classes/cases as defined by the experiment evaluators.",
        "- Numerical differences are descriptive, not evidence of statistical significance on their own.",
        "- Test metrics must not be used to select new hyperparameters or checkpoints.",
        "",
        "## Data quality checks",
        "",
        f"- Expected experiments found: **{len(runs)}/28**.",
        f"- Warnings: **{len(warnings)}**.",
    ]
    lines += [f"- {w}" for w in warnings]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  REPORT: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("results/raw"))
    parser.add_argument("--out-root", type=Path, default=Path("results"))
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--legacy-model-a",
        action="store_true",
        help="Label the report as an analysis preview using the original Classic U-Net.",
    )
    args = parser.parse_args()
    figures, tables = args.out_root / "figures", args.out_root / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    runs, warnings = inspect_runs(args.raw_root)
    warnings.extend(shared_test_checks(runs))
    print(f"Loaded {len(runs)}/28 required experiments")
    full, low, per_class, paired = build_tables(runs, tables)
    if not args.no_plot:
        make_plots(full, low, per_class, paired, figures)
    write_report(
        args.out_root / "RESULTS_SUMMARY.md",
        runs,
        full,
        low,
        warnings,
        args.legacy_model_a,
    )
    if warnings:
        print("\nData quality warnings (please review):")
        for w in warnings:
            print(" -", w)
    print("\nDONE. Raw inputs unchanged. Tables/figures in", args.out_root)


if __name__ == "__main__":
    main()
