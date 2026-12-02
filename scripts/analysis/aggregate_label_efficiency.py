"""Summarise the label-efficiency experiment: frozen pretrained vs frozen random encoder.

Reads every ``results.json`` written by ``scripts/training/train_frozen_decoder.py``
and prints, for each number of labelled training subjects, the mean +- standard
deviation over seeds of the mean Dice (and of the mean HD95) of each encoder, and
the per-seed gap pretrained - random. Also writes a CSV and, if matplotlib is
available, a figure.

Run from the repository root (standard library only for the table):
    python scripts/analysis/aggregate_label_efficiency.py
    python scripts/analysis/aggregate_label_efficiency.py --runs-dir outputs/frozen_decoder
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENCODERS = ("pretrained", "random")


def load_runs(runs_dir: Path) -> list[dict]:
    """One record per finished run: encoder, n, seed, mean Dice, mean HD95."""
    runs = []
    for path in sorted(runs_dir.glob("*/results.json")):
        res = json.loads(path.read_text())
        final = res["final"]
        hd95 = [
            v for k, v in final.items() if k.startswith("hd95_") and math.isfinite(v)
        ]
        runs.append(
            {
                "run": path.parent.name,
                "encoder": res["encoder"],
                "n": res["num_train_subjects"],
                "seed": res["seed"],
                "split": res["final_split"],
                "dice": final["mean_dice"],
                "hd95": statistics.mean(hd95) if hd95 else float("nan"),
            }
        )
    return runs


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 if there is a single value)."""
    return statistics.mean(values), (
        statistics.stdev(values) if len(values) > 1 else 0.0
    )


def summarise(runs: list[dict]) -> list[dict]:
    """Mean +- std over seeds for each (n, encoder), plus the pretrained - random gap."""
    by_key = defaultdict(dict)  # (n, encoder) -> {seed: run}
    for r in runs:
        by_key[(r["n"], r["encoder"])][r["seed"]] = r

    rows = []
    for n in sorted({r["n"] for r in runs}):
        row = {"n": n}
        for enc in ENCODERS:
            seeds = by_key.get((n, enc), {})
            if seeds:
                row[f"{enc}_dice"] = mean_std([r["dice"] for r in seeds.values()])
                row[f"{enc}_hd95"] = mean_std([r["hd95"] for r in seeds.values()])
            row[f"{enc}_seeds"] = sorted(seeds)
        shared = sorted(set(row["pretrained_seeds"]) & set(row["random_seeds"]))
        gaps = [
            by_key[(n, "pretrained")][s]["dice"] - by_key[(n, "random")][s]["dice"]
            for s in shared
        ]
        row["gaps"] = gaps
        rows.append(row)
    return rows


def print_table(rows: list[dict], split: str) -> None:
    """Print one line per n: mean Dice +- std over seeds of each encoder, and the per-seed gap."""
    print(
        f"Mean Dice (foreground classes) on the {split} split, mean +- std over seeds"
    )
    print(
        f"{'n':>4} | {'pretrained':^17} | {'random':^17} | gap per seed (pretrained - random)"
    )
    for row in rows:
        cells = []
        for enc in ENCODERS:
            if f"{enc}_dice" in row:
                m, s = row[f"{enc}_dice"]
                cells.append(f"{m:.3f} +- {s:.3f} ({len(row[f'{enc}_seeds'])})")
            else:
                cells.append("-")
        gaps = " ".join(f"{g:+.3f}" for g in row["gaps"]) or "-"
        print(f"{row['n']:>4} | {cells[0]:^17} | {cells[1]:^17} | {gaps}")
    print("(number of seeds in brackets)")


def write_csv(rows: list[dict], path: Path) -> None:
    """Write one CSV row per (n, encoder): Dice and HD95 mean and std, and the number of seeds."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "n",
                "encoder",
                "dice_mean",
                "dice_std",
                "hd95_mean",
                "hd95_std",
                "num_seeds",
            ]
        )
        for row in rows:
            for enc in ENCODERS:
                if f"{enc}_dice" in row:
                    writer.writerow(
                        [
                            row["n"],
                            enc,
                            *row[f"{enc}_dice"],
                            *row[f"{enc}_hd95"],
                            len(row[f"{enc}_seeds"]),
                        ]
                    )


def plot(rows: list[dict], path: Path) -> None:
    """Plot mean Dice against the number of labelled subjects (log axis), one curve per encoder.

    The error bars are the standard deviation over seeds. matplotlib is imported
    here so that the table and the CSV work without it.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for enc in ENCODERS:
        ns = [r["n"] for r in rows if f"{enc}_dice" in r]
        means = [r[f"{enc}_dice"][0] for r in rows if f"{enc}_dice" in r]
        stds = [r[f"{enc}_dice"][1] for r in rows if f"{enc}_dice" in r]
        ax.errorbar(
            ns, means, yerr=stds, marker="o", capsize=3, label=f"frozen {enc} encoder"
        )
    ax.set_xscale("log")
    ax.set_xticks([r["n"] for r in rows], [str(r["n"]) for r in rows])
    ax.set_xlabel("labelled training subjects")
    ax.set_ylabel("mean Dice (classes 1-7)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main() -> None:
    """Summarise the runs of one split and write the table, the CSV and the figure."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--runs-dir", type=Path, default=ROOT / "outputs/frozen_decoder")
    p.add_argument(
        "--out-prefix",
        type=Path,
        default=None,
        help="Prefix of the CSV/PNG files (default: <runs-dir>/label_efficiency).",
    )
    args = p.parse_args()

    runs = load_runs(args.runs_dir)
    if not runs:
        raise SystemExit(f"No results.json found in {args.runs_dir}")
    splits = {r["split"] for r in runs}
    if len(splits) > 1:
        raise SystemExit(f"Runs were scored on different splits: {sorted(splits)}")

    rows = summarise(runs)
    print_table(rows, splits.pop())

    prefix = args.out_prefix or args.runs_dir / "label_efficiency"
    write_csv(rows, prefix.with_suffix(".csv"))
    print(f"CSV: {prefix.with_suffix('.csv')}")
    try:
        plot(rows, prefix.with_suffix(".png"))
        print(f"Figure: {prefix.with_suffix('.png')}")
    except ImportError:
        print("matplotlib not available: figure skipped")


if __name__ == "__main__":
    main()
