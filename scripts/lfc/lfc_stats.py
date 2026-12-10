"""Statistics of the LFC test: cerebellum width against the reference, and agreement.

Input (made by ``lfc_prepare.py`` and ``infer_lfc.py``):
  <lfc_dir>/landmarks.csv                 reference lengths (``TCD_mm`` = ``L_3``)
  <lfc_dir>/<out>/lfc_cerebellum.csv      predicted cerebellum width per case and model
  <lfc_dir>/<out>/lfc_agreement.csv       Dice between every pair of models (optional)

For each model, the width error is ``predicted width - L_3`` for each subject.

Outputs, written to ``--out-dir`` (file names start with ``--prefix``):
  <prefix>_summary.csv     n, bias, mean absolute error, Pearson r, worst absolute error
  <prefix>_per_subject.csv predicted width of every model for every subject
  <prefix>_pairwise.csv    paired comparison of the absolute errors of every pair of
                           models (at least two models; skipped with --no-pairwise)
  <prefix>_agreement.csv   mean Dice between models, with its range over subjects
                           (written when ``lfc_agreement.csv`` exists)

Paired comparison of |error|: for each pair, the mean difference over subjects, a
95% percentile bootstrap interval (10,000 resamples of the subjects), an exact
two-sided sign-flip test (all 2**n sign patterns), and the Holm adjustment over all the
pairs. With few subjects and widths measured on 1 mm voxels (integer mm), many subjects
have identical errors in the two models; the table counts them. The tests only reflect
which subjects were drawn: they say nothing about the variability due to training.

Usage:
    python scripts/lfc/lfc_stats.py ~/lfc_prepared_local --out out_main \\
        --labels final_A_full=A final_B_random_full=B \\
                 final_C_pretrained_full=C final_D_full=D \\
        --out-dir results/lfc --prefix lfc_main
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 10_000


def bootstrap_ci(diff: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean of ``diff``."""
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(diff), (n_boot, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def sign_flip_p(diff: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value of the mean of ``diff``."""
    signs = np.array(list(itertools.product([-1, 1], repeat=len(diff))))
    return float(
        (np.abs((signs * diff).mean(axis=1)) >= abs(diff.mean()) - 1e-12).mean()
    )


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjustment."""
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def parse_labels(items: list[str] | None, models: list[str]) -> dict[str, str]:
    """Map run names to display labels (``run=label``); default: the run name."""
    if not items:
        return {m: m for m in models}
    labels = dict(item.split("=", 1) for item in items)
    missing = set(models) - set(labels)
    if missing:
        raise SystemExit(f"--labels does not cover: {sorted(missing)}")
    return {m: labels[m] for m in models}


def width_tables(
    widths: dict[str, np.ndarray], reference: np.ndarray, cases: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = []
    for label, w in widths.items():
        error = w - reference
        summary.append(
            {
                "model": label,
                "n": len(w),
                "bias_mm": round(float(error.mean()), 2),
                "mae_mm": round(float(np.abs(error).mean()), 2),
                "pearson_r": round(float(np.corrcoef(w, reference)[0, 1]), 3),
                "worst_abs_error_mm": round(float(np.abs(error).max()), 1),
            }
        )
    per_subject = pd.DataFrame({"case": cases, "L3_TCD_mm": reference, **widths})
    return pd.DataFrame(summary), per_subject


def pairwise_table(
    widths: dict[str, np.ndarray], reference: np.ndarray
) -> pd.DataFrame:
    rows = []
    for x, y in itertools.combinations(widths, 2):
        diff = np.abs(widths[x] - reference) - np.abs(widths[y] - reference)
        low, high = bootstrap_ci(diff)
        rows.append(
            {
                "comparison": f"|err {x}| - |err {y}|",
                "mean_diff_mm": round(float(diff.mean()), 2),
                "ci_lo": round(low, 2),
                "ci_hi": round(high, 2),
                "p_signflip": round(sign_flip_p(diff), 3),
                "n_subjects_x_larger_error": int((diff > 0).sum()),
                "n_subjects_tied": int((diff == 0).sum()),
            }
        )
    table = pd.DataFrame(rows)
    table[f"p_holm_{len(table)}"] = np.round(holm(table["p_signflip"].values), 3)
    return table


def agreement_table(agreement: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    grouped = agreement.groupby(["model_a", "model_b"])
    table = grouped.agg(
        dice_1to7=("mean_dice_1to7", "mean"),
        d17_min=("mean_dice_1to7", "min"),
        d17_max=("mean_dice_1to7", "max"),
        dice_cerebellum=("dice_cerebellum", "mean"),
        cb_min=("dice_cerebellum", "min"),
        cb_max=("dice_cerebellum", "max"),
        n=("case", "count"),
    ).reset_index()
    table["pair"] = [
        f"{labels.get(a, a)} vs {labels.get(b, b)}"
        for a, b in zip(table.model_a, table.model_b)
    ]
    columns = [
        "pair",
        "dice_1to7",
        "d17_min",
        "d17_max",
        "dice_cerebellum",
        "cb_min",
        "cb_max",
        "n",
    ]
    return table[columns].round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "lfc_dir", type=Path, help="folder with landmarks.csv and the output folder"
    )
    parser.add_argument(
        "--out", default="out", help="output folder of infer_lfc.py inside lfc_dir"
    )
    parser.add_argument(
        "--labels", nargs="*", help="run=label pairs, in the order of the tables"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--prefix", default="lfc")
    parser.add_argument(
        "--no-pairwise",
        action="store_true",
        help="skip the paired comparisons (many models: n*(n-1)/2 pairs)",
    )
    args = parser.parse_args()

    lfc = args.lfc_dir.expanduser()
    landmarks = pd.read_csv(lfc / "landmarks.csv").set_index("case")["TCD_mm"]
    rows = pd.read_csv(lfc / args.out / "lfc_cerebellum.csv")
    if args.labels:
        models = [item.split("=", 1)[0] for item in args.labels]
    else:
        models = sorted(rows.model.unique())
    labels = parse_labels(args.labels, models)
    cases = sorted(rows.case.unique(), key=lambda c: float(landmarks[c]))
    reference = np.array([landmarks[c] for c in cases], dtype=float)
    widths = {}
    for model in models:
        sub = rows[rows.model == model].set_index("case")["cerebellum_LR_mm"]
        if set(sub.index) != set(cases) or sub.isna().any():
            raise SystemExit(f"{model}: missing or empty width for some cases")
        widths[labels[model]] = np.array([sub[c] for c in cases], dtype=float)

    summary, per_subject = width_tables(widths, reference, cases)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / args.prefix
    summary.to_csv(f"{stem}_summary.csv", index=False)
    per_subject.to_csv(f"{stem}_per_subject.csv", index=False)
    print(summary.to_string(index=False))
    if len(widths) > 1 and not args.no_pairwise:
        pairwise = pairwise_table(widths, reference)
        pairwise.to_csv(f"{stem}_pairwise.csv", index=False)
        print(
            "\nPaired differences of |error| (negative: the first model is more accurate)"
        )
        print(pairwise.to_string(index=False))
    agreement_file = lfc / args.out / "lfc_agreement.csv"
    if agreement_file.exists():
        table = agreement_table(pd.read_csv(agreement_file), labels)
        table.to_csv(f"{stem}_agreement.csv", index=False)
        print("\nAgreement between models (mean Dice over subjects)")
        print(table.to_string(index=False))
    print("\nwrote", f"{stem}_*.csv")


if __name__ == "__main__":
    main()
