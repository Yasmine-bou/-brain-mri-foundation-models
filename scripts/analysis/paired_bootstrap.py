"""Paired bootstrap confidence intervals and sign-flip test for two evaluated runs.

Takes the per-volume results (``eval_<split>_cases.csv``) of two runs scored on
the same split and compares them case by case: for each metric column it reports
the mean of both runs, the mean paired difference (B - A), a percentile bootstrap
confidence interval of that difference, an exact (or Monte Carlo) sign-flip
permutation p-value and a Holm-adjusted p-value across the tested columns.

The resampling unit is the test volume. With --cluster-by-subject the unit is the
participant (case ids are assumed to look like ``<subject>_<session>``), which is
needed for BOBs where one infant has several sessions.

This captures the variability due to which volumes are in the test set. It does
not capture training variability (seed, choice of labelled subset): for that,
run several seeds and compare per-seed results.

Example:
    python -m scripts.analysis.paired_bootstrap \\
        runs/A_feta_n10/eval_test_cases.csv runs/D_feta_n10/eval_test_cases.csv \\
        --label-a A --label-b D
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

EXACT_LIMIT = 20  # up to 2**20 sign patterns are enumerated exactly


def read_cases(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def paired_arrays(
    a: dict[str, dict[str, str]], b: dict[str, dict[str, str]], column: str
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Case ids and values of both runs for the cases finite in both."""
    ids = sorted(set(a) & set(b))
    xa = np.array([float(a[i][column]) for i in ids])
    xb = np.array([float(b[i][column]) for i in ids])
    keep = np.isfinite(xa) & np.isfinite(xb)
    return [i for i, k in zip(ids, keep) if k], xa[keep], xb[keep]


def group_sums(
    ids: list[str], diff: np.ndarray, by_subject: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Sum and count of the differences per resampling unit."""
    keys = [i.split("_")[0] if by_subject else i for i in ids]
    unique = sorted(set(keys))
    sums = np.array([diff[[k == u for k in keys]].sum() for u in unique])
    counts = np.array([sum(k == u for k in keys) for u in unique], dtype=float)
    return sums, counts


def bootstrap_ci(
    sums: np.ndarray, counts: np.ndarray, n_boot: int, rng: np.random.Generator
) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean difference."""
    picks = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def sign_flip_p(
    sums: np.ndarray, counts: np.ndarray, n_mc: int, rng: np.random.Generator
) -> float:
    """Two-sided p-value of H0: the paired differences are symmetric around 0."""
    observed = abs(sums.sum() / counts.sum())
    n = len(sums)
    if n <= EXACT_LIMIT:
        bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
        signs = 2.0 * bits - 1.0
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    stat = np.abs(signs @ sums / counts.sum())
    return float(np.mean(stat >= observed - 1e-12))


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases_a", type=Path, help="eval_*_cases.csv of run A")
    parser.add_argument("cases_b", type=Path, help="eval_*_cases.csv of run B")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--columns", nargs="*", help="default: all metric columns")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--cluster-by-subject", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="optional CSV with the table")
    args = parser.parse_args()

    a, b = read_cases(args.cases_a), read_cases(args.cases_b)
    if set(a) != set(b):
        print(
            f"Warning: only {len(set(a) & set(b))} common cases are compared "
            f"({len(a)} in A, {len(b)} in B)."
        )
    if not set(a) & set(b):
        raise SystemExit("The two files share no case_id.")
    columns = args.columns or [c for c in next(iter(a.values())) if c != "case_id"]
    rng = np.random.default_rng(args.seed)

    rows = []
    for column in columns:
        ids, xa, xb = paired_arrays(a, b, column)
        if len(ids) < 2:
            continue
        diff = xb - xa
        sums, counts = group_sums(ids, diff, args.cluster_by_subject)
        low, high = bootstrap_ci(sums, counts, args.n_boot, rng)
        rows.append(
            {
                "metric": column,
                "n_cases": len(ids),
                "n_units": len(sums),
                f"mean_{args.label_a}": xa.mean(),
                f"mean_{args.label_b}": xb.mean(),
                "mean_diff": diff.mean(),
                "ci95_low": low,
                "ci95_high": high,
                f"cases_{args.label_b}_better": int((diff > 0).sum()),
                "p_signflip": sign_flip_p(sums, counts, 100_000, rng),
            }
        )
    adjusted = holm([r["p_signflip"] for r in rows])
    for row, p in zip(rows, adjusted):
        row["p_holm"] = p

    print(
        f"Difference = {args.label_b} - {args.label_a} (positive favours "
        f"{args.label_b}; for hd95 negative is better)"
    )
    for row in rows:
        print(
            f"{row['metric']:>12}  n={row['n_cases']:<3} "
            f"{row['mean_diff']:+.4f}  95% CI [{row['ci95_low']:+.4f}, "
            f"{row['ci95_high']:+.4f}]  p={row['p_signflip']:.4f}  "
            f"Holm p={row['p_holm']:.4f}"
        )
    if args.out:
        with args.out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
