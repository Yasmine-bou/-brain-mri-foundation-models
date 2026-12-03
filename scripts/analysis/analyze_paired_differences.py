"""Paired full-data Dice contrasts, conditional on the saved runs."""

from collections import defaultdict

import numpy as np

from generate_final_results import FULL_SIZES, save_csv

CONTRASTS = (("C", "B"), ("D", "C"), ("D", "A"))
RESAMPLES = 20000


def participant(case_id):
    return case_id.split("_", 1)[0]


def bootstrap(groups, rng):
    """Resample participants and retain every observation in each draw."""
    sums = np.array([sum(group) for group in groups])
    sizes = np.array([len(group) for group in groups])
    if len(sizes) < 2:
        return "", ""
    draws = rng.integers(len(sizes), size=(RESAMPLES, len(sizes)))
    estimates = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def analyze(runs, tables, axes):
    """Match test cases and estimate full-data contrasts by participant bootstrap."""
    rng = np.random.default_rng(2026)
    statistics, observations = [], []
    for axis, (dataset, size) in zip(axes, FULL_SIZES.items()):
        for index, (upper, lower) in enumerate(CONTRASTS):
            left, right = (
                {
                    row["case_id"]: float(row["mean_dice"])
                    for row in runs[dataset, "full", model, size]["cases"]
                }
                for model in (upper, lower)
            )
            if left.keys() != right.keys():
                raise ValueError(f"Unmatched test cases for {dataset} {upper}-{lower}")
            contrast = f"{upper}-{lower}"
            groups = defaultdict(list)
            values = []
            for case in sorted(left):
                delta = left[case] - right[case]
                if not np.isfinite(delta):
                    raise ValueError(f"Nonfinite paired Dice for {dataset} {case}")
                groups[participant(case)].append(delta)
                values.append(delta)
                observations.append(
                    dict(
                        dataset=dataset,
                        contrast=contrast,
                        case_id=case,
                        participant=participant(case),
                        dice_difference=delta,
                    )
                )
            low, high = bootstrap(list(groups.values()), rng)
            center = float(np.mean(values))
            statistics.append(
                dict(
                    dataset=dataset,
                    contrast=contrast,
                    cases=len(values),
                    participants=len(groups),
                    mean_difference=center,
                    ci95_low=low,
                    ci95_high=high,
                )
            )
            axis.scatter(values, np.full(len(values), index), alpha=0.4, s=15)
            axis.hlines(index, low, high, color="black", linewidth=2)
            axis.plot(center, index, "D", color="black", markersize=4)
        axis.set(
            yticks=range(len(CONTRASTS)),
            yticklabels=["C − B", "D − C", "D − A"],
            title="FeTA" if dataset == "feta" else "BOBs",
            xlabel="Paired Dice difference",
        )
        axis.axvline(0, color="0.5", linestyle="--", linewidth=1)
        axis.invert_yaxis()
    save_csv(tables / "paired_statistics.csv", statistics, list(statistics[0]))
    save_csv(
        tables / "paired_case_differences.csv", observations, list(observations[0])
    )
    save_csv(
        tables / "model_comparisons.csv",
        statistics,
        ["dataset", "contrast", "cases", "participants", "mean_difference"],
    )
