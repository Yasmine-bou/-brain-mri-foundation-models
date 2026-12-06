"""Paired full-data Dice contrasts, conditional on the saved runs."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from generate_final_results import FULL_SIZES, MODELS, load_json, save_csv

from src.analysis.statistical_tests import (
    cluster_bootstrap as bootstrap,
)
from src.analysis.statistical_tests import holm_adjust, paired_permutation
from src.datasets.subset_manifest import participant_id

CONTRASTS = (("C", "B"), ("D", "C"), ("D", "A"))


def participant(case_id):
    return participant_id(case_id)


def analyze(runs, tables, axes):
    """Match test cases and estimate full-data contrasts by participant bootstrap."""
    rng = np.random.default_rng(2026)
    statistics, observations = [], []
    for axis, (dataset, size) in zip(axes, FULL_SIZES.items()):
        split = (
            Path(__file__).resolve().parents[2]
            / "data/splits"
            / f"{dataset}_splits.json"
        )
        expected = set(load_json(split)["test"])
        for model in MODELS:
            ids = runs[dataset, "full", model, size]["ids"]
            if {participant(case) for case in ids} != expected:
                raise ValueError(
                    f"{dataset}/{model} differs from the official test split"
                )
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
                    permutation_p=paired_permutation(groups.values()),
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
        axis.locator_params(axis="x", nbins=5)
        axis.set_ylim(len(CONTRASTS) - 0.55, -0.45)
    adjusted = holm_adjust([row["permutation_p"] for row in statistics])
    for index, (row, p_value) in enumerate(zip(statistics, adjusted)):
        row["holm_p"] = p_value
        axis = axes[index // len(CONTRASTS)]
        axis.annotate(
            f"Holm p={p_value:.3g}",
            (1, index % len(CONTRASTS)),
            xycoords=("axes fraction", "data"),
            xytext=(-2, 7),
            textcoords="offset points",
            ha="right",
            fontsize=7,
        )
    save_csv(tables / "paired_statistics.csv", statistics, list(statistics[0]))
    save_csv(
        tables / "paired_case_differences.csv", observations, list(observations[0])
    )
    save_csv(
        tables / "model_comparisons.csv",
        statistics,
        ["dataset", "contrast", "cases", "participants", "mean_difference"],
    )
