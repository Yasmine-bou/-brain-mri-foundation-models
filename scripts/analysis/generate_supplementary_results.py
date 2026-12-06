"""Generate supplementary tables and figures for the shared-decoder study."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import analyze_anatomical_classes
import analyze_paired_differences
import matplotlib.pyplot as plt
from generate_final_results import (
    COLORS,
    FULL_SIZES,
    MODELS,
    SIZES,
    inspect_runs,
    load_csv,
    number,
    save_csv,
    save_plot,
    shared_test_checks,
)
from matplotlib.patches import FancyBboxPatch


def save(fig, figures, name):
    save_plot(fig, figures / name)
    plt.close(fig)


def architecture(figures):
    fig, ax = plt.subplots(figsize=(7.1, 2.4), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, width, label, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 0.065),
                width,
                0.13,
                boxstyle="round,pad=0.007",
                fc=color,
                ec="#4c5964",
            )
        )
        ax.text(x + width / 2, y, label, va="center", ha="center", fontsize=9)

    for model, y, encoder, frozen in zip(
        MODELS,
        (0.82, 0.62, 0.42, 0.22),
        (
            "Plain encoder · random",
            "ResEncL · random",
            "ResEncL · SSL3D",
            "ResEncL · SSL3D",
        ),
        (False, True, True, False),
    ):
        ax.text(0.015, y, model, fontsize=11, weight="bold", va="center")
        box(0.08, y, 0.13, "T2w MRI", "white")
        box(0.27, y, 0.28, encoder, "#e8e8e8" if frozen else "#d9eaf7")
        box(0.62, y, 0.23, "ResEncL decoder", "#d9eaf7")
        for start, end in ((0.22, 0.26), (0.56, 0.61), (0.86, 0.91)):
            ax.annotate("", (end, y), (start, y), arrowprops={"arrowstyle": "->"})
        ax.text(0.925, y, "Mask", va="center", fontsize=9)
    ax.text(
        0.27,
        0.035,
        "Grey encoder: frozen    Blue encoder/decoder: trainable",
        fontsize=8,
        color="#394653",
    )
    save(fig, figures, "pipeline_models_ABCD")


def label_efficiency(runs, figures):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), layout="constrained")
    for (dataset, full_size), axis in zip(FULL_SIZES.items(), axes):
        for model in ("A", "D"):
            entries = [runs[dataset, "low", model, n] for n in SIZES]
            entries.append(runs[dataset, "full", model, full_size])
            axis.plot(
                [entry["actual_n"] for entry in entries],
                [entry["summary"]["mean_dice"]["mean"] for entry in entries],
                "o-",
                color=COLORS[model],
                label=model,
                markersize=4,
            )
        axis.set(
            title="FeTA" if dataset == "feta" else "BOBs",
            ylabel="Mean test Dice",
            xlabel="Labeled volumes" if dataset == "feta" else "Labeled sessions",
            xticks=[*SIZES, full_size],
        )
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    save(fig, figures, "label_efficiency_combined")


def convergence(runs, figures):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.1), layout="constrained")
    for (dataset, size), axis in zip(FULL_SIZES.items(), axes):
        for model in MODELS:
            run = runs[dataset, "full", model, size]
            rows = load_csv(run["folder"] / "metrics.csv")
            scores = [
                (int(row["epoch"]) + 1, score)
                for row in rows
                if (score := number(row["val_mean_dice"])) is not None
            ]
            if scores:
                epoch, dice = zip(*scores)
                axis.plot(
                    epoch, dice, "o-", color=COLORS[model], markersize=3, label=model
                )
        axis.set(
            title="FeTA" if dataset == "feta" else "BOBs",
            xlabel="Completed epochs",
            ylabel="Validation mean Dice",
        )
        axis.legend(ncol=2)
    save(fig, figures, "training_convergence")


def case_selection(runs, tables):
    """Select typical and difficult cases using the mean score across all models."""
    records, selection, rankings = [], [], []
    for dataset, size in FULL_SIZES.items():
        cases = {
            model: {
                row["case_id"]: row
                for row in runs[dataset, "full", model, size]["cases"]
            }
            for model in MODELS
        }
        scores = {
            case: mean(float(cases[model][case]["mean_dice"]) for model in MODELS)
            for case in cases["A"]
        }
        ranked = sorted(scores, key=lambda case: (scores[case], case))
        participants = defaultdict(list)
        for case in scores:
            participants[analyze_paired_differences.participant(case)].append(case)
        participant_scores = []
        for participant, sessions in participants.items():
            delta = mean(
                float(cases["D"][case]["mean_dice"])
                - float(cases["A"][case]["mean_dice"])
                for case in sessions
            )
            participant_scores.append(
                (participant, sessions, mean(scores[c] for c in sessions), delta)
            )
        for group, key, keep in (
            ("worst_pooled", lambda row: row[2], lambda row: True),
            ("largest_gain", lambda row: -row[3], lambda row: row[3] > 0),
            ("largest_loss", lambda row: row[3], lambda row: row[3] < 0),
        ):
            candidates = sorted(
                filter(keep, participant_scores), key=lambda row: (key(row), row[0])
            )
            for rank, (person, sessions, pooled, delta) in enumerate(candidates[:3], 1):
                rankings.append(
                    dict(
                        dataset=dataset,
                        group=group,
                        rank=rank,
                        participant=person,
                        cases="|".join(sorted(sessions)),
                        pooled_dice=pooled,
                        dice_D_minus_A=delta,
                    )
                )
        center = median(scores.values())
        typical = min(scores, key=lambda case: (abs(scores[case] - center), case))
        selection.extend(
            dict(dataset=dataset, role=role, case_id=case, pooled_dice=scores[case])
            for role, case in (("median", typical), ("difficult", ranked[0]))
        )
        for rank, case in enumerate(ranked[:3], start=1):
            for model in MODELS:
                row = cases[model][case]
                available = [
                    (label, value)
                    for label in range(1, 8)
                    if (value := number(row[f"dice_{label}"])) is not None
                ]
                worst_label, worst_dice = min(available, key=lambda option: option[1])
                records.append(
                    dict(
                        dataset=dataset,
                        rank=rank,
                        case_id=case,
                        mean_across_models=scores[case],
                        model=model,
                        mean_dice=row["mean_dice"],
                        worst_class=worst_label,
                        worst_class_dice=worst_dice,
                    )
                )
    save_csv(tables / "difficult_cases.csv", records, list(records[0]))
    save_csv(tables / "qualitative_selection.csv", selection, list(selection[0]))
    save_csv(tables / "participant_rankings.csv", rankings, list(rankings[0]))


def patch_geometry(data, tables, runs):
    """Measure how the actual FeTA training volumes fit two candidate patch sizes."""
    import blosc2

    directory = (
        data / "nnUNet_preprocessed/Dataset101_FeTA/Spacing__1.00_1.00_1.00___Norm__Z"
    )
    records = []
    cases = runs["feta", "full", "A", FULL_SIZES["feta"]]["config"]["train_case_ids"]
    for case in sorted(cases):
        volume = blosc2.open(str(directory / f"{case}.b2nd"), mode="r")
        channels, *shape = volume.shape
        if channels != 1 or len(shape) != 3:
            raise ValueError(f"Unexpected FeTA volume shape for {case}: {volume.shape}")
        for edge in (128, 160):
            overlap = math.prod(min(edge, n) for n in shape)
            records.append(
                dict(
                    case_id=case,
                    patch_edge=edge,
                    shape_z=shape[0],
                    shape_y=shape[1],
                    shape_x=shape[2],
                    box_fraction_in_one_patch=overlap / math.prod(shape),
                    patch_fraction_outside_box=1 - overlap / edge**3,
                    box_fits=all(n <= edge for n in shape),
                )
            )
    save_csv(tables / "feta_patch_geometry.csv", records, list(records[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("results/raw"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-root", type=Path, default=Path("results/shared_decoder"))
    parser.add_argument("--quality-csv", type=Path)
    parser.add_argument(
        "--with-local-data",
        action="store_true",
        help="Recompute geometry and subgroup analyses using the local datasets.",
    )
    args = parser.parse_args()
    runs, warnings = inspect_runs(args.raw_root, new_model_a=True)
    warnings.extend(shared_test_checks(runs))
    if warnings:
        raise ValueError("\n".join(warnings))
    for dataset, size in FULL_SIZES.items():
        for field in ("train_case_ids", "patch_size", "val_overlap"):
            reference = runs[dataset, "full", "A", size]["config"][field]
            for model in MODELS[1:]:
                value = runs[dataset, "full", model, size]["config"][field]
                if (
                    set(value) != set(reference)
                    if field == "train_case_ids"
                    else value != reference
                ):
                    raise ValueError(
                        f"Full-data {dataset} {model} differs from A on {field}"
                    )
    tables, figures = args.out_root / "tables", args.out_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    architecture(figures)
    label_efficiency(runs, figures)
    convergence(runs, figures)
    case_selection(runs, tables)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.7), layout="constrained")
    analyze_paired_differences.analyze(runs, tables, axes)
    save(fig, figures, "paired_differences")
    dice, dice_axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    hd, hd_axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    analyze_anatomical_classes.analyze(runs, tables, dice_axes, hd_axes)
    save(dice, figures, "per_class_dice_gains")
    save(hd, figures, "hd95_per_class")
    if args.with_local_data:
        import analyze_subgroups

        quality = {}
        for row in load_csv(args.quality_csv) if args.quality_csv else []:
            key = (row["dataset"], row["case_id"])
            if (
                key in quality
                or row["quality"] not in ("good", "limited", "poor")
                or key[0] not in FULL_SIZES
                or key[1] not in runs[key[0], "full", "A", FULL_SIZES[key[0]]]["ids"]
            ):
                raise ValueError(f"Invalid or duplicate quality rating: {key}")
            quality[key] = row["quality"]
        patch_geometry(args.data_root, tables, runs)
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), layout="constrained")
        analyze_subgroups.analyze(runs, args.data_root, tables, axes, quality)
        save(fig, figures, "subgroup_performance")


if __name__ == "__main__":
    main()
