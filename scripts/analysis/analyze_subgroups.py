"""Join test scores to local dataset metadata for descriptive subgroup analysis."""

import csv
from collections import defaultdict
from statistics import mean

import numpy as np

from analyze_paired_differences import bootstrap, participant
from generate_final_results import FULL_SIZES, save_csv


def tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def fields(dataset, data, cases):
    if dataset == "feta":
        root = data / "FeTA/feta_2.4"
        metadata = {r["participant_id"]: r for r in tsv(root / "participants.tsv")}
        for case in cases:
            row = metadata[case]
            age = float(row["gestational_age"])
            reconstructions = {
                p.name.split("_rec-")[1].split("_")[0]
                for p in (root / case / "anat").glob("*_rec-*_T2w.json")
            }
            if len(reconstructions) != 1:
                raise ValueError(
                    f"Ambiguous FeTA reconstruction for {case}: {reconstructions}"
                )
            yield (
                case,
                {
                    "Age (weeks)": "<28" if age < 28 else "≥28",
                    "Reconstruction": reconstructions.pop().upper(),
                    "Pathology": row["pathology"],
                },
            )
    else:
        metadata = {
            (r["participant_id"], r["session_id"]): r
            for r in tsv(data / "bobs/neonatal_bobsV1.0/phenotype/sessions.tsv")
        }
        for case in cases:
            subject, session, *_ = case.split("_")
            row = metadata[subject, session]
            age = float(row["age"])
            yield case, {"Age (months)": "<5" if age < 5 else "≥5", "Sex": row["sex"]}


def analyze(runs, data, tables, axes):
    """Report exploratory subgroup scores and uncertainty with participant counts."""
    rng = np.random.default_rng(2027)
    records = []
    for (dataset, size), axis in zip(FULL_SIZES.items(), axes):
        scores = {
            model: {
                r["case_id"]: float(r["mean_dice"])
                for r in runs[dataset, "full", model, size]["cases"]
            }
            for model in ("A", "D")
        }
        groups = defaultdict(list)
        for case, attributes in fields(dataset, data, sorted(scores["A"])):
            for field, value in attributes.items():
                groups[field, value].append(case)
        labels = []
        for index, ((field, value), cases) in enumerate(sorted(groups.items())):
            count = len({participant(case) for case in cases})
            labels.append(f"{field} · {value} ({count} p.)")
            for offset, model in zip((-0.15, 0.15, 0), ("A", "D", "D-A")):
                by_participant = defaultdict(list)
                for case in cases:
                    score = (
                        scores["D"][case] - scores["A"][case]
                        if model == "D-A"
                        else scores[model][case]
                    )
                    by_participant[participant(case)].append(score)
                values = list(by_participant.values())
                low, high = bootstrap(values, rng) if count >= 3 else ("", "")
                center = mean(score for group in values for score in group)
                records.append(
                    dict(
                        dataset=dataset,
                        subgroup=field,
                        value=value,
                        model=model,
                        sessions=len(cases),
                        participants=count,
                        mean=center,
                        ci95_low=low,
                        ci95_high=high,
                    )
                )
                if model == "D-A":
                    continue
                color = "tab:blue" if model == "A" else "tab:red"
                if low != "":
                    axis.hlines(index + offset, low, high, color=color, linewidth=1)
                axis.scatter(
                    center,
                    index + offset,
                    color=color,
                    label=model if index == 0 else None,
                )
        axis.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="Mean test Dice",
            title="FeTA" if dataset == "feta" else "BOBs",
        )
        axis.invert_yaxis()
        axis.legend()
    save_csv(tables / "subgroup_metrics.csv", records, list(records[0]))
