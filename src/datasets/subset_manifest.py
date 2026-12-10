"""Build and validate nested subsets of the official training inventory."""

import json
import random
import re
from collections import defaultdict

TARGETS = (5, 10, 15, 20, 30)


def participant_id(case_id):
    """Read a BOBs participant ID from a session-level case name."""
    match = re.match(r"^(sub-[A-Za-z0-9]+)(?:_|$)", case_id)
    if match is None:
        raise ValueError(
            f"Cannot extract BOBs participant ID from case name: {case_id}"
        )
    return match.group(1)


def group_cases(dataset, case_ids):
    """Group BOBs sessions by participant and keep each FeTA case separate."""
    groups = defaultdict(list)
    for case_id in sorted(case_ids):
        subject = participant_id(case_id) if dataset == "bobs" else case_id
        groups[subject].append(case_id)
    return groups


def manifest_for(dataset, seed, target, subjects, groups):
    """Record the selected participants, case IDs and realized budget."""
    cases = sorted(case for subject in subjects for case in groups[subject])
    return {
        "dataset": dataset,
        "split": "train",
        "subset_seed": seed,
        "target_cases": target,
        "num_cases": len(cases),
        "num_participants": len(subjects),
        "participant_ids": sorted(subjects),
        "case_ids": cases,
    }


def nested_manifests(dataset, case_ids, seed, targets=TARGETS):
    """Yield seeded subsets in increasing budget order without dropping earlier cases."""
    groups = group_cases(dataset, case_ids)
    subjects = sorted(groups)
    random.Random(f"{dataset}:{seed}").shuffle(subjects)
    count = len(case_ids)
    selected = set()
    selected_count = 0
    for target in sorted(targets):
        if not 1 <= target < count:
            raise ValueError(
                f"Target {target} must be smaller than the full set ({count})"
            )
        # Find attainable counts while retaining the previous subset.
        attainable = {selected_count: ()}
        for subject in subjects:
            if subject not in selected:
                for size, added in list(attainable.items()):
                    attainable.setdefault(
                        size + len(groups[subject]), (*added, subject)
                    )
        actual = min(
            (size for size in attainable if 0 < size < count),
            key=lambda size: (abs(size - target), size),
        )
        selected.update(attainable[actual])
        selected_count = actual
        yield manifest_for(dataset, seed, target, selected, groups)


def load_manifest(path, dataset, train_case_ids):
    """Validate a saved manifest and return it with indices into the training inventory."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    seed = manifest.get("subset_seed")
    target = manifest.get("target_cases")
    if type(seed) is not int or type(target) is not int or target not in TARGETS:
        raise ValueError(f"{path}: invalid subset seed or target")
    expected = next(
        item
        for item in nested_manifests(dataset, train_case_ids, seed)
        if item["target_cases"] == target
    )
    if manifest != expected:
        raise ValueError(
            f"{path}: manifest differs from the expected {dataset} training subset "
            "(check dataset, official case IDs, complete participant groups and counts)"
        )
    selected = set(expected["case_ids"])
    return manifest, [i for i, case in enumerate(train_case_ids) if case in selected]
