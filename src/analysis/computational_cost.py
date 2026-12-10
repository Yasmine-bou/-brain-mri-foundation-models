"""Training time of a run, from the epoch durations logged in its metrics.csv."""

import csv
import math
from statistics import median


def epoch_cost(path, expected_epochs):
    """Total and median epoch duration in seconds (validation epochs included).

    ``math.fsum`` makes the total independent of the Python version.
    """
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in rows]
    seconds = [float(row["epoch_seconds"]) for row in rows]
    if epochs != list(range(len(rows))) or any(
        not math.isfinite(value) or value <= 0 for value in seconds
    ):
        raise ValueError(f"Invalid epochs or durations in {path}")
    if len(rows) != expected_epochs:
        raise ValueError(
            f"{path}: expected {expected_epochs} epochs, found {len(rows)}"
        )
    return math.fsum(seconds), median(seconds)
