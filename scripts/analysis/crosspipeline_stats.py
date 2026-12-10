"""Statistics of the FeTA cross-pipeline test (Models A, B, C and D).

FeTA volumes come from two reconstruction pipelines, MIAL and IRTK. Each model is
trained on ONE pipeline (``trained_on``) and scored once on the 8 test volumes of each
pipeline (``tested_on``): "in-domain" when both are the same, "out-of-domain" otherwise.
The scores are the mean Dice over labels 1-7 of each test volume.

Two steps:

1. ``collect``: read the per-volume scores written by the ``eval`` commands of
   ``train_unet_crosspipeline.py`` (A), ``train_frozen_decoder_crosspipeline.py``
   (B and C) and ``train_finetune_crosspipeline.py`` (D), that is
   ``<runs-dir>/xp_<pipeline>_<unet|random|pretrained|finetune>_seed0/eval_test_<pipeline>_cases.csv``,
   into one table ``per_volume_dice.csv`` (model, trained_on, tested_on, case_id, mean_dice).

2. ``stats``: from that table, the paired statistics. All tests are paired by test volume
   (the same 8 volumes for every model of a target); with 8 volumes the percentile
   bootstrap interval (10,000 resamples) is slightly too optimistic, so the exact
   two-sided sign-flip test (all 2**8 sign patterns) is the more reliable of the two.
   Holm adjustment is applied within each family of tests listed below. The tests only
   reflect which test volumes were drawn; they say nothing about training variability
   (one seed per model).

   Files written to ``--out-dir``:

   - ``test_dice_summary_all_models.csv``: mean test Dice of every model.
   - ``crosspipeline_per_volume.csv`` (B and C), ``A_per_volume.csv``, ``D_per_volume.csv``.
   - ``crosspipeline_gap_stats.csv`` (B and C), ``A_gap_stats.csv``, ``D_gap_stats.csv``:
     loss from a pipeline change = in-domain minus out-of-domain Dice on the SAME target
     volumes. Holm over the 4 tests of B and C, over the 2 tests of A and of D.
   - ``crosspipeline_pretraining_stats.csv``: C minus B (pretrained minus random encoder),
     in-domain and out-of-domain, per target (Holm over 4).
   - ``crosspipeline_gap_shrinkage_stats.csv``: does pretraining shrink the loss? (gap of B
     minus gap of C, per volume; two tests, no adjustment).
   - ``A_vs_BC_stats.csv``: A minus C and A minus B (Holm over the 4 tests of each).
   - ``D_vs_ABC_stats.csv``: D minus C, B and A (Holm over the 4 tests of each).

   Random numbers: the bootstrap of the B and C families draws from one generator seeded
   with 0 and used in the order of the tests; the A and D families seed a new generator
   (0) for every test. Both are deterministic; the choice only affects the last decimals
   of the intervals.

Usage:
    python scripts/analysis/crosspipeline_stats.py collect --runs-dir outputs/crosspipeline \\
        --out results/crosspipeline/per_volume_dice.csv
    python scripts/analysis/crosspipeline_stats.py stats \\
        --per-volume results/crosspipeline/per_volume_dice.csv --out-dir results/crosspipeline
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINES = ("mial", "irtk")
OTHER = {"mial": "irtk", "irtk": "mial"}
# Run-folder name -> model letter. A: U-Net, B: random frozen encoder, C: pretrained
# frozen encoder, D: fully fine-tuned pretrained encoder.
MODEL_OF_RUN = {"unet": "A", "random": "B", "pretrained": "C", "finetune": "D"}
N_BOOT = 10_000


# ---------------------------------------------------------------- statistics
def bootstrap_ci(
    diff: np.ndarray, rng: np.random.Generator | None = None
) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean of ``diff``."""
    rng = np.random.default_rng(0) if rng is None else rng
    picks = rng.integers(0, len(diff), (N_BOOT, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def sign_flip_p(diff: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value of the mean of ``diff``."""
    signs = np.array(list(itertools.product([-1, 1], repeat=len(diff))))
    return float(
        (np.abs((signs * diff).mean(axis=1)) >= abs(diff.mean()) - 1e-12).mean()
    )


def holm(p_values) -> np.ndarray:
    """Holm step-down adjustment."""
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


# ---------------------------------------------------------------- collect
def collect(runs_dir: Path, out: Path) -> None:
    rows = []
    for source, run_kind in itertools.product(PIPELINES, MODEL_OF_RUN):
        for target in PIPELINES:
            path = (
                runs_dir
                / f"xp_{source}_{run_kind}_seed0"
                / f"eval_test_{target}_cases.csv"
            )
            if not path.exists():
                raise SystemExit(f"missing: {path}")
            scores = pd.read_csv(path)[["case_id", "mean_dice"]]
            scores.insert(0, "tested_on", target)
            scores.insert(0, "trained_on", source)
            scores.insert(0, "model", MODEL_OF_RUN[run_kind])
            rows.append(scores)
    table = pd.concat(rows, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out} ({len(table)} rows)")


# ---------------------------------------------------------------- stats
class Scores:
    """Per-volume Dice of every (model, trained_on) on every target, same volumes per target."""

    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table
        self.vec = {
            (m, s, t): g.set_index("case_id")["mean_dice"]
            for (m, s, t), g in table.groupby(["model", "trained_on", "tested_on"])
        }
        self.ids = {}
        for target in PIPELINES:
            sets = {
                tuple(sorted(v.index)) for k, v in self.vec.items() if k[2] == target
            }
            if len(sets) != 1:
                raise SystemExit(
                    f"the models are not scored on the same volumes for {target}"
                )
            self.ids[target] = list(next(iter(sets)))

    def get(self, model: str, source: str, target: str) -> np.ndarray:
        return self.vec[(model, source, target)].loc[self.ids[target]].values


def gap_family(scores: Scores, models: list[str], rng=None) -> pd.DataFrame:
    """Loss = in-domain minus out-of-domain Dice on the same target volumes."""
    rows = []
    for target in PIPELINES:
        for model in models:
            din = scores.get(model, target, target)
            dout = scores.get(model, OTHER[target], target)
            diff = din - dout
            low, high = bootstrap_ci(diff, rng)
            rows.append(
                {
                    "target": target,
                    "model": model,
                    "in_domain": din.mean(),
                    "out_of_domain": dout.mean(),
                    "gap": diff.mean(),
                    "ci_lo": low,
                    "ci_hi": high,
                    "p": sign_flip_p(diff),
                    "n_vol_gap_positive": int((diff > 0).sum()),
                }
            )
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p.values)
    return table


def versus_family(scores: Scores, model: str, others: list[str]) -> pd.DataFrame:
    """``model`` minus each of ``others``, per target, in-domain and out-of-domain."""
    blocks = []
    for other in others:
        rows = []
        for target in PIPELINES:
            for where, source in (
                ("in_domain", target),
                ("out_of_domain", OTHER[target]),
            ):
                a, b = (
                    scores.get(model, source, target),
                    scores.get(other, source, target),
                )
                diff = a - b
                low, high = bootstrap_ci(diff)
                rows.append(
                    {
                        "comparison": f"{model}_minus_{other}",
                        "target": target,
                        "where": where,
                        f"mean_{model}": a.mean(),
                        "mean_other": b.mean(),
                        "diff": diff.mean(),
                        "ci_lo": low,
                        "ci_hi": high,
                        "p": sign_flip_p(diff),
                        f"n_vol_{model}_better": int((diff > 0).sum()),
                    }
                )
        block = pd.DataFrame(rows)
        block["p_holm"] = holm(block.p.values)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def per_volume_wide(scores: Scores, model: str) -> pd.DataFrame:
    wide = pd.DataFrame(
        {
            f"{model}_{s}_on_{t}": pd.Series(
                scores.get(model, s, t), index=scores.ids[t]
            )
            for s in PIPELINES
            for t in PIPELINES
        }
    )
    wide.index.name = "case_id"
    return wide


def stats(per_volume: Path, out_dir: Path) -> None:
    table = pd.read_csv(per_volume)
    scores = Scores(table)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Models B and C: one generator for the bootstrap of all their families.
    rng = np.random.default_rng(0)
    gap_bc = gap_family(scores, ["C", "B"], rng).rename(columns={"model": "encoder"})
    gap_bc["encoder"] = gap_bc["encoder"].map({"C": "pretrained", "B": "random"})

    pretrain_rows = []
    for target in PIPELINES:
        for where, source in (("in_domain", target), ("out_of_domain", OTHER[target])):
            diff = scores.get("C", source, target) - scores.get("B", source, target)
            low, high = bootstrap_ci(diff, rng)
            pretrain_rows.append(
                {
                    "target": target,
                    "where": where,
                    "C_minus_B": diff.mean(),
                    "ci_lo": low,
                    "ci_hi": high,
                    "p": sign_flip_p(diff),
                    "n_vol_C_better": int((diff > 0).sum()),
                }
            )
    pretraining = pd.DataFrame(pretrain_rows)
    pretraining["p_holm"] = holm(pretraining.p.values)

    shrink_rows = []
    for target in PIPELINES:
        gaps = {
            m: scores.get(m, target, target) - scores.get(m, OTHER[target], target)
            for m in ("C", "B")
        }
        diff = gaps["B"] - gaps["C"]
        low, high = bootstrap_ci(diff, rng)
        shrink_rows.append(
            {
                "target": target,
                "gap_B_minus_gap_C": diff.mean(),
                "ci_lo": low,
                "ci_hi": high,
                "p": sign_flip_p(diff),
                "n_vol": int((diff > 0).sum()),
            }
        )
    shrinkage = pd.DataFrame(shrink_rows)

    # Models A and D: a new generator for every test.
    def loss_table(model: str) -> pd.DataFrame:
        rows = []
        for target in PIPELINES:
            din = scores.get(model, target, target)
            dout = scores.get(model, OTHER[target], target)
            diff = din - dout
            low, high = bootstrap_ci(diff)
            rows.append(
                {
                    "target": target,
                    "in_domain": din.mean(),
                    "out_of_domain": dout.mean(),
                    "loss": diff.mean(),
                    "ci_lo": low,
                    "ci_hi": high,
                    "p": sign_flip_p(diff),
                    "n_vol_loss_positive": int((diff > 0).sum()),
                }
            )
        result = pd.DataFrame(rows)
        result["p_holm"] = holm(result.p.values)
        return result

    summary = pd.DataFrame(
        [
            {
                "trained_on": s,
                "model": m,
                "test_mial": scores.get(m, s, "mial").mean(),
                "test_irtk": scores.get(m, s, "irtk").mean(),
            }
            for s in PIPELINES
            for m in ("A", "B", "C", "D")
        ]
    )

    # Mean test Dice, per volume, are written next to the statistics.
    bc_wide = table[table.model.isin(["B", "C"])].pivot_table(
        index=["tested_on", "case_id"],
        columns=["trained_on", "model"],
        values="mean_dice",
    )
    bc_wide = bc_wide.rename(columns={"B": "random", "C": "pretrained"}, level=1)
    bc_wide = bc_wide[
        [(s, e) for s in sorted(PIPELINES) for e in ("pretrained", "random")]
    ]
    bc_wide.index.names = ["tgt", "case_id"]
    bc_wide.columns.names = ["src", "enc"]

    outputs = {
        "crosspipeline_gap_stats.csv": (gap_bc, False),
        "crosspipeline_pretraining_stats.csv": (pretraining, False),
        "crosspipeline_gap_shrinkage_stats.csv": (shrinkage, False),
        "A_gap_stats.csv": (loss_table("A"), False),
        "A_vs_BC_stats.csv": (versus_family(scores, "A", ["C", "B"]), False),
        "D_gap_stats.csv": (loss_table("D"), False),
        "D_vs_ABC_stats.csv": (versus_family(scores, "D", ["C", "B", "A"]), False),
        "test_dice_summary_all_models.csv": (summary, False),
        "A_per_volume.csv": (per_volume_wide(scores, "A"), True),
        "D_per_volume.csv": (per_volume_wide(scores, "D"), True),
        "crosspipeline_per_volume.csv": (bc_wide, True),
    }
    for name, (frame, keep_index) in outputs.items():
        frame.to_csv(out_dir / name, index=keep_index)
        print("wrote", out_dir / name)
    print("\nMean test Dice (8 volumes per target)")
    print(summary.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_collect = sub.add_parser(
        "collect", help="gather the per-volume scores of the run folders"
    )
    p_collect.add_argument(
        "--runs-dir", type=Path, default=Path("outputs/crosspipeline")
    )
    p_collect.add_argument(
        "--out", type=Path, default=Path("results/crosspipeline/per_volume_dice.csv")
    )
    p_stats = sub.add_parser(
        "stats", help="paired statistics from the per-volume table"
    )
    p_stats.add_argument(
        "--per-volume",
        type=Path,
        default=Path("results/crosspipeline/per_volume_dice.csv"),
    )
    p_stats.add_argument("--out-dir", type=Path, default=Path("results/crosspipeline"))
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.runs_dir, args.out)
    else:
        stats(args.per_volume, args.out_dir)


if __name__ == "__main__":
    main()
