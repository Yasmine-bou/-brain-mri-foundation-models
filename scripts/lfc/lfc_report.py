"""Figures of the LFC test: width against the reference, and slice overlays.

Input: the same files as ``lfc_stats.py`` (``landmarks.csv``, and from the output folder
of ``infer_lfc.py``: ``lfc_cerebellum.csv``, ``img__<case>.npy``, ``pred__<case>__<model>.npz``).
The prediction and image files are copied from the cluster; they are not in the repository.

Outputs, written to ``--out-dir`` (file names start with ``--prefix``):
  <prefix>_width.png    left: predicted left-right cerebellum width against the reference
                        L_3 (dashed line = perfect agreement); right: the same points as an
                        error (predicted width minus L_3). One colour and marker per model.
  <prefix>_overlay.png  (unless --no-overlay) one axial slice per subject (columns, by increasing L_3): the raw
                        image, then the labels predicted by each model (orange = 5 = cerebellum).
                        The slice is the one at the mean predicted cerebellum centre.

Usage:
    python scripts/lfc/lfc_report.py ~/lfc_prepared_local --out out_main \\
        --labels final_A_full=A final_B_random_full=B \\
                 final_C_pretrained_full=C final_D_full=D \\
        --out-dir results/lfc --prefix lfc_main
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec

FIG_WIDTH_IN = 6.2
# Okabe-Ito based colours, readable in colour and in grey scale.
COLORS = [
    "#444444",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#0072B2",
    "#D55E00",
    "#56B4E9",
    "#000000",
]
MARKERS = ["^", "s", "o", "D", "v", "P", "X", "*"]
# Label colours for the overlay: 0 = transparent background, 1-7 = FeTA tissues.
LABEL_COLORS = [
    "#00000000",
    "#e6194b",
    "#3cb44b",
    "#ffe119",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#46f0f0",
]
CEREBELLUM = 5

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def width_figure(
    path: Path, widths: dict[str, np.ndarray], reference: np.ndarray
) -> None:
    """Width against reference (left) and width error against reference (right)."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(FIG_WIDTH_IN, 3.3), constrained_layout=True
    )
    limits = [reference.min() - 3, reference.max() + 3]
    ax_a.plot(limits, limits, color="0.4", ls="--", lw=0.9)
    ax_b.axhline(0, color="0.4", ls="--", lw=0.9)
    for i, (label, w) in enumerate(widths.items()):
        style = dict(
            color=COLORS[i % len(COLORS)],
            marker=MARKERS[i % len(MARKERS)],
            ms=4,
            lw=0.8,
            alpha=0.9,
            label=label,
        )
        ax_a.plot(reference, w, **style)
        ax_b.plot(reference, w - reference, **style)
    ax_a.set(
        xlim=limits,
        ylim=limits,
        xlabel="Reference L_3 (read as TCD, mm)",
        ylabel="Predicted cerebellum width (mm)",
    )
    ax_a.set_aspect("equal")
    ax_b.set(
        xlim=limits,
        ylim=(-3, 3),
        xlabel="Reference L_3 (read as TCD, mm)",
        ylabel="Predicted minus reference (mm)",
    )
    handles, names = ax_a.get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="outside lower center",
        ncol=min(len(names), 4),
        handlelength=1.6,
        columnspacing=1.0,
        frameon=False,
    )
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.text(
            -0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold"
        )
    fig.savefig(path, dpi=250)
    plt.close(fig)


def overlay_figure(
    path: Path,
    run_dir: Path,
    cases: list[str],
    models: list[str],
    labels: dict[str, str],
    reference: dict[str, float],
    dpi: int,
) -> None:
    """One axial slice per case: raw image, then each model's labels."""
    cmap = ListedColormap(LABEL_COLORS)
    n_rows, n_cols = len(models) + 1, len(cases)
    height = 0.55 + 0.77 * n_rows
    fig = plt.figure(figsize=(FIG_WIDTH_IN, height))
    grid = GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        left=0.12,
        right=0.995,
        top=1 - 0.55 / height,
        bottom=0.005,
        wspace=0.03,
        hspace=0.03,
    )
    for j, case in enumerate(cases):
        image = np.load(run_dir / f"img__{case}.npy").astype(np.float32)
        preds = {m: np.load(run_dir / f"pred__{case}__{m}.npz")["pred"] for m in models}
        centres = [
            np.argwhere(p == CEREBELLUM).mean(0)
            for p in preds.values()
            if (p == CEREBELLUM).any()
        ]
        centre = np.mean(centres, axis=0) if centres else np.array([np.nan])
        z = int(round(centre[0])) if np.isfinite(centre).all() else image.shape[0] // 2
        low, high = np.percentile(image[z], [1, 99])
        for i in range(n_rows):
            ax = fig.add_subplot(grid[i, j])
            ax.imshow(image[z], cmap="gray", vmin=low, vmax=high)
            if i > 0:
                ax.imshow(
                    preds[models[i - 1]][z],
                    cmap=cmap,
                    vmin=0,
                    vmax=7,
                    alpha=0.55,
                    interpolation="nearest",
                )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(
                    f"#{case.replace('lfc-', '')}\n{reference[case]:.0f} mm",
                    loc="center",
                    fontsize=9,
                    pad=3,
                )
            if j == 0:
                ax.set_ylabel(
                    "Image" if i == 0 else labels[models[i - 1]],
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=9,
                    labelpad=4,
                )
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("lfc_dir", type=Path)
    parser.add_argument(
        "--out", default="out", help="output folder of infer_lfc.py inside lfc_dir"
    )
    parser.add_argument(
        "--labels", nargs="*", help="run=label pairs, in the order of the figures"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--prefix", default="lfc")
    parser.add_argument(
        "--overlay-dpi",
        type=int,
        default=140,
        help="resolution of the overlay figure (file size grows with it)",
    )
    parser.add_argument(
        "--no-overlay", action="store_true", help="draw the width figure only"
    )
    args = parser.parse_args()

    lfc = args.lfc_dir.expanduser()
    run_dir = lfc / args.out
    landmarks = pd.read_csv(lfc / "landmarks.csv").set_index("case")["TCD_mm"]
    rows = pd.read_csv(run_dir / "lfc_cerebellum.csv")
    if args.labels:
        labels = dict(item.split("=", 1) for item in args.labels)
        models = list(labels)
    else:
        models = sorted(rows.model.unique())
        labels = {m: m.replace("xp_", "").replace("_seed0", "") for m in models}
    cases = sorted(rows.case.unique(), key=lambda c: float(landmarks[c]))
    reference = np.array([landmarks[c] for c in cases], dtype=float)
    widths = {
        labels[m]: np.array(
            [
                rows[(rows.case == c) & (rows.model == m)].cerebellum_LR_mm.iloc[0]
                for c in cases
            ],
            dtype=float,
        )
        for m in models
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    width_path = args.out_dir / f"{args.prefix}_width.png"
    overlay_path = args.out_dir / f"{args.prefix}_overlay.png"
    width_figure(width_path, widths, reference)
    print("wrote", width_path)
    if not args.no_overlay:
        overlay_figure(
            overlay_path,
            run_dir,
            cases,
            models,
            labels,
            {c: float(landmarks[c]) for c in cases},
            args.overlay_dpi,
        )
        print("wrote", overlay_path)


if __name__ == "__main__":
    main()
