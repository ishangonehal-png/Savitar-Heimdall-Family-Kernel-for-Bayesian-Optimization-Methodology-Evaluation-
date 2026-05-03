"""Generate publication-ready figures for the paper from results/ parquets.

Outputs (placed in paper/figures/):
  fig1_almanac.pdf          : 2-panel ALMANAC headline (aggregate + representative
                              cell regret curves).
  fig1_almanac.png          : same, raster.

Reads:
  results/bo_multi_summary.parquet           (full per-step traces)
  results/bo_multi_summary_perseed.parquet   (per-seed final regret)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


METHODS = ["random", "hamming+zero", "act_hamming+zero", "tanimoto+zero", "ours+zero"]
METHOD_LABELS = {
    "random":           "Random",
    "hamming+zero":     "Hamming",
    "act_hamming+zero": "Act-Hamming",
    "tanimoto+zero":    "Tanimoto",
    "ours+zero":        "Heimdall",
}
METHOD_COLORS = {
    "random":           "#9aa0a6",   # gray
    "hamming+zero":     "#f4a261",   # orange
    "act_hamming+zero": "#e76f51",   # red
    "tanimoto+zero":    "#2a9d8f",   # teal
    "ours+zero":        "#1f77b4",   # blue
}


def fig1_almanac(out_path: Path) -> None:
    summary_per = pd.read_parquet(ROOT / "results" / "bo_multi_summary_perseed.parquet")
    df = pd.read_parquet(ROOT / "results" / "bo_multi_summary.parquet")

    # ---- panel (a): aggregate bar chart ----
    agg = (summary_per.groupby("method", observed=True)["final_regret"]
                       .agg(["mean", "std", "count"]).reindex(METHODS))

    # Cell-level winners
    piv = summary_per.groupby(["cell_line", "method"], observed=True)["final_regret"].mean().unstack("method")
    winners = piv.idxmin(axis=1).value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6),
                             constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.4]})

    ax = axes[0]
    x = np.arange(len(METHODS))
    means = agg["mean"].to_numpy()
    sds = agg["std"].to_numpy()
    colors = [METHOD_COLORS[m] for m in METHODS]
    bars = ax.bar(x, means, yerr=sds, color=colors,
                  edgecolor="black", linewidth=0.6, capsize=3)
    # Annotate bar with mean
    for xi, m in zip(x, means):
        ax.text(xi, m + 1.0, f"{m:.1f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS],
                       rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Final regret (lower = better)", fontsize=9)
    ax.set_title("(a) Aggregate over 60 cells $\\times$ 10 seeds", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, max(means + sds) * 1.15)

    # ---- panel (b): representative regret curves ----
    # Pick 3 cells: one big-win for ours, one moderate, one where ours ties baselines.
    rep_cells = ["OVCAR-8", "MDA-MB-231/ATCC", "SF-539"]
    ax = axes[1]
    # Plot only ours+zero and one baseline to keep it readable; or all four with thinner lines.
    for method in METHODS:
        for ci, cell in enumerate(rep_cells):
            piv = (df[(df["cell_line"] == cell) & (df["method"] == method)]
                   .pivot_table(index="seed", columns="step", values="regret"))
            mean = piv.mean(axis=0).to_numpy()
            xs = np.arange(len(mean))
            color = METHOD_COLORS[method]
            ls = ["-", "--", ":"][ci]
            label = f"{METHOD_LABELS[method]} ({cell})" if ci == 0 else None
            ax.plot(xs, mean, color=color, ls=ls, lw=1.6,
                    label=label if method == "ours+zero" or ci == 0 else None,
                    alpha=0.95)
    ax.axvline(9, color="gray", ls=":", lw=0.7)
    ax.text(9, ax.get_ylim()[1], " end init", fontsize=7, color="gray",
            verticalalignment="top")
    ax.set_xlabel("Cumulative observations", fontsize=9)
    ax.set_ylabel("Mean regret across seeds", fontsize=9)
    ax.set_title("(b) Representative cells: OVCAR-8, MDA-MB-231, SF-539", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Build legend manually: 4 methods (color), 3 cells (linestyle)
    from matplotlib.lines import Line2D
    method_handles = [
        Line2D([0], [0], color=METHOD_COLORS[m], lw=2.0, label=METHOD_LABELS[m])
        for m in METHODS
    ]
    cell_handles = [
        Line2D([0], [0], color="black", lw=1.4, ls=ls, label=cell)
        for ls, cell in zip(["-", "--", ":"], rep_cells)
    ]
    leg1 = ax.legend(handles=method_handles, loc="upper right",
                     fontsize=7, ncol=2, frameon=True)
    ax.add_artist(leg1)
    ax.legend(handles=cell_handles, loc="lower left",
              fontsize=7, ncol=1, frameon=True)

    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path.with_suffix('.pdf')}")
    print(f"wrote {out_path.with_suffix('.png')}")


def fig3_ode_relabel(src_path: Path, dst_path: Path) -> None:
    """Just copy the existing screen_to_schedule figure as fig3 (kept generated by 08)."""
    import shutil
    shutil.copy(src_path, dst_path)
    print(f"copied {dst_path}")


def main() -> None:
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig1_almanac(fig_dir / "fig1_almanac")
    fig3_ode_relabel(ROOT / "results" / "screen_to_schedule.png",
                     fig_dir / "fig3_ode.png")


if __name__ == "__main__":
    main()
