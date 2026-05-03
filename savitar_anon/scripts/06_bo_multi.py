"""Phase-4 main: offline BO benchmark across cell lines x methods x seeds.

Methods (5):
    random           : random search baseline (no model)
    hamming+zero     : ScaleKernel(HammingPair * MixedMatern), ZeroMean
    hamming+bliss    : same kernel, HillBlissMean
    ours+zero        : ScaleKernel(MonoFingerprintKernel), ZeroMean
    ours+bliss       : same kernel, HillBlissMean   (== our full method)

Run mode:
    Default config below produces a "rapid evidence" run (2 cells, 2 seeds,
    n_init=10, n_iter=20). To get the headline numbers, bump CELL_TOP_K, N_SEEDS,
    N_INIT, and N_ITER and run again — each is independently scalable.

Outputs:
    results/bo_multi_summary.parquet     : (cell_line, method, seed, step, regret, best_so_far)
    results/bo_multi_cell_<CELL>.png     : per-cell regret curves (mean ± SD over seeds)
    results/bo_multi_overall.png         : aggregate across cells (final regret bars)
    results/bo_multi_summary.txt         : text table of final regrets per method per cell
"""

from __future__ import annotations

import logging
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.almanac_bo import make_combo_pool, make_factory
from src.bo_loop import BOTrace, run_bo_loop, run_random_loop
from src.combo_kernel import MonoFingerprintKernel


# ---- Config (full-panel headline run) ----
CELL_TOP_K     = 60         # number of cell lines (full NCI-60; all 105 fits)
N_SEEDS        = 10
N_INIT         = 10
N_ITER         = 20
FIT_ITERS      = 30
FIT_LR         = 0.05
EMBED_DIM      = 8
INTERACTION_ORDER = 2
POOL_SUBSAMPLE = 4000       # uniformly subsample candidates per cell line; None = use all

METHODS: list[tuple[str, dict]] = [
    ("random",            {"kind": "random"}),
    ("hamming+zero",      {"kind": "gp", "kernel_kind": "hamming",          "mean_kind": "zero"}),
    ("act_hamming+zero",  {"kind": "gp", "kernel_kind": "activity_hamming", "mean_kind": "zero"}),
    ("tanimoto+zero",     {"kind": "gp", "kernel_kind": "tanimoto",         "mean_kind": "zero"}),
    ("ours+zero",         {"kind": "gp", "kernel_kind": "ours",             "mean_kind": "zero"}),
]
METHOD_COLORS = {
    "random":           "C7",
    "hamming+zero":     "C1",
    "act_hamming+zero": "C3",
    "tanimoto+zero":    "C2",
    "ours+zero":        "C0",
}


def safe_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


def pick_cell_lines(combo: pd.DataFrame, fits: pd.DataFrame, top_k: int) -> list[str]:
    """Pick the top-k most-screened cell lines that have a complete drug pool."""
    cl_counts = combo["cell_line"].value_counts()
    fits_succ = fits[fits["success"]]
    rows = []
    # Consider all candidate cell lines (no hardcoded cap), then pick top_k by
    # (n_fits_ok, n_combo_rows) so we always prefer cells with full Hill coverage.
    for cl in cl_counts.index:
        rows.append((cl, int(cl_counts[cl]), int((fits_succ["cell_line"] == cl).sum())))
    rows.sort(key=lambda t: (t[2], t[1]), reverse=True)
    return [r[0] for r in rows[:top_k]]


def run_method(method_name: str, method_cfg: dict,
               x_pool: torch.Tensor, y_pool: torch.Tensor,
               fits: pd.DataFrame, cell_line: str,
               seed: int, log) -> BOTrace:
    if method_cfg["kind"] == "random":
        return run_random_loop(x_pool, y_pool, n_init=N_INIT, n_iter=N_ITER,
                               seed=seed, method=method_name)
    factory = make_factory(
        method_cfg["kernel_kind"], method_cfg["mean_kind"],
        fits, cell_line=cell_line,
        n_drugs=2, embedding_dim=EMBED_DIM, interaction_order=INTERACTION_ORDER,
    )
    return run_bo_loop(x_pool, y_pool, factory,
                       n_init=N_INIT, n_iter=N_ITER, seed=seed,
                       fit_iters=FIT_ITERS, fit_lr=FIT_LR,
                       method=method_name, verbose=True)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("bo_multi")

    out_dir = ROOT / "results"
    fits = pd.read_parquet(out_dir / "hill_fits.parquet")
    combo = pd.read_parquet(out_dir / "almanac_combo.parquet")

    cells = pick_cell_lines(combo, fits, CELL_TOP_K)
    log.info("Cells: %s", cells)

    rows: list[dict] = []
    summary_rows: list[dict] = []
    t_total = time.time()

    for cell_line in cells:
        log.info("=== %s ===", cell_line)
        # Build pool once per cell line.
        seed_kernel = MonoFingerprintKernel(fits, cell_line=cell_line, n_drugs=2,
                                            embedding_dim=EMBED_DIM,
                                            interaction_order=INTERACTION_ORDER)
        x_pool, y_pool, _ = make_combo_pool(combo, cell_line, seed_kernel)
        log.info("  full pool=%d  global_min y=%.2f", len(x_pool), float(y_pool.min()))

        if POOL_SUBSAMPLE is not None and len(x_pool) > POOL_SUBSAMPLE:
            sub_rng = np.random.default_rng(13)
            sub_idx = np.sort(sub_rng.choice(len(x_pool), size=POOL_SUBSAMPLE, replace=False))
            x_pool = x_pool[torch.tensor(sub_idx, dtype=torch.long)]
            y_pool = y_pool[torch.tensor(sub_idx, dtype=torch.long)]
            log.info("  subsampled pool=%d  new global_min y=%.2f",
                     len(x_pool), float(y_pool.min()))

        for method_name, method_cfg in METHODS:
            for seed in range(N_SEEDS):
                t0 = time.time()
                trace = run_method(method_name, method_cfg, x_pool, y_pool,
                                   fits, cell_line, seed, log)
                dt = time.time() - t0
                log.info("  %-15s seed=%d  final_regret=%6.3f  (%.1fs)",
                         method_name, seed, trace.regret[-1], dt)

                # Record full trajectory
                for step, (r, b) in enumerate(zip(trace.regret, trace.best_so_far)):
                    rows.append({
                        "cell_line": cell_line,
                        "method": method_name,
                        "seed": seed,
                        "step": step,
                        "regret": float(r),
                        "best_so_far": float(b),
                    })
                summary_rows.append({
                    "cell_line": cell_line,
                    "method": method_name,
                    "seed": seed,
                    "final_regret": float(trace.regret[-1]),
                    "wall_time_s": dt,
                })

    log.info("Total wall time: %.1fs", time.time() - t_total)

    # ---- Save raw traces ----
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "bo_multi_summary.parquet", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_parquet(out_dir / "bo_multi_summary_perseed.parquet", index=False)

    # ---- Per-cell regret curves ----
    for cell_line in cells:
        sub = df[df["cell_line"] == cell_line]
        fig, ax = plt.subplots(1, 1, figsize=(8, 5), constrained_layout=True)
        for method_name, _ in METHODS:
            piv = sub[sub["method"] == method_name].pivot_table(
                index="seed", columns="step", values="regret"
            )
            mean = piv.mean(axis=0).to_numpy()
            sd   = piv.std(axis=0).to_numpy()
            x = np.arange(len(mean))
            color = METHOD_COLORS[method_name]
            ax.plot(x, mean, lw=2, color=color, label=method_name)
            ax.fill_between(x, mean - sd, mean + sd, alpha=0.18, color=color)
        ax.axvline(N_INIT - 1, color="gray", ls="--", lw=0.8)
        ax.text(N_INIT - 1, ax.get_ylim()[1], " end init", fontsize=8, color="gray",
                verticalalignment="top")
        ax.set_xlabel("Cumulative observation (init + BO step)")
        ax.set_ylabel("Simple regret  (best y so far  −  global min)")
        ax.set_title(f"BO regret on {cell_line}  "
                     f"(n_init={N_INIT}, n_iter={N_ITER}, seeds={N_SEEDS})")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.savefig(out_dir / f"bo_multi_cell_{safe_filename(cell_line)}.png", dpi=120)
        plt.close(fig)

    # ---- Overall final-regret bars ----
    fr = (summary.groupby(["cell_line", "method"], observed=True)["final_regret"]
                  .agg(["mean", "std"]).reset_index())
    fig, ax = plt.subplots(1, 1, figsize=(10, 5), constrained_layout=True)
    methods_order = [m for m, _ in METHODS]
    width = 0.8 / max(1, len(cells))
    cell_x = np.arange(len(methods_order))
    for ci, cl in enumerate(cells):
        sub_fr = fr[fr["cell_line"] == cl].set_index("method").reindex(methods_order)
        ax.bar(cell_x + ci * width - 0.4 + width / 2,
               sub_fr["mean"].to_numpy(),
               yerr=sub_fr["std"].to_numpy(),
               width=width, label=cl, capsize=3)
    ax.set_xticks(cell_x)
    ax.set_xticklabels(methods_order, rotation=20, ha="right")
    ax.set_ylabel("Final regret  (mean ± SD over seeds; lower = better)")
    ax.set_title("Final BO regret per method per cell line")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.savefig(out_dir / "bo_multi_overall.png", dpi=120)
    plt.close(fig)

    # ---- Text summary ----
    lines: list[str] = []
    def p(s: str = "") -> None:
        log.info("%s", s); lines.append(s)
    p()
    p("=== Final regret per (cell, method): mean ± std over seeds ===")
    pivot = (summary.groupby(["method", "cell_line"], observed=True)["final_regret"]
                     .agg(["mean", "std"]).reset_index())
    p(f"{'method':16s}  " + "  ".join(f"{cl:>22s}" for cl in cells))
    for m in methods_order:
        line = f"{m:16s}"
        for cl in cells:
            row = pivot[(pivot["method"] == m) & (pivot["cell_line"] == cl)]
            if len(row) == 0:
                line += f"  {'--':>22s}"
            else:
                mu, sd = float(row["mean"].iloc[0]), float(row["std"].iloc[0])
                line += f"  {mu:>10.3f} ± {sd:>6.3f}     "
        p(line)
    p()
    avg = summary.groupby("method", observed=True)["final_regret"].mean()
    p("Average final regret over all (cell, seed) combos:")
    for m in methods_order:
        p(f"  {m:16s}  {avg.get(m, float('nan')):.3f}")
    (out_dir / "bo_multi_summary.txt").write_text("\n".join(lines) + "\n")
    log.info("Wrote summary parquet, per-cell PNGs, overall PNG, text summary.")


if __name__ == "__main__":
    main()
