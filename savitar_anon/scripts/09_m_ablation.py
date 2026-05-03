"""Phase-6: M-ablation. Does the learnable Hill->embedding projection M matter?

Compares three methods on a small panel of cell lines:
    random       : uninformed baseline
    ours+zero    : ScaleKernel(MonoFingerprintKernel) with full learnable M (4 -> q)
    ours_no_m+zero: ScaleKernel(MonoFingerprintKernelNoM) with M = I_4 (frozen)

The question this answers: is the learnable projection from raw 4-dim Hill
parameters into a higher-dimensional embedding doing useful work, or is the
"(1 - s_i) gate + symmetric CP interaction tensor on raw e_z" sufficient?

If `ours_no_m` ties or beats `ours`, the projection M is not contributing and
the cross-pair-generalization story weakens. If `ours` clearly wins, M is
doing useful work and the AISTATS/journal extension story stays intact.
"""

from __future__ import annotations

import logging
import sys
import time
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


# ---- Config ----
CELL_TOP_K     = 10
N_SEEDS        = 5
N_INIT         = 10
N_ITER         = 20
FIT_ITERS      = 30
FIT_LR         = 0.05
EMBED_DIM      = 8
INTERACTION_ORDER = 2
POOL_SUBSAMPLE = 4000

METHODS: list[tuple[str, dict]] = [
    ("random",         {"kind": "random"}),
    ("ours+zero",      {"kind": "gp", "kernel_kind": "ours",      "mean_kind": "zero"}),
    ("ours_no_m+zero", {"kind": "gp", "kernel_kind": "ours_no_m", "mean_kind": "zero"}),
]
METHOD_COLORS = {
    "random":         "C7",
    "ours+zero":      "C0",
    "ours_no_m+zero": "C2",
}


def safe_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


def pick_cell_lines(combo: pd.DataFrame, fits: pd.DataFrame, top_k: int) -> list[str]:
    cl_counts = combo["cell_line"].value_counts()
    fits_succ = fits[fits["success"]]
    rows = []
    for cl in cl_counts.index:
        rows.append((cl, int(cl_counts[cl]), int((fits_succ["cell_line"] == cl).sum())))
    rows.sort(key=lambda t: (t[2], t[1]), reverse=True)
    return [r[0] for r in rows[:top_k]]


def run_method(method_name: str, method_cfg: dict,
               x_pool: torch.Tensor, y_pool: torch.Tensor,
               fits: pd.DataFrame, cell_line: str,
               seed: int) -> BOTrace:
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
                       method=method_name, verbose=False)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("m_ablation")

    out_dir = ROOT / "results"
    fits = pd.read_parquet(out_dir / "hill_fits.parquet")
    combo = pd.read_parquet(out_dir / "almanac_combo.parquet")

    cells = pick_cell_lines(combo, fits, CELL_TOP_K)
    log.info("Cells (top %d): %s", CELL_TOP_K, cells)

    rows: list[dict] = []
    summary_rows: list[dict] = []
    t_total = time.time()

    for cell_line in cells:
        log.info("=== %s ===", cell_line)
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
                                   fits, cell_line, seed)
                dt = time.time() - t0
                log.info("  %-15s seed=%d  final_regret=%6.3f  (%.1fs)",
                         method_name, seed, trace.regret[-1], dt)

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

    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "m_ablation_summary.parquet", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_parquet(out_dir / "m_ablation_summary_perseed.parquet", index=False)

    # ---- Per-cell regret curves ----
    n_cells = len(cells)
    ncols = min(4, n_cells)
    nrows = int(np.ceil(n_cells / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.0 * nrows),
                             constrained_layout=True, squeeze=False)
    for i, cell_line in enumerate(cells):
        ax = axes[i // ncols, i % ncols]
        sub = df[df["cell_line"] == cell_line]
        for method_name, _ in METHODS:
            piv = sub[sub["method"] == method_name].pivot_table(
                index="seed", columns="step", values="regret"
            )
            mean = piv.mean(axis=0).to_numpy()
            sd = piv.std(axis=0).to_numpy()
            x = np.arange(len(mean))
            color = METHOD_COLORS[method_name]
            ax.plot(x, mean, lw=1.8, color=color, label=method_name)
            ax.fill_between(x, mean - sd, mean + sd, alpha=0.18, color=color)
        ax.axvline(N_INIT - 1, color="gray", ls="--", lw=0.6)
        ax.set_title(cell_line, fontsize=10)
        ax.grid(True, alpha=0.3)
        if i % ncols == 0:
            ax.set_ylabel("Regret")
        if i // ncols == nrows - 1:
            ax.set_xlabel("Step")
        if i == 0:
            ax.legend(loc="upper right", fontsize=7)
    # Hide unused subplots
    for j in range(n_cells, nrows * ncols):
        axes[j // ncols, j % ncols].set_visible(False)
    fig.suptitle(f"M-ablation: BO regret per cell  (n_init={N_INIT}, n_iter={N_ITER}, seeds={N_SEEDS})",
                 fontsize=11)
    fig.savefig(out_dir / "m_ablation_curves.png", dpi=120)
    plt.close(fig)

    # ---- Aggregate bars (mean final regret across cells x seeds) ----
    fig, ax = plt.subplots(1, 1, figsize=(7, 4), constrained_layout=True)
    methods_order = [m for m, _ in METHODS]
    avg = summary.groupby("method", observed=True)["final_regret"].agg(["mean", "std"])
    avg = avg.reindex(methods_order)
    x = np.arange(len(methods_order))
    ax.bar(x, avg["mean"].to_numpy(),
           yerr=avg["std"].to_numpy(),
           color=[METHOD_COLORS[m] for m in methods_order],
           capsize=4, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(methods_order, rotation=10)
    ax.set_ylabel("Final regret  (mean ± SD over cells × seeds)")
    ax.set_title("M-ablation aggregate")
    ax.grid(True, alpha=0.3, axis="y")
    fig.savefig(out_dir / "m_ablation_aggregate.png", dpi=120)
    plt.close(fig)

    # ---- Text summary ----
    lines: list[str] = []
    def p(s: str = "") -> None:
        log.info("%s", s); lines.append(s)
    p()
    p("=== M-ablation: final regret per (cell, method): mean ± std over seeds ===")
    pivot = (summary.groupby(["method", "cell_line"], observed=True)["final_regret"]
                     .agg(["mean", "std"]).reset_index())
    p(f"{'method':18s}  " + "  ".join(f"{cl:>14s}" for cl in cells))
    for m in methods_order:
        line = f"{m:18s}"
        for cl in cells:
            row = pivot[(pivot["method"] == m) & (pivot["cell_line"] == cl)]
            if len(row) == 0:
                line += f"  {'--':>14s}"
            else:
                mu, sd = float(row["mean"].iloc[0]), float(row["std"].iloc[0])
                line += f"  {mu:>6.2f} ± {sd:>4.2f}"
        p(line)
    p()
    p("Average final regret over (cell, seed):")
    for m in methods_order:
        mu = float(avg.loc[m, "mean"])
        sd = float(avg.loc[m, "std"])
        p(f"  {m:18s}  {mu:6.3f} ± {sd:5.3f}")
    p()
    # Pairwise: ours vs ours_no_m
    if {"ours+zero", "ours_no_m+zero"}.issubset(set(methods_order)):
        a = summary[summary["method"] == "ours+zero"].set_index(["cell_line", "seed"])["final_regret"]
        b = summary[summary["method"] == "ours_no_m+zero"].set_index(["cell_line", "seed"])["final_regret"]
        common = a.index.intersection(b.index)
        d = (a.loc[common] - b.loc[common]).to_numpy()  # negative => ours better
        n = len(d)
        wins_ours = int((d < 0).sum())
        ties = int((d == 0).sum())
        wins_no_m = int((d > 0).sum())
        p(f"Pairwise (ours - ours_no_m) over {n} (cell, seed):")
        p(f"  mean diff = {d.mean():+.3f}   median diff = {np.median(d):+.3f}")
        p(f"  ours wins (lower regret): {wins_ours}/{n}")
        p(f"  ties:                     {ties}/{n}")
        p(f"  ours_no_m wins:           {wins_no_m}/{n}")
    (out_dir / "m_ablation_summary.txt").write_text("\n".join(lines) + "\n")
    log.info("Wrote summary parquet, curves PNG, aggregate PNG, text summary.")


if __name__ == "__main__":
    main()
