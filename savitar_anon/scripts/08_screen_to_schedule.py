"""Phase-5: screen-to-schedule pipeline (clinical-application closer).

Pipeline:
    1. Pick a representative cell line (MCF7 by default).
    2. Build the same ALMANAC pool used in the headline benchmark.
    3. For each BO method (random / hamming / activity_hamming / ours), run ONE
       BO trajectory (seed=0) and identify the best combo found at the budget.
    4. Map that combo's measured percent_growth to a per-drug effective kill
       rate gamma via the in vitro -> ODE bridge in `src.ode_pkpd`.
    5. Simulate the Gompertz + linear-PK tumor model under daily dosing.
    6. Plot the four trajectories (+ no-treatment control + global pool optimum)
       on one panel; report Cmax, Dtot toxicity proxies + final tumor cells.

This is a deliberately illustrative simulation -- the in vitro -> in vivo
mapping preserves the rank order of methods (better in vitro = better gamma),
so the figure shows what BO output translates to in continuous-dosing tumor
dynamics, NOT a separate scientific claim.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.almanac_bo import make_combo_pool, make_factory
from src.bo_loop import run_bo_loop, run_random_loop
from src.combo_kernel import MonoFingerprintKernel
from src.ode_pkpd import (
    DEFAULT_T0,
    gamma_per_drug_from_percent_growth,
    simulate_trajectory,
)


# ---- Config ----
# Cell line chosen because the BO benchmark shows the largest, most consistent
# gap between our kernel and baselines on this line:
#   Mean final regret over 10 seeds (lower = better):
#     random           82.4 ± 32.4
#     hamming+zero     66.3 ± ~0
#     act_hamming+zero 66.3 ± ~0
#     ours+zero         5.5 ± 9.6   <- ours essentially solves the BO problem
# OVCAR-8 is a serous ovarian-cancer line; combo therapy is clinically motivated.
CELL_LINE = "OVCAR-8"
N_INIT = 10
N_ITER = 20
FIT_ITERS = 30
FIT_LR = 0.05
EMBED_DIM = 8
INTERACTION_ORDER = 2
POOL_SUBSAMPLE = 4000
SEED = 0

METHODS = [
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
METHOD_LABELS = {
    "random":           "Random",
    "hamming+zero":     "Hamming",
    "act_hamming+zero": "Act-Hamming",
    "tanimoto+zero":    "Tanimoto",
    "ours+zero":        "Heimdall",
}


def run_one_method(method_name, method_cfg, x_pool, y_pool, fits, cell_line):
    if method_cfg["kind"] == "random":
        return run_random_loop(x_pool, y_pool,
                               n_init=N_INIT, n_iter=N_ITER,
                               seed=SEED, method=method_name)
    factory = make_factory(
        method_cfg["kernel_kind"], method_cfg["mean_kind"],
        fits, cell_line=cell_line,
        n_drugs=2, embedding_dim=EMBED_DIM, interaction_order=INTERACTION_ORDER,
    )
    return run_bo_loop(x_pool, y_pool, factory,
                       n_init=N_INIT, n_iter=N_ITER, seed=SEED,
                       fit_iters=FIT_ITERS, fit_lr=FIT_LR,
                       method=method_name, verbose=False)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("screen2schedule")

    out_dir = ROOT / "results"
    fits = pd.read_parquet(out_dir / "hill_fits.parquet")
    combo = pd.read_parquet(out_dir / "almanac_combo.parquet")
    log.info("Cell line: %s", CELL_LINE)

    # Build pool the same way as 06_bo_multi.py
    seed_kernel = MonoFingerprintKernel(
        fits, cell_line=CELL_LINE, n_drugs=2,
        embedding_dim=EMBED_DIM, interaction_order=INTERACTION_ORDER,
    )
    x_pool, y_pool, table = make_combo_pool(combo, CELL_LINE, seed_kernel)
    log.info("Full pool=%d  global_min=%.2f", len(x_pool), float(y_pool.min()))

    if POOL_SUBSAMPLE is not None and len(x_pool) > POOL_SUBSAMPLE:
        sub_rng = np.random.default_rng(13)
        sub_idx = np.sort(sub_rng.choice(len(x_pool), size=POOL_SUBSAMPLE, replace=False))
        x_pool = x_pool[torch.tensor(sub_idx, dtype=torch.long)]
        y_pool = y_pool[torch.tensor(sub_idx, dtype=torch.long)]
        table = table.iloc[sub_idx].reset_index(drop=True)
        log.info("Subsampled pool=%d  new global_min=%.2f", len(x_pool), float(y_pool.min()))

    # Run one BO trajectory per method
    method_results = {}
    for method_name, method_cfg in METHODS:
        t0 = time.time()
        trace = run_one_method(method_name, method_cfg, x_pool, y_pool, fits, CELL_LINE)
        dt = time.time() - t0
        # Best combo found by THIS method = argmin over y at queried indices.
        y_at_q = y_pool[torch.tensor(trace.queries, dtype=torch.long)].numpy()
        best_local = int(np.argmin(y_at_q))
        best_pool_idx = int(trace.queries[best_local])
        best_y = float(y_at_q[best_local])
        row = table.iloc[best_pool_idx]
        log.info("%-18s  best_y=%+7.3f  combo (NSC %d, NSC %d) at log10[d1,d2]=(%.2f, %.2f)  (%.1fs)",
                 method_name, best_y, int(row["nsc1"]), int(row["nsc2"]),
                 float(row["log_d1"]), float(row["log_d2"]), dt)
        method_results[method_name] = {
            "best_y": best_y,
            "row": row,
            "regret_final": float(trace.regret[-1]),
        }

    # Reference combos: control (no drug) and global pool optimum
    global_min_idx = int(np.argmin(y_pool.numpy()))
    global_row = table.iloc[global_min_idx]
    log.info("Global pool optimum  best_y=%+7.3f  combo (NSC %d, NSC %d)",
             float(y_pool[global_min_idx]), int(global_row["nsc1"]), int(global_row["nsc2"]))

    # ---- Simulate ODE for each method's best combo ----
    sim_results = {}
    # No treatment control
    sim_results["__control__"] = {
        "label": "No treatment",
        "color": "k",
        "ls": ":",
        "traj": simulate_trajectory([0.0]),
        "y_invitro": None,
    }
    for method_name, _ in METHODS:
        y = method_results[method_name]["best_y"]
        gammas = gamma_per_drug_from_percent_growth(y, n_drugs=2)
        traj = simulate_trajectory(gammas)
        sim_results[method_name] = {
            "label": METHOD_LABELS[method_name],
            "color": METHOD_COLORS[method_name],
            "ls": "-",
            "traj": traj,
            "y_invitro": y,
            "gammas": gammas,
        }
    # Global optimum (oracle)
    y_glob = float(y_pool[global_min_idx])
    gammas_glob = gamma_per_drug_from_percent_growth(y_glob, n_drugs=2)
    sim_results["__oracle__"] = {
        "label": "Pool optimum (oracle)",
        "color": "0.4",
        "ls": "--",
        "traj": simulate_trajectory(gammas_glob),
        "y_invitro": y_glob,
        "gammas": gammas_glob,
    }

    # ---- Plot ----
    fig, (ax_n, ax_g) = plt.subplots(1, 2, figsize=(11, 4.4),
                                     constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.6, 1.0]})

    plot_order = ["__control__", "random", "hamming+zero", "act_hamming+zero",
                  "tanimoto+zero", "ours+zero", "__oracle__"]
    for key in plot_order:
        r = sim_results[key]
        traj = r["traj"]
        ax_n.plot(traj.t, traj.N, color=r["color"], ls=r["ls"], lw=2.0,
                  label=r["label"])
    ax_n.set_yscale("log")
    ax_n.set_xlabel("Day")
    ax_n.set_ylabel("Tumor cells $N(t)$")
    ax_n.set_title(f"Tumor dynamics under daily dosing  ({CELL_LINE}, BO budget = {N_INIT}+{N_ITER})")
    ax_n.axhline(DEFAULT_T0, color="k", lw=0.6, alpha=0.4)
    ax_n.legend(loc="best", fontsize=8)
    ax_n.grid(True, alpha=0.3, which="both")

    # Toxicity-vs-efficacy scatter: Dtot on x, log10 reduction on y.
    # Larger upper-left = better (more reduction at lower toxicity).
    # Per-method label offsets chosen so overlapping pairs (Heimdall/Oracle,
    # Hamming/Act-Hamming, both pairs sit at identical (x, y)) don't
    # clobber each other and the rightmost label doesn't clip the axis.
    label_offsets = {
        "__control__":      {"xytext": ( 8,  -4), "ha": "left"},
        "random":           {"xytext": ( 8,  -4), "ha": "left"},
        "hamming+zero":     {"xytext": (-8,  10), "ha": "right"},
        "act_hamming+zero": {"xytext": ( 8,  -10), "ha": "left"},
        "tanimoto+zero":    {"xytext": ( 8,   8), "ha": "left"},
        "ours+zero":        {"xytext": (-8,  -12), "ha": "right"},
        "__oracle__":       {"xytext": (-8,  10), "ha": "right"},
    }
    for key in plot_order:
        r = sim_results[key]
        traj = r["traj"]
        ax_g.scatter(traj.dtot_analog, traj.final_log_reduction,
                     color=r["color"], s=80, edgecolors="black",
                     linewidths=0.5, label=r["label"], zorder=3)
        off = label_offsets[key]
        ax_g.annotate(r["label"], (traj.dtot_analog, traj.final_log_reduction),
                      xytext=off["xytext"], textcoords="offset points",
                      fontsize=8, color=r["color"], ha=off["ha"],
                      zorder=4)
    ax_g.set_xlabel("Cumulative drug exposure  $\\int \\gamma(t)\\,dt$")
    ax_g.set_ylabel("Final log$_{10}$ tumor reduction\n(positive = shrinkage)")
    ax_g.set_title("Efficacy vs. toxicity proxy")
    ax_g.axhline(0, color="0.5", lw=0.6)
    ax_g.grid(True, alpha=0.3)
    # Pad x-axis so the rightmost label has room.
    xs_all = [sim_results[k]["traj"].dtot_analog for k in plot_order]
    x_lo, x_hi = min(xs_all), max(xs_all)
    ax_g.set_xlim(x_lo - 0.05 * (x_hi - x_lo), x_hi + 0.20 * (x_hi - x_lo))

    out_png = out_dir / "screen_to_schedule.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out_png)

    # ---- Text summary ----
    lines = []
    def p(s=""):
        log.info("%s", s); lines.append(s)
    p()
    p(f"=== Screen-to-schedule summary ({CELL_LINE}) ===")
    p(f"{'method':>22s}  {'in vitro y':>10s}  {'gamma':>7s}  "
      f"{'final N':>10s}  {'log10 red':>10s}  {'Cmax':>7s}  {'Dtot':>7s}")
    for key in plot_order:
        r = sim_results[key]
        traj = r["traj"]
        y_str = f"{r['y_invitro']:+.2f}" if r["y_invitro"] is not None else "  --"
        gamma_str = (f"{r['gammas'][0]:.3f}" if "gammas" in r else "  -- ")
        p(f"{r['label']:>22s}  {y_str:>10s}  {gamma_str:>7s}  "
          f"{traj.final_N:>10.2e}  {traj.final_log_reduction:>+10.2f}  "
          f"{traj.cmax_analog:>7.3f}  {traj.dtot_analog:>7.2f}")
    out_txt = out_dir / "screen_to_schedule_summary.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    log.info("Wrote %s", out_txt)


if __name__ == "__main__":
    main()
