"""Compute the numbers that appear in Table 1 + the §3.1 Results paragraph.

Reads `results/bo_multi_summary.parquet` and `bo_multi_summary_perseed.parquet`
(post-merge with Tanimoto). Prints a LaTeX-ready snippet for the table and the
inline numbers for the Results paragraph.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PERSEED = ROOT / "results" / "bo_multi_summary_perseed.parquet"

METHOD_ORDER = [
    "random",
    "hamming+zero",
    "act_hamming+zero",
    "tanimoto+zero",
    "ours+zero",
]
METHOD_LATEX = {
    "random":           "Random",
    "hamming+zero":     "Hamming",
    "act_hamming+zero": "Activity-Hamming",
    "tanimoto+zero":    "Tanimoto",
    "ours+zero":        r"\textbf{Heimdall}",
}


def main() -> None:
    df = pd.read_parquet(PERSEED)
    methods_present = df["method"].unique().tolist()
    print(f"methods present: {methods_present}")
    print(f"cells: {df['cell_line'].nunique()}, seeds: {df['seed'].nunique()}")

    # Per-method aggregate
    print("\n=== per-method final regret over 60×10=600 trajectories ===")
    print(f"{'method':>20s}  {'mean':>7s}  {'sd':>7s}  {'median':>7s}  {'IQR':>16s}  {'cells_won':>10s}")
    cell_means = (df.groupby(["cell_line", "method"], observed=True)["final_regret"]
                    .mean().unstack("method"))
    winners = cell_means.idxmin(axis=1).value_counts()
    for m in METHOD_ORDER:
        if m not in methods_present:
            continue
        v = df[df["method"] == m]["final_regret"]
        mean, sd = v.mean(), v.std()
        med = np.median(v)
        q1, q3 = np.percentile(v, [25, 75])
        wins = int(winners.get(m, 0))
        print(f"{m:>20s}  {mean:>7.2f}  {sd:>7.2f}  {med:>7.2f}  "
              f"[{q1:>5.1f}, {q3:>5.1f}]  {wins:>4d}/{cell_means.shape[0]}")

    # Paired tests vs ours
    from scipy.stats import wilcoxon
    print("\n=== paired tests vs Ours (per-(cell,seed) pairs) ===")
    pivot = df.pivot_table(index=["cell_line", "seed"], columns="method",
                           values="final_regret")
    ours_col = "ours+zero"
    if ours_col not in pivot.columns:
        print("Ours not present yet")
        return
    for baseline in METHOD_ORDER:
        if baseline == ours_col or baseline not in pivot.columns:
            continue
        a = pivot[baseline].to_numpy()
        b = pivot[ours_col].to_numpy()
        m_ok = np.isfinite(a) & np.isfinite(b)
        diff = b[m_ok] - a[m_ok]                   # ours - baseline; <0 means ours wins
        # Paired Wilcoxon (skip ties to avoid zero-difference issue)
        nz = diff[diff != 0.0]
        try:
            stat = wilcoxon(nz, alternative="less", zero_method="zsplit")
            p = stat.pvalue
        except Exception:
            p = float("nan")
        # Paired-bootstrap 95% CI on mean(ours - baseline)
        rng = np.random.default_rng(0)
        boot = rng.choice(diff, size=(2000, diff.size), replace=True).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        # Win/Tie/Loss for ours vs baseline
        w = int((diff < 0).sum())
        t = int((diff == 0).sum())
        l = int((diff > 0).sum())
        print(f"  vs {baseline:<20s}  Wilcoxon p={p:.2e}  "
              f"mean_diff_CI=[{lo:+.1f}, {hi:+.1f}]  W/T/L={w}/{t}/{l}")

    # LaTeX table snippet
    print("\n=== LaTeX table 1 body ===")
    for m in METHOD_ORDER:
        if m not in methods_present:
            continue
        v = df[df["method"] == m]["final_regret"]
        mean, sd = v.mean(), v.std()
        med = np.median(v)
        q1, q3 = np.percentile(v, [25, 75])
        wins = int(winners.get(m, 0))
        bf_open  = "$\\mathbf{" if m == ours_col else "$"
        bf_close = "}$"        if m == ours_col else "$"
        bf_open_med = "$\\mathbf{" if m == ours_col else "$"
        print(f"{METHOD_LATEX[m]:<22s} & "
              f"{bf_open}{mean:.1f}{bf_close} & "
              f"{bf_open}{sd:.1f}{bf_close} & "
              f"{bf_open_med}{med:.1f}\\;[{q1:.1f},\\,{q3:.1f}]{bf_close} & "
              f"{bf_open}{wins}/{cell_means.shape[0]}{bf_close} \\\\")


if __name__ == "__main__":
    main()
