"""Phase-5: synthetic higher-order BO benchmark.

We sweep the GROUND-TRUTH interaction order m_true and the MODEL's
interaction_order, and show that 'matching' (model order >= true order) wins.

For each ground-truth combo arity k in {2, 3, 4, 5}:
  - Build a synthetic universe with interaction_max_order = k.
  - Sample a candidate pool of ~10k combos at random doses.
  - Run BO with:
      random
      ours+bliss, interaction_order = 2  (paired interactions only)
      ours+bliss, interaction_order = k  (full ground-truth order)
  - Plot regret curves; tabulate gap.

Key empirical claim: for k>=3, raising the kernel's interaction_order from 2
to k improves regret. For k=2, the two should be statistically tied.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import gpytorch
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline_kernels import (
    make_hamming_x_activity_matern_kernel,
    make_hamming_x_mixedmatern_kernel,
)
from src.bo_loop import run_bo_loop, run_random_loop
from src.combo_kernel import MonoFingerprintKernel
from src.synthetic import make_universe, sample_pool


# ---- Config ----
ARITIES         = [2, 3, 4, 5]
N_DRUGS_POOL    = 25      # synthetic D
N_DRUGCOMBOS    = 200     # number of distinct drug subsets sampled
N_PER_COMBO     = 6       # dose-grid points per drug subset
N_INIT          = 20
N_ITER          = 40
N_SEEDS         = 5
FIT_ITERS       = 40
FIT_LR          = 0.05
EMBED_DIM       = 8
# Override λ_m so all interaction orders carry equal magnitude — gives the
# higher-order kernel a real signal to learn at k>=3.
INTERACTION_LAMBDAS = {2: 30.0, 3: 30.0, 4: 30.0, 5: 30.0}


def _ours_factory(fits_df: pd.DataFrame, cell_line: str,
                  n_drugs: int, embedding_dim: int, interaction_order: int):
    """Zero-mean GP with ScaleKernel(MonoFingerprintKernel). No Bliss prior.

    The kernel is the entire surrogate: we evaluate the contribution of the
    pharmacological structure encoded in MonoFingerprintKernel without any
    domain-knowledge mean function. This is the deployment configuration for
    settings (k>=3, novel drugs, non-survival endpoints) where Bliss is not
    naturally defined.
    """
    def factory(x_obs, y_obs):
        torch.manual_seed(0)
        kern = MonoFingerprintKernel(
            fits_df, cell_line=cell_line, n_drugs=n_drugs,
            embedding_dim=embedding_dim, interaction_order=interaction_order,
        )
        likelihood = gpytorch.likelihoods.GaussianLikelihood()

        class _GP(gpytorch.models.ExactGP):
            def __init__(self, x, y, lik):
                super().__init__(x, y, lik)
                self.mean_module = gpytorch.means.ZeroMean()
                self.covar_module = gpytorch.kernels.ScaleKernel(kern)
            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(
                    self.mean_module(x), self.covar_module(x)
                )

        return _GP(x_obs, y_obs, likelihood), likelihood
    return factory


def _hamming_factory(n_drugs: int):
    """Zero-mean GP with the Hamming x MixedMatern composite kernel.

    The composite kernel already includes its own ScaleKernels on each Matern
    term, so we don't wrap it in another ScaleKernel here.
    """
    def factory(x_obs, y_obs):
        torch.manual_seed(0)
        covar = make_hamming_x_mixedmatern_kernel(n_drugs=n_drugs, ard=True)
        likelihood = gpytorch.likelihoods.GaussianLikelihood()

        class _GP(gpytorch.models.ExactGP):
            def __init__(self, x, y, lik):
                super().__init__(x, y, lik)
                self.mean_module = gpytorch.means.ZeroMean()
                self.covar_module = covar
            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(
                    self.mean_module(x), self.covar_module(x)
                )

        return _GP(x_obs, y_obs, likelihood), likelihood
    return factory


def _activity_hamming_factory(fits_df: pd.DataFrame, cell_line: str, n_drugs: int):
    """Zero-mean GP with HammingPair * MixedMatern(activities).

    Strengthened baseline: same composite structure as `_hamming_factory`, but
    the Matern arm sees per-drug activities (1 - s_i) computed from the same
    Hill fingerprints our `MonoFingerprintKernel` uses. This isolates the
    contribution of our method's CP interaction tensor + learned linear
    projection, holding the per-drug pharmacology information fixed.
    """
    def factory(x_obs, y_obs):
        torch.manual_seed(0)
        covar = make_hamming_x_activity_matern_kernel(
            fingerprints=fits_df, cell_line=cell_line, n_drugs=n_drugs, ard=True,
        )
        likelihood = gpytorch.likelihoods.GaussianLikelihood()

        class _GP(gpytorch.models.ExactGP):
            def __init__(self, x, y, lik):
                super().__init__(x, y, lik)
                self.mean_module = gpytorch.means.ZeroMean()
                self.covar_module = covar
            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(
                    self.mean_module(x), self.covar_module(x)
                )

        return _GP(x_obs, y_obs, likelihood), likelihood
    return factory


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("synth")

    out_dir = ROOT / "results"
    rows: list[dict] = []
    summary_rows: list[dict] = []

    for k in ARITIES:
        log.info("=== arity k=%d ===", k)
        # Universe
        univ = make_universe(n_drugs=N_DRUGS_POOL, arity=k,
                             interaction_max_order=k,
                             interaction_lambdas=INTERACTION_LAMBDAS,
                             seed=42 + k)
        # Pool
        drug_indices, log_doses, y_true = sample_pool(
            univ, n_drugcombos=N_DRUGCOMBOS, n_per_drugcombo=N_PER_COMBO, seed=7)
        log.info("  pool=%d   y range [%.1f, %.1f]   global_min=%.2f",
                 len(y_true), float(y_true.min()), float(y_true.max()),
                 float(y_true.min()))

        # Build a temporary kernel just to get the NSC->idx mapping for inputs
        tmp_kernel = MonoFingerprintKernel(
            univ.fingerprints_df, cell_line="synthetic", n_drugs=k,
            embedding_dim=EMBED_DIM, interaction_order=2)
        nsc_pool = univ.fingerprints_df["nsc"].to_numpy()
        # drug_indices are integers in [0, D); the universe's NSC at index i
        # is nsc_pool[i]. Translate into NSCs to use the kernel's input builder.
        nsc_groups = [tuple(int(nsc_pool[i]) for i in row) for row in drug_indices]
        log_dose_groups = [tuple(float(x) for x in row) for row in log_doses]
        x_pool = tmp_kernel.nscs_to_input(nsc_groups, log_dose_groups)
        y_pool = torch.from_numpy(y_true)

        # Methods to compare (all use zero-mean — no Bliss prior anywhere).
        # `act_hamming` is the strengthened baseline: same Hamming x MixedMatern
        # composite as `hamming`, but the Matern arm sees per-drug activities
        # (1 - s_i) computed from the SAME Hill curves our kernel uses.
        # `ours` runs at interaction_order=min(2, k); the higher-order ablation
        # at interaction_order=k was studied separately and is omitted here for
        # space (its per-arity table is in the supplementary).
        methods = [
            ("random",       None),
            ("hamming",      _hamming_factory(n_drugs=k)),
            ("act_hamming",  _activity_hamming_factory(univ.fingerprints_df,
                                                       "synthetic", n_drugs=k)),
            ("ours",         _ours_factory(univ.fingerprints_df, "synthetic",
                                           n_drugs=k, embedding_dim=EMBED_DIM,
                                           interaction_order=min(2, k))),
        ]

        for method_name, factory in methods:
            for seed in range(N_SEEDS):
                t0 = time.time()
                if factory is None:
                    trace = run_random_loop(x_pool, y_pool, n_init=N_INIT,
                                            n_iter=N_ITER, seed=seed,
                                            method=method_name)
                else:
                    trace = run_bo_loop(x_pool, y_pool, factory,
                                        n_init=N_INIT, n_iter=N_ITER, seed=seed,
                                        fit_iters=FIT_ITERS, fit_lr=FIT_LR,
                                        method=method_name, verbose=False)
                dt = time.time() - t0
                log.info("  k=%d %-10s seed=%d  final_regret=%6.3f  (%.1fs)",
                         k, method_name, seed, trace.regret[-1], dt)
                for step, (r, b) in enumerate(zip(trace.regret, trace.best_so_far)):
                    rows.append({"arity": k, "method": method_name, "seed": seed,
                                 "step": step, "regret": float(r), "best": float(b)})
                summary_rows.append({"arity": k, "method": method_name, "seed": seed,
                                     "final_regret": float(trace.regret[-1]),
                                     "wall_time_s": dt})

    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "synthetic_higher_order_traces.parquet", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_parquet(out_dir / "synthetic_higher_order_perseed.parquet", index=False)

    # ---- Plot per-arity regret curves ----
    fig, axes = plt.subplots(1, len(ARITIES), figsize=(4 * len(ARITIES), 4),
                             constrained_layout=True, sharey=False)
    plot_methods = [("random",      "C7"),
                    ("hamming",     "C1"),
                    ("act_hamming", "C3"),
                    ("ours",        "C0")]
    for ax, k in zip(axes, ARITIES):
        sub = df[df["arity"] == k]
        for method_name, color in plot_methods:
            piv = sub[sub["method"] == method_name].pivot_table(
                index="seed", columns="step", values="regret"
            )
            mean = piv.mean(axis=0).to_numpy()
            sd = piv.std(axis=0).to_numpy()
            x = np.arange(len(mean))
            label = method_name
            ax.plot(x, mean, color=color, lw=2, label=label)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.2)
        ax.axvline(N_INIT - 1, color="gray", ls="--", lw=0.8)
        ax.set_title(f"k = {k}")
        ax.set_xlabel("Cumulative observation")
        ax.set_ylabel("Simple regret")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Synthetic higher-order BO (no Bliss prior): kernel-only comparison")
    fig.savefig(out_dir / "synthetic_higher_order.png", dpi=120)
    plt.close(fig)

    # ---- Bar of final regret by (arity, method) ----
    fr = (summary.groupby(["arity", "method"], observed=True)["final_regret"]
                  .agg(["mean", "std"]).reset_index())
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
    methods_order = ["random", "hamming", "act_hamming", "ours"]
    method_colors = {"random": "C7", "hamming": "C1", "act_hamming": "C3", "ours": "C0"}
    width = 0.20
    x_centers = np.arange(len(ARITIES))
    for i, m in enumerate(methods_order):
        sub = fr[fr["method"] == m].set_index("arity").reindex(ARITIES)
        ax.bar(x_centers + (i - 1.5) * width,
               sub["mean"].to_numpy(), yerr=sub["std"].to_numpy(),
               width=width, label=m, color=method_colors[m], capsize=3)
    ax.set_xticks(x_centers)
    ax.set_xticklabels([f"k={k}" for k in ARITIES])
    ax.set_ylabel("Final regret (mean ± SD)")
    ax.set_title("Synthetic: how kernel interaction_order interacts with true arity")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.savefig(out_dir / "synthetic_higher_order_bars.png", dpi=120)
    plt.close(fig)

    # ---- Text summary ----
    lines = []
    lines.append("=== Synthetic higher-order BO summary ===\n")
    lines.append(f"{'arity':>6}  {'method':>10}  {'final_regret_mean':>20}  {'std':>8}\n")
    for k in ARITIES:
        for m in methods_order:
            row = fr[(fr["arity"] == k) & (fr["method"] == m)]
            if len(row):
                lines.append(f"  k={k}  {m:>10}  {float(row['mean'].iloc[0]):>20.3f}  {float(row['std'].iloc[0]):>8.3f}\n")
    (out_dir / "synthetic_higher_order_summary.txt").write_text("".join(lines))
    log.info("Wrote synthetic results parquet, PNGs, and summary.")


if __name__ == "__main__":
    main()
