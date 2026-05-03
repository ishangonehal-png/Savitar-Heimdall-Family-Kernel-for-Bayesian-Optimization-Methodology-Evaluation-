"""Offline Bayesian Optimization loop over a finite pool of drug-combination points.

For ALMANAC: we treat each (drug pair, dose pair, cell line) row as a candidate
'arm'. The oracle returns the (replicate-averaged) percent_growth. BO's job is
to find combos with the LOWEST percent_growth (most growth-inhibiting) using
as few oracle queries as possible.

Standard pieces:
  - Initialization: N_init points chosen uniformly at random.
  - Surrogate: any GPyTorch model (passed as a factory).
  - Acquisition: Expected Improvement, oriented for minimization.
  - Selection: greedy (no batch), pick the unobserved combo with highest EI.
  - Stop: after n_iter additional queries.

Tracked metric: best-observed-so-far minus the global pool minimum (simple regret).

The baseline `run_random_loop` follows the same protocol but skips fitting and
draws the next index uniformly at random — used for a no-model floor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import gpytorch
import numpy as np
import torch


# A model factory turns (x_obs, y_obs) into (model, likelihood) ready for training.
ModelFactory = Callable[[torch.Tensor, torch.Tensor],
                        Tuple[gpytorch.models.ExactGP, gpytorch.likelihoods.Likelihood]]


@dataclass
class BOTrace:
    """Per-step state of one BO run."""
    regret: np.ndarray            # (n_init + n_iter,) simple regret over time
    best_so_far: np.ndarray       # (n_init + n_iter,) best observed y so far
    queries: np.ndarray           # (n_init + n_iter,) sequence of pool indices queried
    method: str                   # name for plotting
    seed: int


def _expected_improvement_min(mean: torch.Tensor, var: torch.Tensor, y_best: float,
                              eps: float = 1e-6) -> torch.Tensor:
    """EI for minimization: E[max(y_best - y_pred, 0)]."""
    sd = var.clamp_min(eps).sqrt()
    improvement = y_best - mean                      # positive when pred < best
    z = improvement / sd
    normal = torch.distributions.Normal(0.0, 1.0)
    ei = improvement * normal.cdf(z) + sd * normal.log_prob(z).exp()
    # Numerical guard: EI is non-negative analytically.
    return ei.clamp_min(0.0)


def _fit_gp(model: gpytorch.models.ExactGP,
            likelihood: gpytorch.likelihoods.Likelihood,
            x_obs: torch.Tensor, y_obs: torch.Tensor,
            n_iters: int, lr: float) -> None:
    """Fit GP hyperparameters by Adam on negative MLL."""
    model.train(); likelihood.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    for _ in range(n_iters):
        opt.zero_grad()
        loss = -mll(model(x_obs), y_obs)
        loss.backward()
        opt.step()


def _predict(model: gpytorch.models.ExactGP, likelihood: gpytorch.likelihoods.Likelihood,
             x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (mean, variance) at x."""
    model.eval(); likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        post = likelihood(model(x))
    return post.mean, post.variance


def run_bo_loop(
    x_pool: torch.Tensor,
    y_pool: torch.Tensor,
    model_factory: ModelFactory,
    *,
    n_init: int = 20,
    n_iter: int = 100,
    seed: int = 0,
    fit_iters: int = 80,
    fit_lr: float = 0.05,
    method: str = "GP",
    verbose: bool = False,
) -> BOTrace:
    """Run offline BO over a finite pool with GP surrogate + EI acquisition.

    Args:
        x_pool: (N, 2k) tensor of all candidate combo inputs.
        y_pool: (N,) tensor of oracle responses (replicate-averaged % growth).
        model_factory: callable (x_obs, y_obs) -> (model, likelihood).
            A fresh model is built and re-fit at every iteration. The factory
            is responsible for assembling the mean module and kernel.
        n_init: number of initial random observations.
        n_iter: number of BO acquisition steps after init.
        seed: RNG seed for init draws (and torch).
        fit_iters: Adam steps per refit. 80 is a fast-but-decent default.
        fit_lr: Adam learning rate.
        method: label, propagated into the trace.
        verbose: print per-step diagnostics.

    Returns:
        BOTrace with full regret/best-so-far arrays, length n_init + n_iter.
    """
    n_pool = x_pool.shape[0]
    if n_init + n_iter > n_pool:
        raise ValueError(f"n_init+n_iter={n_init+n_iter} > pool size {n_pool}")

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    global_min = float(y_pool.min().item())

    # Initial random observations
    init_perm = rng.permutation(n_pool)[:n_init]
    observed = list(init_perm.tolist())
    queried_order = list(observed)

    regret_hist: list[float] = []
    best_hist:   list[float] = []

    def _record():
        cur_best = float(y_pool[torch.tensor(observed)].min().item())
        best_hist.append(cur_best)
        regret_hist.append(cur_best - global_min)

    # Bookkeep the initial sample
    for _ in range(n_init):
        _record()
    # Note: the recorded values will be the same n_init times here (best after
    # all n_init points). For nicer plots we redo the running-best:
    y_obs0 = y_pool[torch.tensor(observed)]
    running_best_init = np.minimum.accumulate(y_obs0.numpy())
    best_hist = list(running_best_init.tolist())
    regret_hist = list((running_best_init - global_min).tolist())

    # BO loop
    for step in range(n_iter):
        idx = torch.tensor(observed, dtype=torch.long)
        x_obs = x_pool[idx]
        y_obs = y_pool[idx]
        y_best_obs = float(y_obs.min().item())

        # Build & fit a fresh model each iter (avoids stale hyperparam optima)
        model, likelihood = model_factory(x_obs, y_obs)
        _fit_gp(model, likelihood, x_obs, y_obs, n_iters=fit_iters, lr=fit_lr)

        # Score remaining pool
        mask = np.ones(n_pool, dtype=bool)
        mask[np.array(observed)] = False
        cand_idx = np.where(mask)[0]
        if len(cand_idx) == 0:
            break
        x_cand = x_pool[torch.tensor(cand_idx, dtype=torch.long)]

        mu, var = _predict(model, likelihood, x_cand)
        ei = _expected_improvement_min(mu, var, y_best_obs)
        next_local = int(torch.argmax(ei).item())
        next_global = int(cand_idx[next_local])

        observed.append(next_global)
        queried_order.append(next_global)
        _record()

        if verbose and ((step + 1) % max(1, n_iter // 10) == 0 or step == 0):
            print(f"    [{method}] step {step+1:>3d}/{n_iter}  "
                  f"|obs|={len(observed)}  best={best_hist[-1]:.2f}  "
                  f"regret={regret_hist[-1]:.3f}")

    return BOTrace(
        regret=np.asarray(regret_hist, dtype=np.float64),
        best_so_far=np.asarray(best_hist, dtype=np.float64),
        queries=np.asarray(queried_order, dtype=np.int64),
        method=method,
        seed=seed,
    )


def run_random_loop(
    x_pool: torch.Tensor,
    y_pool: torch.Tensor,
    *,
    n_init: int = 20,
    n_iter: int = 100,
    seed: int = 0,
    method: str = "Random",
) -> BOTrace:
    """Random-search baseline. Same protocol as run_bo_loop, no model."""
    n_pool = x_pool.shape[0]
    if n_init + n_iter > n_pool:
        raise ValueError(f"n_init+n_iter={n_init+n_iter} > pool size {n_pool}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_pool)[: n_init + n_iter]
    queried_order = perm.tolist()
    y_seq = y_pool[torch.tensor(queried_order, dtype=torch.long)].numpy()

    running_best = np.minimum.accumulate(y_seq)
    global_min = float(y_pool.min().item())
    regret = running_best - global_min

    return BOTrace(
        regret=regret.astype(np.float64),
        best_so_far=running_best.astype(np.float64),
        queries=np.asarray(queried_order, dtype=np.int64),
        method=method,
        seed=seed,
    )
