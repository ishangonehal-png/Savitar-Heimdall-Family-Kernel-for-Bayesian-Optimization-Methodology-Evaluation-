"""Synthetic higher-order combo BO benchmark.

Goal: study how the *order* of true biological interaction interacts with the
*order* of the combo kernel, controlling everything else.

Generative model
----------------
We sample a synthetic universe:
    D drugs, each with a 4-parameter Hill curve fingerprint e_i.
For an arity-k combo c = (drug indices i_1..i_k, log doses d_1..d_k), the
ground-truth response is

    y(c) = Bliss(c)  +  g_intr(c)  +  noise

with
    Bliss(c)    = 100 * prod_l clip(hill(d_l; e_{i_l}) / 100, 0, 1)
    g_intr(c)   = Σ_{m=2}^{m_true}  Σ_{S ⊂ combo, |S|=m}  λ_m * τ_S * Π_{l∈S} (1 - s_l)

The τ_S are random scalars in [-1, 1] drawn at simulator construction (so the
ground truth is reproducible per seed). λ_m controls the magnitude of order-m
synergy/antagonism.

This is a *Bliss-with-higher-order-residual* model. It's intentionally aligned
with the structural form our kernel can express — that's the *only* fair test
of "does the kernel benefit from being told higher-order signal exists."

A model with `interaction_order=2` has access to the order-2 part of g_intr but
NOT to order-3 or higher (the GP residual must absorb them as noise). A model
with `interaction_order = m_true` can in principle fit the whole signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class SyntheticUniverse:
    """A reproducible synthetic ALMANAC-like dataset."""
    fingerprints_df: pd.DataFrame   # columns mirror hill_fits.parquet (e0, emax, log_ec50, slope, ...)
    cell_line: str                  # always "synthetic"
    interaction_tau: dict[tuple[int, ...], float]  # τ_S for each subset S of drugs
    interaction_lambda: dict[int, float]           # λ_m per order
    arity: int                                     # k
    rng: np.random.Generator


def _hill_np(log_d: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Numpy Hill: log_d (...,), e (..., 4). Returns broadcast shape."""
    e0, emax, log_ec50, slope = e[..., 0], e[..., 1], e[..., 2], e[..., 3]
    exp = (log_ec50 - log_d) * slope
    exp = np.clip(exp, -10.0, 10.0)
    return e0 + (emax - e0) / (1.0 + np.power(10.0, exp))


def make_universe(
    n_drugs: int = 30,
    arity: int = 3,
    *,
    interaction_max_order: int = 3,
    interaction_lambdas: Optional[dict[int, float]] = None,
    seed: int = 0,
) -> SyntheticUniverse:
    """Generate a synthetic drug pool + ground-truth interaction structure.

    Args:
        n_drugs: pool size D.
        arity: combo size k. Combos sample exactly k distinct drugs.
        interaction_max_order: the highest interaction order m_true present
            in the ground truth. Must be in [2, arity].
        interaction_lambdas: per-order magnitude. Default
            {2: 30.0, 3: 18.0, 4: 9.0, 5: 5.0}, which gives reasonable
            response perturbations on the % growth scale.
        seed: RNG seed.

    Returns:
        SyntheticUniverse with all info needed to (a) build a kernel against
        and (b) evaluate ground-truth y(c) for any combo.
    """
    if interaction_max_order < 2 or interaction_max_order > arity:
        raise ValueError("Need 2 <= interaction_max_order <= arity")

    rng = np.random.default_rng(seed)

    # Hill fingerprints: realistic-ish ranges for cytotoxic drugs.
    e0 = rng.normal(100.0, 5.0, size=n_drugs)
    emax = rng.normal(20.0, 30.0, size=n_drugs).clip(-100.0, 110.0)
    log_ec50 = rng.uniform(-9.0, -4.0, size=n_drugs)
    slope = rng.uniform(0.5, 5.0, size=n_drugs)
    success = np.ones(n_drugs, dtype=bool)
    nsc_ids = np.arange(1_000_000, 1_000_000 + n_drugs, dtype=np.int64)

    fingerprints_df = pd.DataFrame({
        "nsc": nsc_ids,
        "cell_line": "synthetic",
        "e0": e0.astype(np.float32),
        "emax": emax.astype(np.float32),
        "log_ec50": log_ec50.astype(np.float32),
        "slope": slope.astype(np.float32),
        "success": success,
        "r2": 1.0,
        "n_points": 7,
        "message": "synthetic",
    })

    # Interaction tensor: τ_S for every subset S of size m, m in [2, m_true].
    if interaction_lambdas is None:
        interaction_lambdas = {2: 30.0, 3: 18.0, 4: 9.0, 5: 5.0}
    interaction_tau: dict[tuple[int, ...], float] = {}
    for m in range(2, interaction_max_order + 1):
        for S in combinations(range(n_drugs), m):
            interaction_tau[S] = float(rng.uniform(-1.0, 1.0))

    return SyntheticUniverse(
        fingerprints_df=fingerprints_df,
        cell_line="synthetic",
        interaction_tau=interaction_tau,
        interaction_lambda={int(k): float(v) for k, v in interaction_lambdas.items()},
        arity=arity,
        rng=rng,
    )


def evaluate_combo(univ: SyntheticUniverse,
                   drug_indices: np.ndarray,
                   log_doses: np.ndarray,
                   *, with_noise: bool = False, noise_sd: float = 5.0,
                   eval_rng: Optional[np.random.Generator] = None,
                   ) -> np.ndarray:
    """Evaluate the ground-truth response for an array of combos.

    Args:
        univ: a SyntheticUniverse.
        drug_indices: (N, k) int array of drug indices in [0, n_drugs).
        log_doses:    (N, k) float array of log10 doses.
        with_noise:   if True, add Gaussian noise of sd=noise_sd.
        eval_rng:     RNG for the noise (if any).

    Returns:
        (N,) float array of ground-truth y values (in % growth).
    """
    drug_indices = np.asarray(drug_indices, dtype=np.int64)
    log_doses = np.asarray(log_doses, dtype=np.float64)
    if drug_indices.shape != log_doses.shape:
        raise ValueError("drug_indices and log_doses must have the same shape")
    N, k = drug_indices.shape
    if k != univ.arity:
        raise ValueError(f"arity mismatch: {k} vs {univ.arity}")

    e_full = univ.fingerprints_df[["e0", "emax", "log_ec50", "slope"]].to_numpy(dtype=np.float64)
    e_pick = e_full[drug_indices]                          # (N, k, 4)
    p = _hill_np(log_doses, e_pick)                        # (N, k)
    s = np.clip(p / 100.0, 0.0, 1.0)                       # survival
    activity = 1.0 - s                                     # in [0, 1]

    bliss = 100.0 * np.prod(s, axis=1)                     # (N,)

    g = np.zeros(N, dtype=np.float64)
    # Sum over interaction orders present in the ground truth.
    orders = sorted({m for m in univ.interaction_lambda if m <= k})
    for m in orders:
        lam = univ.interaction_lambda[m]
        if lam == 0.0 or m < 2 or m > k:
            continue
        # For each m-subset of the k positions in this combo
        for pos_S in combinations(range(k), m):
            # Sort drug indices to match how τ_S is keyed
            S_drugs = drug_indices[:, pos_S]               # (N, m)
            # Take τ_S for sorted-drugs key
            sorted_S = np.sort(S_drugs, axis=1)
            tau_vals = np.empty(N, dtype=np.float64)
            for i in range(N):
                key = tuple(int(x) for x in sorted_S[i])
                tau_vals[i] = univ.interaction_tau.get(key, 0.0)
            # Activity product across the m positions
            act_prod = np.prod(activity[:, pos_S], axis=1) # (N,)
            g += lam * tau_vals * act_prod

    y = bliss + g
    if with_noise:
        rng = eval_rng or univ.rng
        y = y + rng.normal(0.0, noise_sd, size=N)
    return y.astype(np.float32)


def sample_pool(univ: SyntheticUniverse,
                *, n_per_drugcombo: int = 8,
                n_drugcombos: int = 200,
                seed: int = 0,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a candidate pool by sampling drug-combinations and dose-grids.

    Each drug subset gets a small random dose grid evaluated.

    Returns:
        drug_indices: (N, k) int array of drug indices for every pool point
        log_doses:    (N, k) float array of log doses
        y:            (N,) noiseless ground-truth response
    """
    rng = np.random.default_rng(seed)
    D = len(univ.fingerprints_df)
    k = univ.arity
    if n_drugcombos > 0:
        # Sample distinct drug subsets without replacement (order doesn't matter)
        all_subsets = list(combinations(range(D), k))
        if n_drugcombos > len(all_subsets):
            n_drugcombos = len(all_subsets)
        chosen = rng.choice(len(all_subsets), size=n_drugcombos, replace=False)
        chosen_subsets = [all_subsets[i] for i in chosen]
    else:
        chosen_subsets = list(combinations(range(D), k))

    drug_idx_list, log_dose_list = [], []
    for subset in chosen_subsets:
        # Each combo uses a random dose grid (n_per_drugcombo points).
        for _ in range(n_per_drugcombo):
            doses = rng.uniform(-9.0, -4.0, size=k)
            drug_idx_list.append(np.array(subset, dtype=np.int64))
            log_dose_list.append(doses.astype(np.float64))
    drug_indices = np.stack(drug_idx_list, axis=0)
    log_doses = np.stack(log_dose_list, axis=0)
    y = evaluate_combo(univ, drug_indices, log_doses, with_noise=False)
    return drug_indices, log_doses, y
