"""Helpers for setting up an offline ALMANAC BO experiment on one cell line.

Provides:
  - `make_combo_pool(combo_df, cell_line, kernel)`:
        Build the candidate pool (x_pool, y_pool, dose-pair table) for a given
        cell line. Replicates are averaged to give a deterministic objective.

  - `make_factory(kernel_kind, mean_kind, ...)`:
        Returns a `model_factory` (BO-loop interface) for any combination of
            kernel_kind in {"ours", "hamming"}
            mean_kind   in {"bliss", "zero"}
        This drives the 4-cell ablation table (random + 4 GP variants).

  - `make_our_factory(...)`:
        Convenience alias = make_factory("ours", "bliss", ...).
"""

from __future__ import annotations

from typing import Literal, Tuple

import gpytorch
import numpy as np
import pandas as pd
import torch

from src.baseline_kernels import (
    make_hamming_x_activity_matern_kernel,
    make_hamming_x_mixedmatern_kernel,
    make_tanimoto_x_mixedmatern_kernel,
    make_target_jaccard_x_mixedmatern_kernel,
    make_gip_x_mixedmatern_kernel,
)
from src.combo_kernel import MonoFingerprintKernel, MonoFingerprintKernelNoM
from src.mean_function import HillBlissMean
from src.morgan_fingerprints import (
    build_fingerprint_tensor,
    load_morgan_fingerprints,
)


# ---------- Pool builder ----------
def make_combo_pool(
    combo_df: pd.DataFrame,
    cell_line: str,
    kernel: MonoFingerprintKernel,
) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    """Build (x_pool, y_pool, table) for one cell line.

    Args:
        combo_df: DataFrame from data_loader.load_almanac().combinations.
        cell_line: cell line name.
        kernel: a MonoFingerprintKernel for the same cell line. Used only to
            (a) get the NSC pool, and (b) translate NSCs into compact indices.

    Returns:
        x_pool: (N, 2k) float32 tensor — kernel/mean-ready inputs.
        y_pool: (N,)   float32 tensor — replicate-averaged percent_growth.
        table:  DataFrame with the (nsc1, nsc2, log_d1, log_d2, y_mean,
                n_replicates) rows in the same order as the tensors. Useful
                for plotting / inspection.
    """
    pool = set(int(n) for n in kernel.nsc_pool.tolist())
    sub = combo_df[combo_df["cell_line"] == cell_line].copy()
    sub = sub[sub["nsc1"].isin(pool) & sub["nsc2"].isin(pool)]
    sub = sub.dropna(subset=["percent_growth", "conc1_M", "conc2_M"])

    # Normalize NSC ordering so that (i,j) and (j,i) collapse to one row.
    a = np.minimum(sub["nsc1"].to_numpy(), sub["nsc2"].to_numpy())
    b = np.maximum(sub["nsc1"].to_numpy(), sub["nsc2"].to_numpy())
    swap = sub["nsc1"].to_numpy() > sub["nsc2"].to_numpy()
    c1 = np.where(swap, sub["conc2_M"].to_numpy(), sub["conc1_M"].to_numpy())
    c2 = np.where(swap, sub["conc1_M"].to_numpy(), sub["conc2_M"].to_numpy())
    sub = sub.assign(_n1=a, _n2=b, _c1=c1, _c2=c2)

    grouped = sub.groupby(["_n1", "_n2", "_c1", "_c2"], observed=True, as_index=False).agg(
        y_mean=("percent_growth", "mean"),
        n_replicates=("percent_growth", "count"),
    )

    nsc_pairs = list(zip(grouped["_n1"].astype(int).tolist(),
                         grouped["_n2"].astype(int).tolist()))
    log_doses = list(zip(np.log10(grouped["_c1"].to_numpy(dtype=np.float64)).tolist(),
                         np.log10(grouped["_c2"].to_numpy(dtype=np.float64)).tolist()))
    x_pool = kernel.nscs_to_input(nsc_pairs, log_doses)
    y_pool = torch.from_numpy(grouped["y_mean"].to_numpy(dtype=np.float32))

    table = grouped.rename(columns={"_n1": "nsc1", "_n2": "nsc2",
                                    "_c1": "conc1_M", "_c2": "conc2_M"})
    table["log_d1"] = np.log10(table["conc1_M"])
    table["log_d2"] = np.log10(table["conc2_M"])
    return x_pool, y_pool, table.reset_index(drop=True)


# ---------- GP class shared by all factories ----------
class _ALMANACGP(gpytorch.models.ExactGP):
    """ExactGP with a configurable mean + a configurable PRE-WRAPPED covar kernel.

    Notes:
      - The caller is responsible for wrapping the base kernel in `ScaleKernel`
        (or supplying one that already has a learnable scale, like the Hamming
        baseline whose dose Matern carries the scale).
      - Mean module can be `gpytorch.means.ZeroMean()` for the no-prior ablation
        or `HillBlissMean(...)` for the Bliss prior.
    """

    def __init__(self, train_x, train_y, likelihood, mean_module, covar_module):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = mean_module
        self.covar_module = covar_module

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x),
            self.covar_module(x),
        )


# ---------- Configurable factory ----------
KernelKind = Literal["ours", "hamming", "activity_hamming", "tanimoto", "target_jaccard", "gip", "ours_no_m"]
MeanKind = Literal["bliss", "zero"]


# Module-level cache for the Morgan fingerprint table (NSC -> uint8 array).
# Loaded on first request so that experiments not using Tanimoto don't pay
# the SDF parse cost.
_MORGAN_CACHE: dict = {"loaded": False, "fps": None, "n_bits": 2048, "radius": 2}


def _get_morgan_fp_table(*, sdf_path: str | None = None,
                         radius: int = 2, n_bits: int = 2048) -> dict:
    """Return the cached {NSC -> binary-fp ndarray} table, loading on first call."""
    global _MORGAN_CACHE
    if (not _MORGAN_CACHE["loaded"]
            or _MORGAN_CACHE["radius"] != radius
            or _MORGAN_CACHE["n_bits"] != n_bits):
        from pathlib import Path as _P
        if sdf_path is None:
            # Default location: repo root / ComboCompoundSet.sdf
            sdf_path = str(_P(__file__).resolve().parents[1] / "ComboCompoundSet.sdf")
        _MORGAN_CACHE["fps"] = load_morgan_fingerprints(sdf_path,
                                                        radius=radius,
                                                        n_bits=n_bits)
        _MORGAN_CACHE["radius"] = radius
        _MORGAN_CACHE["n_bits"] = n_bits
        _MORGAN_CACHE["loaded"] = True
    return _MORGAN_CACHE["fps"]


def _cell_line_fp_tensor(fingerprints: pd.DataFrame, cell_line: str,
                         *, n_bits: int = 2048) -> torch.Tensor:
    """Build the (D, B) Morgan-fingerprint tensor in the same NSC ordering used
    by `ActivityMaternKernel` / `MonoFingerprintKernel` for this cell line.
    """
    cl = fingerprints[fingerprints["cell_line"] == cell_line]
    cl = cl[cl["success"]]
    cl = cl.dropna(subset=["e0", "emax", "log_ec50", "slope"])
    if len(cl) == 0:
        raise ValueError(f"No successful fits for cell_line={cell_line!r}")
    nsc_pool = cl.sort_values("nsc")["nsc"].astype(int).tolist()
    fp_table = _get_morgan_fp_table(n_bits=n_bits)
    return build_fingerprint_tensor(nsc_pool, fp_table, n_bits=n_bits)


def make_factory(
    kernel_kind: KernelKind,
    mean_kind: MeanKind,
    fingerprints: pd.DataFrame,
    cell_line: str,
    *,
    n_drugs: int = 2,
    embedding_dim: int = 8,
    interaction_order: int = 2,
    init_scale: float = 0.1,
    ard_doses: bool = True,
    target_fingerprints: torch.Tensor | None = None,
    morgan_fingerprints: torch.Tensor | None = None,
):
    """Build a model_factory(x_obs, y_obs) -> (model, likelihood).

    Args:
        kernel_kind: "ours" -> ScaleKernel(MonoFingerprintKernel)
                     "ours_no_m" -> ScaleKernel(MonoFingerprintKernelNoM)  (M = identity)
                     "hamming" -> HammingPair * MixedMatern(doses)
                     "activity_hamming" -> HammingPair * MixedMatern(activities)
                     "tanimoto" -> TanimotoPair * MixedMatern(doses)
        mean_kind:   "bliss" -> HillBlissMean
                     "zero"  -> gpytorch.means.ZeroMean
        Other args are passed through to the underlying constructors.
    """

    def factory(x_obs, y_obs):
        # Deterministic param init across BO iterations.
        torch.manual_seed(0)

        if kernel_kind == "ours":
            base = MonoFingerprintKernel(
                fingerprints, cell_line=cell_line, n_drugs=n_drugs,
                embedding_dim=embedding_dim, interaction_order=interaction_order,
                init_scale=init_scale,
            )
            covar = gpytorch.kernels.ScaleKernel(base)
        elif kernel_kind == "ours_no_m":
            # M-ablation: identity M, embedding_dim forced to 4 (raw Hill dim).
            # Tests whether the LEARNABLE projection M from Hill params -> embedding
            # is doing useful work, vs. just the (1 - s_i) gate + CP interaction.
            base = MonoFingerprintKernelNoM(
                fingerprints, cell_line=cell_line, n_drugs=n_drugs,
                interaction_order=interaction_order,
                init_scale=init_scale,
            )
            covar = gpytorch.kernels.ScaleKernel(base)
        elif kernel_kind == "hamming":
            # The HammingPair * MixedMatern composite already includes ScaleKernels
            # on each Matern term, so it carries its own learnable scale.
            covar = make_hamming_x_mixedmatern_kernel(n_drugs=n_drugs, ard=ard_doses)
        elif kernel_kind == "activity_hamming":
            # Strengthened baseline: same Hamming × MixedMatern composite, but
            # the Matern arm sees per-drug activities (1 - s_i) instead of raw
            # log doses. Uses the same Hill fingerprints as our kernel.
            covar = make_hamming_x_activity_matern_kernel(
                fingerprints=fingerprints, cell_line=cell_line,
                n_drugs=n_drugs, ard=ard_doses,
            )
        elif kernel_kind == "tanimoto":
            # Chemistry-aware baseline: TanimotoPair × MixedMatern(doses).
            # Uses Morgan ECFP4 fingerprints OR-aggregated per combo. By
            # default we load NCI's bundled SDF (the ALMANAC chemistry path);
            # for non-ALMANAC datasets, callers pass `morgan_fingerprints`
            # directly as a (D, B) tensor in the Hill-pool drug ordering.
            if morgan_fingerprints is not None:
                fp_tensor = morgan_fingerprints
            else:
                fp_tensor = _cell_line_fp_tensor(fingerprints, cell_line)
            covar = make_tanimoto_x_mixedmatern_kernel(
                fingerprints=fp_tensor, n_drugs=n_drugs, ard=ard_doses,
            )
        elif kernel_kind == "target_jaccard":
            # Biology-aware baseline: TargetJaccardPair × MixedMatern(doses).
            # Uses curated drug -> yeast gene target sets from Cokol Supp
            # Table 1. Caller must pass `target_fingerprints` (D, G) binary
            # tensor whose row order matches the Hill-fingerprint pool.
            if target_fingerprints is None:
                raise ValueError(
                    "kernel_kind='target_jaccard' requires the "
                    "`target_fingerprints` kwarg: a (D, G) binary tensor."
                )
            covar = make_target_jaccard_x_mixedmatern_kernel(
                target_fingerprints=target_fingerprints,
                n_drugs=n_drugs, ard=ard_doses,
            )
        elif kernel_kind == "gip":
            # Published biology-aware baseline: GIPPair × MixedMatern(doses).
            # Reference: van Laarhoven et al. 2011 Bioinformatics, "Gaussian
            # interaction profile kernels for predicting drug-target
            # interaction." Uses RBF on binary drug-target interaction
            # profiles, with bandwidth normalized by mean profile norm.
            if target_fingerprints is None:
                raise ValueError(
                    "kernel_kind='gip' requires the `target_fingerprints` "
                    "kwarg: a (D, T) binary tensor of drug -> target profile."
                )
            covar = make_gip_x_mixedmatern_kernel(
                target_profiles=target_fingerprints,
                n_drugs=n_drugs, ard=ard_doses,
            )
        else:
            raise ValueError(f"unknown kernel_kind={kernel_kind!r}")

        if mean_kind == "bliss":
            mean = HillBlissMean(fingerprints, cell_line=cell_line, n_drugs=n_drugs)
        elif mean_kind == "zero":
            mean = gpytorch.means.ZeroMean()
        else:
            raise ValueError(f"unknown mean_kind={mean_kind!r}")

        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        model = _ALMANACGP(x_obs, y_obs, likelihood, mean, covar)
        return model, likelihood

    return factory


# Backward-compatible convenience.
def make_our_factory(
    fingerprints: pd.DataFrame,
    cell_line: str,
    *,
    n_drugs: int = 2,
    embedding_dim: int = 8,
    interaction_order: int = 2,
    init_scale: float = 0.1,
):
    """Alias = make_factory('ours', 'bliss', ...)."""
    return make_factory(
        "ours", "bliss", fingerprints, cell_line,
        n_drugs=n_drugs, embedding_dim=embedding_dim,
        interaction_order=interaction_order, init_scale=init_scale,
    )
