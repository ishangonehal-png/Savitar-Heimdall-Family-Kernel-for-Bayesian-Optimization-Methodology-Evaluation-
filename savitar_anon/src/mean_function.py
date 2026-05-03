"""Bliss-independence prior mean function from Hill-fitted monotherapy fingerprints.

For a k-drug combination evaluated at log10-doses (d_1, ..., d_k), the prior mean is

    μ(d_1, ..., d_k) = 100 · ∏_{i=1..k} clip(p_i(d_i) / 100, 0, 1)

where p_i(d) = Hill(d; e0_i, emax_i, log_ec50_i, slope_i) is drug i's monotherapy
percent-growth prediction at dose d on the chosen cell line.

The GP regresses the *deviation* from this prior — i.e., the higher-order interaction.
This is exactly the ALMANAC convention (their EXPECTEDGROWTH column is a similar
Bliss/HSA hybrid; SCORE = OBSERVED - EXPECTED). Here we use plain Bliss with
survival clipped to [0, 1] for numerical safety; the GP residual absorbs the
mismatch between Bliss and reality.

Survival clipping rationale:
    p_i can be negative (cytotoxic) or above 100 (mild stimulation). Mapping to
    survival s_i = p_i/100 and clipping to [0, 1] gives a well-behaved Bliss
    product. The clip biases the prior toward "no extra response below zero or
    above one" — the GP residual is free to learn deviations from that prior.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import gpytorch
import numpy as np
import pandas as pd
import torch


def hill_torch(log_d: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Vectorized 4-parameter Hill function in PyTorch.

    Args:
        log_d: tensor of any shape, log10 concentration in Molar.
        e:     tensor with last-dim = 4: (e0, emax, log_ec50, slope).
               Broadcasts against log_d.

    Returns:
        Hill prediction with the broadcast shape.
    """
    e0, emax, log_ec50, slope = e.unbind(-1)
    exp = (log_ec50 - log_d) * slope
    exp = exp.clamp(-10.0, 10.0)  # avoid 10^huge in float32
    return e0 + (emax - e0) / (1.0 + torch.pow(torch.tensor(10.0, dtype=exp.dtype, device=exp.device), exp))


class HillBlissMean(gpytorch.means.Mean):
    """Fixed Bliss-prior mean built from monotherapy Hill fingerprints.

    Per cell line we precompute a (D, 4) matrix of Hill parameters (one row per
    drug NSC). At a query (drug_indices, log_doses), we Hill-evaluate each drug
    independently, clip survivals to [0,1], and take the product.

    No learnable parameters — this is a fixed prior. The GP residual model
    learns the deviation.

    Input format expected by `forward`:
        x : (N, 2k) tensor.
            First k columns:  contiguous drug indices in {0, ..., D-1}
            Last  k columns:  log10 doses (Molar)
            Both stored as float; indices are cast to long internally.

    Use `nscs_to_input(nsc_pairs, log_doses)` to construct the input tensor
    from the natural NSC drug ids.
    """

    def __init__(
        self,
        fingerprints: pd.DataFrame,
        cell_line: str,
        n_drugs: int = 2,
        *,
        require_success: bool = True,
    ):
        """Build a fixed Bliss mean for one cell line.

        Args:
            fingerprints: DataFrame from hill_fit.fit_all (one row per (nsc, cell)).
                Required columns: nsc, cell_line, e0, emax, log_ec50, slope, success.
            cell_line: cell line to slice on (e.g., 'NCI-H460').
            n_drugs: combo arity k. ALMANAC pairs use k=2; synthetic benchmarks
                may use larger k.
            require_success: if True, drop rows with success=False before building
                the lookup table. Default True.
        """
        super().__init__()

        cl = fingerprints[fingerprints["cell_line"] == cell_line]
        if len(cl) == 0:
            raise ValueError(f"No fingerprints for cell_line={cell_line!r}")
        if require_success:
            cl = cl[cl["success"]]
        cl = cl.dropna(subset=["e0", "emax", "log_ec50", "slope"])
        if len(cl) == 0:
            raise ValueError(f"All fingerprints for cell_line={cell_line!r} are NaN/failed.")

        cl = cl.sort_values("nsc").reset_index(drop=True)
        params = cl[["e0", "emax", "log_ec50", "slope"]].to_numpy(dtype=np.float32)

        self.register_buffer("hill_params", torch.from_numpy(params))  # (D, 4)
        self.cell_line = str(cell_line)
        self.n_drugs = int(n_drugs)

        # NSC <-> contiguous-index mapping, exposed for callers.
        nsc_array = cl["nsc"].to_numpy(dtype=np.int64)
        self._nsc_array = nsc_array
        self.nsc_to_idx: dict[int, int] = {int(n): i for i, n in enumerate(nsc_array)}

    @property
    def n_drugs_in_pool(self) -> int:
        """Number of drugs (D) with usable fingerprints on this cell line."""
        return int(self.hill_params.shape[0])

    @property
    def nsc_pool(self) -> np.ndarray:
        """1-D array of NSCs in the pool order (matches row index of hill_params)."""
        return self._nsc_array

    def nscs_to_input(
        self,
        nsc_groups: Sequence[Sequence[int]],
        log_doses: Sequence[Sequence[float]],
    ) -> torch.Tensor:
        """Build a forward-ready (N, 2k) input tensor from natural NSCs and log10 doses.

        Args:
            nsc_groups: length-N sequence of length-k NSC tuples.
            log_doses:  length-N sequence of length-k log10-dose tuples.

        Returns:
            float32 tensor of shape (N, 2k).
        """
        N = len(nsc_groups)
        if len(log_doses) != N:
            raise ValueError(f"len mismatch: {N} nsc groups vs {len(log_doses)} dose groups")
        k = self.n_drugs

        out = np.empty((N, 2 * k), dtype=np.float32)
        for i, (nsc_grp, dose_grp) in enumerate(zip(nsc_groups, log_doses)):
            if len(nsc_grp) != k or len(dose_grp) != k:
                raise ValueError(f"row {i}: expected k={k} entries, got "
                                 f"{len(nsc_grp)} nscs / {len(dose_grp)} doses")
            for j, nsc in enumerate(nsc_grp):
                idx = self.nsc_to_idx.get(int(nsc))
                if idx is None:
                    raise KeyError(f"NSC {nsc} not in pool for cell line "
                                   f"{self.cell_line!r}")
                out[i, j] = float(idx)
            for j, ld in enumerate(dose_grp):
                out[i, k + j] = float(ld)
        return torch.from_numpy(out)

    def _bliss(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Bliss-product percent growth from a (..., 2k) input tensor."""
        k = self.n_drugs
        if x.shape[-1] != 2 * k:
            raise ValueError(f"input last-dim {x.shape[-1]} != 2k = {2*k}")

        idxs = x[..., :k].long()       # (..., k)
        log_d = x[..., k:2 * k]        # (..., k)

        # (..., k, 4) Hill params per drug
        e = self.hill_params[idxs]

        # Per-drug percent growth: (..., k)
        p = hill_torch(log_d, e)
        # Survival fraction clipped to [0,1]
        s = (p / 100.0).clamp(0.0, 1.0)
        # Bliss product across the k drugs: (...,)
        return 100.0 * s.prod(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """GPyTorch Mean.forward — returns a tensor with the same leading shape."""
        return self._bliss(x)
