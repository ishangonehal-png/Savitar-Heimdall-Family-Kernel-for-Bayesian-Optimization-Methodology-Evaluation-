"""Monotherapy-fingerprint combo kernel for drug-combination Bayesian optimization.

For a k-drug combination evaluated at log10-doses (d_1, ..., d_k), the combo
embedding is

    f_i   = (1 - s_i) * (M @ e_i)              # per-drug embedding, (q,)
            with s_i = clip(hill(d_i; e_i)/100, 0, 1)

    φ(c)  =       Σ_i  f_i                                                 # solo
          +  Σ_{i<j}   (a_i · a_j)         * (f_i ⊙ f_j)                   # pairs
          +  Σ_{i<j<l} Σ_r a_i[r] a_j[r] a_l[r]  * (f_i ⊙ f_j ⊙ f_l)       # triplets
          +  ...   up to `interaction_order`

The kernel is an RBF on φ:

    k(c, c') = exp( -½ ||φ(c) - φ(c')||² / ℓ² )

Wrap with `gpytorch.kernels.ScaleKernel` for the σ² out front.

Learnable (standard GP marginal-log-likelihood gradient ascent):
    M ∈ ℝ^{q×4}        : drug-identity projection
    A ∈ ℝ^{D×q}        : per-drug interaction factors (rows are a_i)
    ℓ                  : single lengthscale on φ
Fixed (from Phase 1 Hill fitting):
    e_i ∈ ℝ^4         : monotherapy Hill fingerprint per drug per cell line.

Higher-order interactions all use the SAME factor matrix A: the order-m weight
is the m-way CP contraction of A's rows, so the parameter count stays
O(D·q + 4q) no matter how high `interaction_order` goes. The drugs only need
fingerprints; no triple-screen data is required to *parameterize* the model
(the GP residual learns where triplets matter).

Inputs to forward:
    x : (..., n, 2k) tensor.
        First k columns: contiguous drug indices in {0, ..., D-1}
        Last  k columns: log10 doses (Molar)
        Both stored as float; indices are cast to long internally.

Use the matching `HillBlissMean.nscs_to_input` (or this kernel's equivalent
helper) to translate natural NSC ids into the compact pool indexing.
"""

from __future__ import annotations

import itertools
from typing import Sequence

import gpytorch
import numpy as np
import pandas as pd
import torch

from src.mean_function import hill_torch


class MonoFingerprintKernel(gpytorch.kernels.Kernel):
    """RBF on a fingerprint-based combo embedding with order-m interactions.

    See module docstring for the math. Standardizes fingerprints by default
    (zero mean / unit std per column) so that the projection matrix M and the
    lengthscale ℓ are well-conditioned at init.
    """

    has_lengthscale = True

    def __init__(
        self,
        fingerprints: pd.DataFrame,
        cell_line: str,
        n_drugs: int = 2,
        embedding_dim: int = 8,
        interaction_order: int = 2,
        *,
        standardize_fingerprints: bool = True,
        require_success: bool = True,
        init_scale: float = 0.1,
        **kwargs,
    ):
        """Build a combo kernel for one cell line.

        Args:
            fingerprints: DataFrame from hill_fit.fit_all (one row per (nsc,cell)).
            cell_line: cell line to slice on (e.g., 'NCI-H460').
            n_drugs: combo arity k. ALMANAC pairs use 2; Ivy 3-5 drug screens use 3, 4, or 5.
            embedding_dim: q, the dimensionality of φ. Default 8.
            interaction_order: highest interaction order m to include in φ.
                m=1 → solo only. m=2 → solo+pairs. m=3 → solo+pairs+triplets. ...
                Must be in [1, n_drugs]. Default 2 (ALMANAC).
            standardize_fingerprints: z-score per column on this cell line's pool.
                Default True; recommended.
            require_success: drop rows with success=False from the pool. Default True.
            init_scale: stddev for random init of M and A. Default 0.1.
        """
        super().__init__(**kwargs)

        if interaction_order < 1:
            raise ValueError("interaction_order must be >= 1")
        if interaction_order > n_drugs:
            raise ValueError(f"interaction_order={interaction_order} > n_drugs={n_drugs}")

        # ---- Build per-cell-line fingerprint pool ----
        cl = fingerprints[fingerprints["cell_line"] == cell_line]
        if len(cl) == 0:
            raise ValueError(f"No fingerprints for cell_line={cell_line!r}")
        if require_success:
            cl = cl[cl["success"]]
        cl = cl.dropna(subset=["e0", "emax", "log_ec50", "slope"])
        if len(cl) == 0:
            raise ValueError(f"All fingerprints failed for cell_line={cell_line!r}")
        cl = cl.sort_values("nsc").reset_index(drop=True)

        params = cl[["e0", "emax", "log_ec50", "slope"]].to_numpy(dtype=np.float32)
        if standardize_fingerprints:
            mu = params.mean(axis=0, keepdims=True)
            sd = params.std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd)
            params_z = (params - mu) / sd
        else:
            mu = np.zeros((1, 4), dtype=np.float32)
            sd = np.ones((1, 4), dtype=np.float32)
            params_z = params

        # Buffers (fixed; not learned)
        self.register_buffer("hill_params_raw", torch.from_numpy(params))      # (D, 4) - for Hill eval
        self.register_buffer("hill_params_z",   torch.from_numpy(params_z))    # (D, 4) - input to M
        self.register_buffer("fingerprint_mean", torch.from_numpy(mu.astype(np.float32)))
        self.register_buffer("fingerprint_std",  torch.from_numpy(sd.astype(np.float32)))

        # Identifiers
        self.cell_line = str(cell_line)
        self.n_drugs = int(n_drugs)
        self.embedding_dim = int(embedding_dim)
        self.interaction_order = int(interaction_order)

        nsc_array = cl["nsc"].to_numpy(dtype=np.int64)
        self._nsc_array = nsc_array
        self.nsc_to_idx: dict[int, int] = {int(n): i for i, n in enumerate(nsc_array)}
        D = int(params.shape[0])

        # ---- Learnable parameters ----
        self.register_parameter(
            "raw_M", torch.nn.Parameter(torch.randn(embedding_dim, 4) * init_scale)
        )
        self.register_parameter(
            "raw_A", torch.nn.Parameter(torch.randn(D, embedding_dim) * init_scale)
        )

    # ------------------------------------------------------------------ utils
    @property
    def n_drugs_in_pool(self) -> int:
        return int(self.hill_params_raw.shape[0])

    @property
    def nsc_pool(self) -> np.ndarray:
        return self._nsc_array

    @property
    def M(self) -> torch.Tensor:
        return self.raw_M

    @property
    def A(self) -> torch.Tensor:
        return self.raw_A

    def nscs_to_input(
        self,
        nsc_groups: Sequence[Sequence[int]],
        log_doses: Sequence[Sequence[float]],
    ) -> torch.Tensor:
        """Build a forward-ready (N, 2k) input tensor from natural NSCs and log10 doses."""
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
                    raise KeyError(f"NSC {nsc} not in pool for cell line {self.cell_line!r}")
                out[i, j] = float(idx)
            for j, ld in enumerate(dose_grp):
                out[i, k + j] = float(ld)
        return torch.from_numpy(out)

    # ---------------------------------------------------------------- embed φ
    def _per_drug_embedding(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (f, a) per drug.

        x : (..., n, 2k)  with first k cols = drug indices, last k cols = log10 doses.

        f : (..., n, k, q)   per-drug embedding f_i = (1 - s_i) * (M e_i)
        a : (..., n, k, q)   per-drug interaction factor a_i (rows of A)
        """
        k = self.n_drugs
        idxs = x[..., :k].long()                      # (..., n, k)
        log_d = x[..., k:2 * k]                       # (..., n, k)

        # Standardized fingerprints for the projection input
        e_z = self.hill_params_z[idxs]                # (..., n, k, 4)
        # Raw fingerprints for the Hill prediction at the actual dose
        e_raw = self.hill_params_raw[idxs]            # (..., n, k, 4)

        # Per-drug percent-growth at this dose
        p = hill_torch(log_d, e_raw)                  # (..., n, k)
        s = (p / 100.0).clamp(0.0, 1.0)               # (..., n, k)
        activity = (1.0 - s).unsqueeze(-1)            # (..., n, k, 1)

        # M e_i : project standardized fingerprint into ℝ^q
        # e_z @ M.T -> (..., n, k, q)
        Me = e_z @ self.M.t()
        f = activity * Me                              # (..., n, k, q)

        # a_i: pull rows of A
        a = self.A[idxs]                               # (..., n, k, q)
        return f, a

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the combo embedding φ(c) for input x of shape (..., n, 2k).

        Returns a tensor of shape (..., n, q).
        """
        f, a = self._per_drug_embedding(x)             # both (..., n, k, q)
        k = self.n_drugs

        # Solo (order 1): sum over drugs
        phi = f.sum(dim=-2)                            # (..., n, q)

        # Higher orders, m = 2, 3, ..., interaction_order
        # For each subset S of size m, weight = sum_r prod_{i in S} a_i[r],
        # contribution = weight * prod_{i in S} f_i.
        for m in range(2, self.interaction_order + 1):
            order_sum = torch.zeros_like(phi)
            for combo_idx in itertools.combinations(range(k), m):
                # Multiply selected drugs along the k axis
                f_prod = f[..., combo_idx[0], :]
                a_prod = a[..., combo_idx[0], :]
                for i in combo_idx[1:]:
                    f_prod = f_prod * f[..., i, :]
                    a_prod = a_prod * a[..., i, :]
                w = a_prod.sum(dim=-1, keepdim=True)   # (..., n, 1)
                order_sum = order_sum + w * f_prod      # (..., n, q)
            phi = phi + order_sum
        return phi

    # ---------------------------------------------------------------- kernel
    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor,
        diag: bool = False, last_dim_is_batch: bool = False, **params,
    ) -> torch.Tensor:
        if last_dim_is_batch:
            raise NotImplementedError("last_dim_is_batch not supported.")

        phi1 = self._phi(x1)                           # (..., n1, q)
        phi2 = self._phi(x2)                           # (..., n2, q)

        # Apply lengthscale (single scalar; broadcasts)
        # self.lengthscale shape: (*batch, 1, 1)
        ls = self.lengthscale
        phi1_ = phi1 / ls
        phi2_ = phi2 / ls

        sq_dist = self.covar_dist(phi1_, phi2_, square_dist=True, diag=diag, **params)
        return torch.exp(-0.5 * sq_dist)


class MonoFingerprintKernelNoM(MonoFingerprintKernel):
    """Ablation: identity M, no learnable projection from Hill params to embedding.

    The per-drug embedding is just f_i = (1 - s_i) * e_i^z, where e_i^z is the
    4-dim z-scored Hill fingerprint. The CP interaction tensor (A) is kept
    learnable and operates on the resulting 4-dim embedding. The kernel
    lengthscale is also still learnable. embedding_dim is forced to 4.

    Use this to test whether the LEARNABLE cross-pair projection M is doing any
    work, i.e., to localise the contribution to M vs. the (1 - s_i) gate or the
    CP interaction tensor.
    """

    def __init__(
        self,
        fingerprints: pd.DataFrame,
        cell_line: str,
        n_drugs: int = 2,
        interaction_order: int = 2,
        *,
        standardize_fingerprints: bool = True,
        require_success: bool = True,
        init_scale: float = 0.1,
        **kwargs,
    ):
        # Force embedding_dim = 4 (the dim of the raw Hill fingerprint).
        super().__init__(
            fingerprints, cell_line, n_drugs=n_drugs, embedding_dim=4,
            interaction_order=interaction_order,
            standardize_fingerprints=standardize_fingerprints,
            require_success=require_success, init_scale=init_scale,
            **kwargs,
        )
        # Freeze M: set to identity (4x4) and disable gradients.
        with torch.no_grad():
            self.raw_M.copy_(torch.eye(4, dtype=self.raw_M.dtype))
        self.raw_M.requires_grad_(False)

    def _per_drug_embedding(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Override: use raw e_i^z directly, with no M projection."""
        k = self.n_drugs
        idxs = x[..., :k].long()
        log_d = x[..., k:2 * k]

        e_z = self.hill_params_z[idxs]           # (..., n, k, 4)
        e_raw = self.hill_params_raw[idxs]
        p = hill_torch(log_d, e_raw)
        s = (p / 100.0).clamp(0.0, 1.0)
        activity = (1.0 - s).unsqueeze(-1)        # (..., n, k, 1)

        f = activity * e_z                        # NO M -- raw 4-dim Hill params
        a = self.A[idxs]                          # (..., n, k, 4)
        return f, a
