"""Baseline kernels for the BO comparison.

The naive baseline is the user's 'baseline 4':
    k_combo(c, c') = k_hamming_pair(drug_pair(c), drug_pair(c'))      # discrete on pair identity
                   * (α k_{5/2}(log_doses) + β k_{1/2}(log_doses))    # mixed Matern on doses
This kernel does NOT transfer across drug pairs — each pair is a separate row in
its own implicit table — but it does smooth across nearby doses for the same pair.

A *strengthened* baseline ("activity-Hamming") replaces the dose Matern with a
Matern over the per-drug Hill *activities* (1 - s_i): same composite structure,
same kernel discrete arm, but the dose axis is now in the same
pharmacologically-meaningful units that our `MonoFingerprintKernel` uses
internally. This isolates our method's contribution to the CP-style interaction
tensor + learned linear projection M, holding the per-drug pharmacology gate
fixed across baselines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import gpytorch
import numpy as np
import pandas as pd
import torch

from src.mean_function import hill_torch


class HammingPairKernel(gpytorch.kernels.Kernel):
    """k(c, c') = 1 if drug-pair(c) == drug-pair(c'), else 0.

    Pair identity is computed from the unordered tuple (sorted) of the first k
    drug indices in the input. ALMANAC pairs are k=2, so the pair is (min, max).
    Generalizes to k>=2 by hashing the SORTED tuple of indices.

    Inputs to forward:
        x : (..., n, 2k) tensor.
            First k columns = drug indices; remaining k columns = doses
            (ignored by this kernel).
    """

    is_stationary = False  # depends on absolute drug identity

    def __init__(self, n_drugs: int = 2, **kwargs):
        super().__init__(**kwargs)
        if n_drugs < 1:
            raise ValueError("n_drugs must be >= 1")
        self.n_drugs = int(n_drugs)

    def _pair_keys(self, x: torch.Tensor) -> torch.Tensor:
        """Return a (..., n) integer tensor encoding the unordered drug-tuple of each row."""
        k = self.n_drugs
        idxs = x[..., :k].long()                                # (..., n, k)
        sorted_idxs, _ = torch.sort(idxs, dim=-1)               # (..., n, k)
        # Pack into a single int64 by base-D positional encoding.
        # Pick the base so that D**(k-1) safely fits in int64 (62-bit headroom).
        # For ALMANAC (k=2, ~105 drugs) this is D=2**16; for k=5 it falls to
        # D=2**12=4096, still ample for any synthetic pool we use.
        bits_per_slot = max(1, min(16, 62 // max(k, 1)))
        D = 1 << bits_per_slot
        weights = torch.tensor([D ** (k - 1 - i) for i in range(k)],
                               dtype=torch.long, device=idxs.device)
        keys = (sorted_idxs * weights).sum(dim=-1)              # (..., n)
        return keys

    def forward(self, x1: torch.Tensor, x2: torch.Tensor,
                diag: bool = False, last_dim_is_batch: bool = False, **params) -> torch.Tensor:
        if last_dim_is_batch:
            raise NotImplementedError
        k1 = self._pair_keys(x1)                                # (..., n1)
        k2 = self._pair_keys(x2)                                # (..., n2)
        if diag:
            return torch.ones_like(k1, dtype=torch.float32)
        eq = (k1.unsqueeze(-1) == k2.unsqueeze(-2))             # (..., n1, n2)
        return eq.to(torch.float32)


class DoseSelectorKernel(gpytorch.kernels.Kernel):
    """Wraps a base kernel that operates on the LAST k columns of x (the doses).

    This is the standard 'restrict-input' wrapper, useful when we want to apply
    a Matern over doses while keeping the kernel signature compatible with the
    full (drug-indices, doses) layout used by HammingPairKernel and our method.
    """

    has_lengthscale = False  # the wrapped kernel owns the lengthscale

    def __init__(self, base_kernel: gpytorch.kernels.Kernel, n_drugs: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.base_kernel = base_kernel
        self.n_drugs = int(n_drugs)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor,
                diag: bool = False, last_dim_is_batch: bool = False, **params) -> torch.Tensor:
        k = self.n_drugs
        d1 = x1[..., k:2 * k]
        d2 = x2[..., k:2 * k]
        return self.base_kernel.forward(d1, d2, diag=diag, last_dim_is_batch=last_dim_is_batch, **params)


def make_mixed_matern_dose_kernel(n_drugs: int = 2, ard: bool = True
                                  ) -> gpytorch.kernels.Kernel:
    """Build α·Matern(ν=5/2) + β·Matern(ν=1/2), each ARD-by-default, restricted to doses.

    The two Matern kernels each have their own ScaleKernel (i.e., learnable α, β),
    and we sum them with `AdditiveKernel`. Each is then wrapped in a
    DoseSelectorKernel so the input layout matches the rest of our pipeline.
    """
    ard_dims = n_drugs if ard else None
    k_smooth = gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=ard_dims)
    )
    k_rough = gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.MaternKernel(nu=0.5, ard_num_dims=ard_dims)
    )
    additive = k_smooth + k_rough
    return DoseSelectorKernel(additive, n_drugs=n_drugs)


def make_hamming_x_mixedmatern_kernel(n_drugs: int = 2, ard: bool = True
                                      ) -> gpytorch.kernels.Kernel:
    """The full baseline-4 covariance: HammingPair × MixedMatern(doses).

    This kernel is a drop-in replacement for `MonoFingerprintKernel`'s slot in
    the BO pipeline (input shape (N, 2k); same NSCs-via-pool indexing). It does
    NOT need wrapping in ScaleKernel because the dose Matern already has
    learnable scale. (Hamming has no scale of its own — it only multiplies.)
    """
    pair = HammingPairKernel(n_drugs=n_drugs)
    dose = make_mixed_matern_dose_kernel(n_drugs=n_drugs, ard=ard)
    # Product kernel: k(c,c') = k_pair(c,c') * k_dose(c,c')
    return pair * dose


# ---------------------------------------------------------------------------
# Activity-Hamming kernel (strengthened baseline).
# ---------------------------------------------------------------------------

class ActivityMaternKernel(gpytorch.kernels.Kernel):
    """Wraps a base kernel that operates on per-drug activities (1 - s_i).

    Given an input tensor x of shape (..., n, 2k) — first k columns are drug
    indices into the Hill-fingerprints pool, last k columns are log10 doses —
    this kernel computes per-drug activity

        s_i = clip(hill(d_i; e_i) / 100, 0, 1)
        activity_i = 1 - s_i        in [0, 1]

    using the SAME Hill curves as `MonoFingerprintKernel`, then applies the
    wrapped base kernel to the (..., n, k) activity tensor. This gives a
    pharmacology-aware dose axis to the Hamming baseline, isolating our
    method's contribution to the interaction-tensor + learned-projection part.
    """

    has_lengthscale = False  # the wrapped base kernel owns its lengthscale

    def __init__(
        self,
        base_kernel: gpytorch.kernels.Kernel,
        fingerprints: pd.DataFrame,
        cell_line: str,
        n_drugs: int = 2,
        *,
        require_success: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.base_kernel = base_kernel
        self.n_drugs = int(n_drugs)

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
        self.register_buffer("hill_params_raw", torch.from_numpy(params))   # (D, 4)

    def _activities(self, x: torch.Tensor) -> torch.Tensor:
        """Compute (..., n, k) activities = 1 - s_i for the drugs in x."""
        k = self.n_drugs
        idxs = x[..., :k].long()                          # (..., n, k)
        log_d = x[..., k:2 * k]                           # (..., n, k)
        e_raw = self.hill_params_raw[idxs]                # (..., n, k, 4)
        p = hill_torch(log_d, e_raw)                      # (..., n, k)
        s = (p / 100.0).clamp(0.0, 1.0)                   # (..., n, k)
        return 1.0 - s                                    # (..., n, k)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor,
                diag: bool = False, last_dim_is_batch: bool = False, **params) -> torch.Tensor:
        a1 = self._activities(x1)
        a2 = self._activities(x2)
        return self.base_kernel.forward(a1, a2, diag=diag,
                                        last_dim_is_batch=last_dim_is_batch, **params)


def make_mixed_matern_activity_kernel(fingerprints: pd.DataFrame, cell_line: str,
                                      n_drugs: int = 2, ard: bool = True
                                      ) -> gpytorch.kernels.Kernel:
    """α·Matern(5/2) + β·Matern(1/2) over per-drug activities (1 - s_i).

    Each Matern has its own ScaleKernel (learnable α, β) and ARD lengthscales
    (one per drug position). The whole sum is wrapped in `ActivityMaternKernel`
    so it sees activities computed from the input's (drug_indices, log_doses)
    columns.
    """
    ard_dims = n_drugs if ard else None
    k_smooth = gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=ard_dims)
    )
    k_rough = gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.MaternKernel(nu=0.5, ard_num_dims=ard_dims)
    )
    additive = k_smooth + k_rough
    return ActivityMaternKernel(additive, fingerprints=fingerprints,
                                cell_line=cell_line, n_drugs=n_drugs)


def make_hamming_x_activity_matern_kernel(fingerprints: pd.DataFrame,
                                          cell_line: str,
                                          n_drugs: int = 2, ard: bool = True
                                          ) -> gpytorch.kernels.Kernel:
    """Strengthened baseline: HammingPair × MixedMatern(activities).

    Same composite structure as `make_hamming_x_mixedmatern_kernel`, but the
    Matern arm operates on per-drug activities (1 - s_i) computed from each
    drug's monotherapy Hill fit at the queried log10 dose. This gives the
    Hamming baseline access to the same single-drug pharmacology that our
    `MonoFingerprintKernel` uses, isolating the contribution of the CP-style
    interaction tensor + learned linear projection M in our method.
    """
    pair = HammingPairKernel(n_drugs=n_drugs)
    activity_dose = make_mixed_matern_activity_kernel(
        fingerprints=fingerprints, cell_line=cell_line,
        n_drugs=n_drugs, ard=ard,
    )
    return pair * activity_dose


# ---------------------------------------------------------------------------
# Tanimoto kernel on Morgan fingerprints (chemistry-aware baseline).
# ---------------------------------------------------------------------------

class TanimotoPairKernel(gpytorch.kernels.Kernel):
    """Tanimoto kernel on per-combo OR-aggregated Morgan fingerprints.

    For a combo c = (i_1, ..., i_k) with per-drug Morgan fingerprints
    fp_{i_1}, ..., fp_{i_k} ∈ {0,1}^B, define the combo fingerprint as the
    bitwise OR (equivalently: max over slots in [0,1] space):

        fp(c) = OR_j fp_{i_j}        ∈ {0,1}^B

    This is permutation-invariant in slot order (combos are unordered) and is
    the standard "ECFP of the entire combo" feature used in cheminformatics.
    The kernel returns the Tanimoto / Jaccard coefficient in float relaxation:

        T(a, b) = (a · b) / (||a||² + ||b||² - a · b)

    which is positive semi-definite (a Mercer kernel; cf. Ralaivola et al.,
    Neural Networks 2005; GAUCHE library).

    Fallback for missing chemistry: drugs not present in the SDF have an
    all-zero fingerprint row. If both combos have all-zero combo fingerprints
    we return the Hamming/identity similarity (1 if pairs are identical, else
    0) so the kernel never reports spurious similarity from undefined Tanimoto.

    Inputs to forward:
        x : (..., n, 2k) tensor.
            First k columns = drug indices into the NSC-pool ordering used to
            build `fingerprints`; remaining k columns = log10 doses (ignored).
    """

    is_stationary = False  # depends on absolute drug identity

    def __init__(self,
                 fingerprints: torch.Tensor,
                 n_drugs: int = 2,
                 *,
                 eps: float = 1e-12,
                 **kwargs):
        super().__init__(**kwargs)
        if n_drugs < 1:
            raise ValueError("n_drugs must be >= 1")
        self.n_drugs = int(n_drugs)
        self.eps = float(eps)
        # fingerprints: (D, B) float32; rows are 0/1.
        self.register_buffer("fingerprints", fingerprints.to(torch.float32))
        # has_chem[i] = True iff drug i has a non-zero fingerprint.
        has_chem = (fingerprints.sum(dim=-1) > 0).to(torch.bool)
        self.register_buffer("has_chem", has_chem)

    def _combo_fp(self, x: torch.Tensor) -> torch.Tensor:
        """Compute (..., n, B) OR-aggregated combo fingerprints."""
        k = self.n_drugs
        idxs = x[..., :k].long()                                 # (..., n, k)
        fps = self.fingerprints[idxs]                            # (..., n, k, B)
        # OR over the k slots (max in [0,1]); inputs are 0/1 so max == OR.
        return fps.max(dim=-2).values                            # (..., n, B)

    def _pair_keys(self, x: torch.Tensor) -> torch.Tensor:
        """Identity-pair keys for the Hamming fallback (matches HammingPairKernel)."""
        k = self.n_drugs
        idxs = x[..., :k].long()
        sorted_idxs, _ = torch.sort(idxs, dim=-1)
        bits_per_slot = max(1, min(16, 62 // max(k, 1)))
        D = 1 << bits_per_slot
        weights = torch.tensor([D ** (k - 1 - i) for i in range(k)],
                               dtype=torch.long, device=idxs.device)
        return (sorted_idxs * weights).sum(dim=-1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor,
                diag: bool = False, last_dim_is_batch: bool = False, **params) -> torch.Tensor:
        if last_dim_is_batch:
            raise NotImplementedError
        a = self._combo_fp(x1)                                   # (..., n1, B)
        b = self._combo_fp(x2)                                   # (..., n2, B)

        if diag:
            # T(a, a) = 1 wherever ||a|| > 0; identity 1 everywhere as fallback.
            ones = torch.ones(a.shape[:-1], dtype=a.dtype, device=a.device)
            return ones

        a2 = (a * a).sum(dim=-1, keepdim=True)                   # (..., n1, 1)
        b2 = (b * b).sum(dim=-1, keepdim=True).transpose(-1, -2) # (..., 1, n2)
        ab = a @ b.transpose(-1, -2)                             # (..., n1, n2)
        denom = a2 + b2 - ab
        # Tanimoto where defined; 0 elsewhere (mask zero rows).
        T = ab / (denom + self.eps)

        # Hamming fallback when both combos lack chemistry: T is 0/0; replace
        # with identity (1 if pairs match exactly, else 0).
        a_nz = (a2.squeeze(-1) > 0)                              # (..., n1)
        b_nz = (b2.squeeze(-2) > 0)                              # (..., n2)
        both_zero = (~a_nz).unsqueeze(-1) & (~b_nz).unsqueeze(-2)  # (..., n1, n2)
        if both_zero.any():
            k1 = self._pair_keys(x1)
            k2 = self._pair_keys(x2)
            eq = (k1.unsqueeze(-1) == k2.unsqueeze(-2)).to(T.dtype)
            T = torch.where(both_zero, eq, T)
        return T


class GIPPairKernel(gpytorch.kernels.Kernel):
    """Gaussian Interaction Profile (GIP) kernel for drug-pair BO.

    Reference
    ---------
    van Laarhoven, Nabuurs & Marchiori (2011) "Gaussian interaction profile
    kernels for predicting drug–target interaction." *Bioinformatics*
    27(21): 3036–3043. doi: 10.1093/bioinformatics/btr500.

    The published canonical biology-aware drug-similarity kernel: each drug d
    has a binary "interaction profile" y_d ∈ {0,1}^T over a fixed set of
    targets, and drug-drug similarity is the Gaussian RBF on these profiles:

        k(d_i, d_j) = exp(-γ · ||y_i - y_j||²),     where
        γ            = γ' / mean_d(||y_d||²)        (Eq. 4 in the paper)

    The mean-norm normalization makes γ scale-invariant to the average number
    of targets per drug, so the kernel behaves consistently across drug sets
    with sparse vs. dense interaction profiles. The default γ' = 1 (their
    recommended setting); we expose it as a kwarg.

    For combo BO, we follow the same OR-aggregation convention used by the
    GAUCHE / Tanimoto chemistry baseline: combo profile = OR over per-drug
    profiles, then GIP on aggregated combos. This is permutation-invariant in
    slot order, matching the unordered-pair semantics of drug pairs.

    Drugs without any target annotation get an all-zero profile. Two combos
    that both have all-zero profiles fall back to Hamming pair identity (same
    fallback structure as TanimotoPairKernel).

    Inputs to `forward(x1, x2, ...)`
    --------------------------------
    x : (..., n, 2k) tensor.
        First k columns: drug indices into the pool ordering used to build
        `target_profiles`. Remaining k columns: log10 doses (ignored by this
        kernel; the dose Matern arm handles them in the composite product).
    """

    is_stationary = False

    def __init__(self,
                 target_profiles: torch.Tensor,
                 n_drugs: int = 2,
                 *,
                 gamma_prime: float = 1.0,
                 eps: float = 1e-12,
                 **kwargs):
        super().__init__(**kwargs)
        if n_drugs < 1:
            raise ValueError("n_drugs must be >= 1")
        self.n_drugs = int(n_drugs)
        self.eps = float(eps)

        # target_profiles: (D, T) float32, rows are 0/1.
        self.register_buffer("target_profiles", target_profiles.to(torch.float32))

        # Bandwidth normalisation (van Laarhoven 2011 Eq. 4): γ = γ' / mean(||y||²).
        # We use only drugs with at least one annotated target to compute the mean
        # so that all-zero rows (annotation-missing drugs) don't drag γ down.
        norms = (target_profiles.to(torch.float32) ** 2).sum(dim=-1)
        with_targets = norms[norms > 0]
        if len(with_targets) > 0:
            mean_norm_sq = float(with_targets.mean().item())
        else:
            mean_norm_sq = 1.0
        self.gamma = float(gamma_prime / max(mean_norm_sq, self.eps))

        # has_targets[i] = True iff drug i has any target annotation.
        self.register_buffer("has_targets", (norms > 0).to(torch.bool))

    def _combo_profile(self, x: torch.Tensor) -> torch.Tensor:
        """OR-aggregated (..., n, T) combo profile."""
        k = self.n_drugs
        idxs = x[..., :k].long()
        prof = self.target_profiles[idxs]                   # (..., n, k, T)
        return prof.max(dim=-2).values                      # (..., n, T)

    def _pair_keys(self, x: torch.Tensor) -> torch.Tensor:
        """Identity-pair keys for the Hamming fallback (matches HammingPairKernel)."""
        k = self.n_drugs
        idxs = x[..., :k].long()
        sorted_idxs, _ = torch.sort(idxs, dim=-1)
        bits_per_slot = max(1, min(16, 62 // max(k, 1)))
        D = 1 << bits_per_slot
        weights = torch.tensor([D ** (k - 1 - i) for i in range(k)],
                               dtype=torch.long, device=idxs.device)
        return (sorted_idxs * weights).sum(dim=-1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor,
                diag: bool = False, last_dim_is_batch: bool = False, **params) -> torch.Tensor:
        if last_dim_is_batch:
            raise NotImplementedError
        a = self._combo_profile(x1)                         # (..., n1, T)
        b = self._combo_profile(x2)                         # (..., n2, T)

        if diag:
            return torch.ones(a.shape[:-1], dtype=a.dtype, device=a.device)

        # ||a - b||² = ||a||² + ||b||² - 2 a·b
        a2 = (a * a).sum(dim=-1, keepdim=True)              # (..., n1, 1)
        b2 = (b * b).sum(dim=-1, keepdim=True).transpose(-1, -2)  # (..., 1, n2)
        ab = a @ b.transpose(-1, -2)                        # (..., n1, n2)
        sq_dist = (a2 + b2 - 2 * ab).clamp(min=0.0)

        K = torch.exp(-self.gamma * sq_dist)

        # Hamming fallback: when both combos lack any annotated targets, the
        # GIP profiles are identically zero and K = 1 spuriously. Replace with
        # identity (1 if pair indices match exactly, 0 otherwise).
        a_nz = (a2.squeeze(-1) > 0)
        b_nz = (b2.squeeze(-2) > 0)
        both_zero = (~a_nz).unsqueeze(-1) & (~b_nz).unsqueeze(-2)
        if both_zero.any():
            k1 = self._pair_keys(x1)
            k2 = self._pair_keys(x2)
            eq = (k1.unsqueeze(-1) == k2.unsqueeze(-2)).to(K.dtype)
            K = torch.where(both_zero, eq, K)
        return K


def make_gip_x_mixedmatern_kernel(target_profiles: torch.Tensor,
                                  n_drugs: int = 2, ard: bool = True,
                                  gamma_prime: float = 1.0
                                  ) -> gpytorch.kernels.Kernel:
    """Biology-aware baseline: GIPPair × MixedMatern(doses).

    Direct analog of `make_tanimoto_x_mixedmatern_kernel` but the discrete arm
    is the published Gaussian Interaction Profile kernel (van Laarhoven et al.
    2011, Bioinformatics) on per-drug target profiles. The Matern arm carries
    its own learnable scale, so this product needs no outer ScaleKernel.

    Args:
        target_profiles: (D, T) float32 tensor with 0/1 entries; rows are
            drugs in the same pool order as `MonoFingerprintKernel.nsc_pool`,
            columns are targets.
        n_drugs: combo arity.
        ard: ARD lengthscales on the dose Matern.
        gamma_prime: GIP bandwidth scale (default 1.0, paper's recommended).
    """
    gip = GIPPairKernel(target_profiles=target_profiles, n_drugs=n_drugs,
                        gamma_prime=gamma_prime)
    dose = make_mixed_matern_dose_kernel(n_drugs=n_drugs, ard=ard)
    return gip * dose


def make_target_jaccard_x_mixedmatern_kernel(target_fingerprints: torch.Tensor,
                                              n_drugs: int = 2, ard: bool = True
                                              ) -> gpytorch.kernels.Kernel:
    """Biology-aware baseline: TargetJaccardPair × MixedMatern(doses).

    Direct analog of `make_tanimoto_x_mixedmatern_kernel` but the per-drug
    feature is a binary "is gene G targeted" vector instead of a Morgan
    fingerprint. The combo feature is the OR-aggregate (drugs in the combo
    target the union of their gene sets), and the kernel is the Jaccard /
    Tanimoto coefficient on those aggregated bit vectors.

    Domain-appropriate for antifungal / antimicrobial screens where each drug
    has a curated mechanism-of-action target; biologically motivates the
    kernel similarity in the same way Tanimoto is motivated by chemical
    structure similarity. Drugs without target annotations have an all-zero
    row and fall back to Hamming identity (TanimotoPairKernel handles this).

    Args:
        target_fingerprints: (D, G) float32 tensor with 0/1 entries; rows are
            drugs in the same NSC-pool order as `MonoFingerprintKernel.nsc_pool`,
            columns are genes from the universe of all annotated targets.
        n_drugs: combo arity.
        ard: ARD lengthscales on the dose Matern.
    """
    # Mathematically TanimotoPairKernel is Jaccard on binary inputs, so we
    # reuse it directly with target fingerprints in place of Morgan FPs.
    tj = TanimotoPairKernel(fingerprints=target_fingerprints, n_drugs=n_drugs)
    dose = make_mixed_matern_dose_kernel(n_drugs=n_drugs, ard=ard)
    return tj * dose


def make_tanimoto_x_mixedmatern_kernel(fingerprints: torch.Tensor,
                                       n_drugs: int = 2, ard: bool = True
                                       ) -> gpytorch.kernels.Kernel:
    """Chemistry-aware baseline: TanimotoPair × MixedMatern(doses).

    Same composite structure as `make_hamming_x_mixedmatern_kernel`, but the
    discrete arm is Tanimoto on combo Morgan fingerprints instead of identity
    on drug-pair tuples. This is the standard chemistry-aware GP baseline
    (cf. GAUCHE; Ralaivola et al. 2005). The Matern arm carries its own
    learnable scale, so this product needs no outer ScaleKernel.

    Args:
        fingerprints: (D, B) float32 tensor of binary Morgan fingerprints, in
            the same NSC-pool order as `MonoFingerprintKernel.nsc_pool`.
            Drugs missing chemistry use an all-zero row (kernel falls back to
            Hamming identity for those).
        n_drugs: combo arity.
        ard: ARD lengthscales on the dose Matern (one per drug position).
    """
    tani = TanimotoPairKernel(fingerprints=fingerprints, n_drugs=n_drugs)
    dose = make_mixed_matern_dose_kernel(n_drugs=n_drugs, ard=ard)
    return tani * dose
