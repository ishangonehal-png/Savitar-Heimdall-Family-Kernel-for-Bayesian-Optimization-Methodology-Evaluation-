"""Build NSC -> Morgan fingerprint (ECFP4, 2048-bit) tables for the ALMANAC pool.

Provides:
    load_morgan_fingerprints(sdf_path, radius=2, n_bits=2048) -> dict[int, np.ndarray]
        Map of NSC -> uint8 (n_bits,) binary fingerprint.

    build_fingerprint_tensor(nsc_pool, fp_table, n_bits=2048) -> torch.Tensor
        (D, n_bits) float32 tensor in the same NSC order as kernel.nsc_pool.
        Drugs missing a fingerprint get the all-zero row (Tanimoto with zero
        vectors is undefined; we patch this in the kernel by treating zero-rows
        as 'no chemistry available' and falling back to identity for that drug).

Design notes:
  * We use Morgan radius-2, 2048-bit folded fingerprints (a.k.a. ECFP4).
    This is the standard chemistry baseline used by GAUCHE and the cheminformatics
    GP literature.
  * Some SDF entries fail strict RDKit sanitization (one chloride record); we
    relax sanitization to recover them rather than dropping the molecules.
  * ALMANAC has 105 drugs; the bundled SDF covers 104. The single missing
    drug (NSC 753082) gets a zero fingerprint, which the Tanimoto kernel then
    handles by falling back to the Hamming/identity behaviour for combos
    involving it (see TanimotoPairKernel).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch

# RDKit can be noisy; suppress its info-level logger but keep errors.
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.info")
RDLogger.DisableLog("rdApp.warning")


def load_morgan_fingerprints(sdf_path: str | Path,
                             radius: int = 2,
                             n_bits: int = 2048,
                             ) -> Dict[int, np.ndarray]:
    """Read an SDF and return {NSC -> uint8 binary fingerprint}.

    Uses relaxed sanitization to recover molecules that fail strict RDKit
    parsing (e.g. unusual valences in SDFs from the NCI compound library).
    Molecules without an NSC tag are skipped.
    """
    sdf_path = Path(sdf_path)
    suppl = Chem.SDMolSupplier(str(sdf_path), sanitize=False)
    out: Dict[int, np.ndarray] = {}
    n_skip = 0
    for mol in suppl:
        if mol is None:
            n_skip += 1
            continue
        # Relaxed sanitize: skip property checks to recover odd valences.
        try:
            Chem.SanitizeMol(
                mol,
                sanitizeOps=(Chem.SanitizeFlags.SANITIZE_ALL
                             ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES),
            )
        except Exception:
            try:
                Chem.SanitizeMol(
                    mol,
                    sanitizeOps=(Chem.SanitizeFlags.SANITIZE_FINDRADICALS
                                 | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
                                 | Chem.SanitizeFlags.SANITIZE_SYMMRINGS
                                 | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION),
                )
            except Exception:
                n_skip += 1
                continue
        if not mol.HasProp("NSC"):
            n_skip += 1
            continue
        try:
            nsc = int(mol.GetProp("NSC"))
        except ValueError:
            n_skip += 1
            continue
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        # ExplicitBitVect.ToList() is fast enough for a one-time build.
        for b in bv.GetOnBits():
            arr[b] = 1
        out[nsc] = arr
    if n_skip > 0:
        print(f"[morgan_fingerprints] skipped {n_skip} SDF entries")
    return out


def build_fingerprint_tensor(nsc_pool: Iterable[int],
                             fp_table: Dict[int, np.ndarray],
                             n_bits: int = 2048,
                             ) -> torch.Tensor:
    """Stack fingerprints into a (D, n_bits) float32 tensor in NSC-pool order.

    Drugs with no fingerprint get the all-zero row, which is detected by
    `TanimotoPairKernel` to fall back to identity-only behaviour (Tanimoto
    on a zero vector is undefined; we never want to report fake similarity).
    """
    nsc_list = [int(n) for n in nsc_pool]
    rows = np.zeros((len(nsc_list), n_bits), dtype=np.float32)
    for i, nsc in enumerate(nsc_list):
        v = fp_table.get(nsc)
        if v is not None:
            rows[i] = v.astype(np.float32)
    return torch.from_numpy(rows)
