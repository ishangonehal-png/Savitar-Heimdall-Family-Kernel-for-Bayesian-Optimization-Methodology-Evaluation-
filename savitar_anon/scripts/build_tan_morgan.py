"""Compute Morgan ECFP4 fingerprints for Tan 2012 HIV drugs from curated SMILES.

Output: results/tan_morgan_fp.parquet
    columns: drug_code, drug_nsc, fp_bits (uint8 ndarray of length n_bits)

Mirrors the (D, B) tensor format consumed by `make_tanimoto_x_mixedmatern_kernel`
so we can feed Tan into the same TanimotoPairKernel used for ALMANAC's
chemistry baseline (per GAUCHE / Ralaivola 2005).

Drugs without resolved SMILES get all-zero fingerprints; the kernel falls
back to Hamming identity for those (TanimotoPairKernel handles this).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

# Quiet RDKit's verbose warnings (we'll log mismatches ourselves).
RDLogger.DisableLog("rdApp.*")

OUT_PATH = ROOT / "results" / "tan_morgan_fp.parquet"


def smiles_to_morgan(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray | None:
    """SMILES -> binary Morgan ECFP fingerprint as uint8 array of length n_bits.

    Returns None if SMILES failed to parse.
    """
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    except Exception:
        return None
    arr = np.zeros((n_bits,), dtype=np.uint8)
    for bit in fp.GetOnBits():
        arr[bit] = 1
    return arr


def main() -> None:
    smiles_df = pd.read_csv(ROOT / "results" / "tan_smiles.csv")
    fits = pd.read_parquet(ROOT / "results" / "tan_hill_fits.parquet")
    fits = fits[fits["success"]].copy()
    code_to_nsc = dict(zip(fits["drug_code"], fits["nsc"].astype(int)))

    n_bits = 2048
    rows = []
    n_ok = 0
    for _, r in smiles_df.iterrows():
        code = r["drug_code"]
        smiles = r["smiles"] if isinstance(r["smiles"], str) else ""
        nsc = code_to_nsc.get(code)
        if nsc is None:
            continue
        fp = smiles_to_morgan(smiles, radius=2, n_bits=n_bits)
        if fp is None:
            fp = np.zeros((n_bits,), dtype=np.uint8)
        else:
            n_ok += 1
        rows.append({"drug_code": code, "drug_nsc": int(nsc), "fp_bits": fp})

    out = pd.DataFrame(rows)
    print(f"Morgan ECFP4 (radius=2, n_bits={n_bits}) computed for "
          f"{n_ok}/{len(out)} drugs ({100.0*n_ok/len(out):.1f}%)")
    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
