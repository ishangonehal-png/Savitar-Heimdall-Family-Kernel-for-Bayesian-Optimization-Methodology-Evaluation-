"""Convert Cokol 2011 combo data into ALMANAC's parquet schema.

This lets the entire existing BO pipeline (06_bo_multi.py, make_combo_pool,
HeimdallKernel via MonoFingerprintKernel) consume Cokol with no further code
changes — just point at the new parquet and use cell_line='S_cerevisiae'.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"


def main() -> None:
    cokol_combo = pd.read_parquet(OUT_DIR / "cokol_combo.parquet")
    cokol_fits = pd.read_parquet(OUT_DIR / "cokol_hill_fits.parquet")
    drug_to_nsc = dict(zip(cokol_fits["drug_code"], cokol_fits["nsc"].astype(int)))

    # Map drug codes -> synthetic NSCs
    cokol_combo = cokol_combo.copy()
    cokol_combo["nsc1"] = cokol_combo["drug_a"].map(drug_to_nsc).astype(int)
    cokol_combo["nsc2"] = cokol_combo["drug_b"].map(drug_to_nsc).astype(int)

    # Synthetic concentrations (matches what we used for Hill fits)
    cokol_combo["conc1_M"] = np.power(10.0, -8.0 + cokol_combo["dose_a_idx"].astype(float) * np.log10(2.0))
    cokol_combo["conc2_M"] = np.power(10.0, -8.0 + cokol_combo["dose_b_idx"].astype(float) * np.log10(2.0))
    cokol_combo["percent_growth"] = cokol_combo["growth_fraction"].astype(float) * 100.0

    # Filler columns that ALMANAC has, harmless if zero
    cokol_combo["expected_growth"] = 100.0  # would be Bliss-expected for additive model
    cokol_combo["score"] = 0.0
    cokol_combo["panel"] = "Antifungal"
    cokol_combo["cell_line"] = "S_cerevisiae"

    out_cols = ["nsc1", "nsc2", "conc1_M", "conc2_M", "percent_growth",
                "expected_growth", "score", "panel", "cell_line"]
    out = cokol_combo[out_cols]

    out_path = OUT_DIR / "cokol_almanac_format.parquet"
    out.to_parquet(out_path, index=False)
    print(f"wrote {out_path}")
    print(f"rows: {len(out)}  pairs: {out[['nsc1','nsc2']].drop_duplicates().shape[0]}  drugs: {len(set(out['nsc1']) | set(out['nsc2']))}")
    print()
    print(out.head())


if __name__ == "__main__":
    main()
