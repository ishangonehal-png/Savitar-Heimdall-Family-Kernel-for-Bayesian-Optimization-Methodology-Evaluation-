"""Fit Hill curves on Brochado 2018 E. coli BW monotherapy + convert combos
to ALMANAC parquet schema for direct re-use of the BO pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hill_fit import fit_all

OUT_DIR = ROOT / "results"


def main() -> None:
    mono = pd.read_parquet(OUT_DIR / "brochado_mono.parquet")
    combo = pd.read_parquet(OUT_DIR / "brochado_combo.parquet")
    print(f"mono: {len(mono)} rows, {mono['drug'].nunique()} drugs")
    print(f"combo: {len(combo)} rows, {combo[['drug_a','drug_b']].drop_duplicates().shape[0]} pairs")

    # 3 doses per drug. Use Hill fit's 3-parameter fallback (E0=100 fixed).
    mono = mono.copy()
    mono["conc_M"] = np.power(10.0, -8.0 + mono["dose_idx"].astype(float) * np.log10(2.0))
    # Brochado fitness ranges roughly 0..1 (1 = full growth, 0 = full kill).
    # Map to percent_growth-like scale: 100 * fitness.
    mono["percent_growth"] = mono["fitness"].astype(float) * 100.0

    drug_codes = sorted(mono["drug"].unique().tolist())
    drug_to_nsc = {d: 800000 + i for i, d in enumerate(drug_codes)}
    mono["nsc"] = mono["drug"].map(drug_to_nsc).astype(int)
    mono["cell_line"] = "Ecoli_BW"

    fit_input = mono[["nsc", "cell_line", "conc_M", "percent_growth"]]
    fits = fit_all(fit_input, min_points=3)
    fits["drug_code"] = fits["nsc"].map({v: k for k, v in drug_to_nsc.items()})
    n_ok = int(fits["success"].sum())
    print(f"Hill fit success: {n_ok}/{len(fits)}")

    fits.to_parquet(OUT_DIR / "brochado_hill_fits.parquet", index=False)

    # Convert combo to ALMANAC schema (filter to drugs with successful fits)
    valid = set(fits[fits["success"]]["drug_code"])
    combo = combo[combo["drug_a"].isin(valid) & combo["drug_b"].isin(valid)].copy()
    combo["nsc1"] = combo["drug_a"].map(drug_to_nsc).astype(int)
    combo["nsc2"] = combo["drug_b"].map(drug_to_nsc).astype(int)
    combo["conc1_M"] = np.power(10.0, -8.0 + combo["dose_a_idx"].astype(float) * np.log10(2.0))
    combo["conc2_M"] = np.power(10.0, -8.0 + combo["dose_b_idx"].astype(float) * np.log10(2.0))
    combo["percent_growth"] = combo["fitness"].astype(float) * 100.0
    combo["expected_growth"] = 100.0
    combo["score"] = 0.0
    combo["panel"] = "Antibacterial"
    combo["cell_line"] = "Ecoli_BW"

    out_cols = ["nsc1", "nsc2", "conc1_M", "conc2_M", "percent_growth",
                "expected_growth", "score", "panel", "cell_line"]
    combo[out_cols].to_parquet(OUT_DIR / "brochado_almanac_format.parquet", index=False)
    print(f"\nwrote brochado_almanac_format.parquet ({len(combo)} rows, "
          f"{combo[['nsc1','nsc2']].drop_duplicates().shape[0]} pairs)")
    print()
    print(fits[fits["success"]][["drug_code", "e0", "emax", "log_ec50", "slope", "r2"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
