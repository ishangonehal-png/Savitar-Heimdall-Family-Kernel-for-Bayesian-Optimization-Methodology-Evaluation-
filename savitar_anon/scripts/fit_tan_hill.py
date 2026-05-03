"""Fit 4-parameter Hill curves on Tan 2012 HIV monotherapy data and convert
the combo data to ALMANAC's parquet schema for direct re-use of 06_bo_*.

The Tan readout is "reduction of normalized HIV infection rate" with values
roughly in [-1, +1] where higher = more antiviral effect. We map this to the
percent-growth-like axis used by the rest of the pipeline:
    pseudo_percent_growth = 100 * (1 - reduction)
so that lower = more inhibition = better, matching ALMANAC's percent_growth.
This conversion is monotonic, so the BO ranking is preserved.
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
    mono = pd.read_parquet(OUT_DIR / "tan_mono.parquet")
    combo = pd.read_parquet(OUT_DIR / "tan_combo.parquet")
    print(f"loaded mono: {len(mono)} rows, {mono['drug'].nunique()} drugs")
    print(f"loaded combo: {len(combo)} rows, {combo[['drug_a','drug_b']].drop_duplicates().shape[0]} pairs")

    # Restrict Hill fitting to drugs with at least 4 monotherapy points (default min_points)
    drug_npts = mono.groupby("drug").size()
    drugs_fittable = set(drug_npts[drug_npts >= 4].index)
    mono = mono[mono["drug"].isin(drugs_fittable)].copy()
    print(f"drugs with >=4 mono points: {len(drugs_fittable)}")

    # Convert reduction -> pseudo percent_growth
    mono["percent_growth"] = 100.0 * (1.0 - mono["infection_reduction"])
    mono["conc_M"] = np.power(10.0, mono["log_d"])

    # Synthetic NSC IDs (700000-prefixed to keep separate from ALMANAC and Cokol)
    drug_codes = sorted(mono["drug"].unique().tolist())
    drug_to_nsc = {d: 700000 + i for i, d in enumerate(drug_codes)}
    mono["nsc"] = mono["drug"].map(drug_to_nsc).astype(int)
    mono["cell_line"] = "HIV_HOS"  # the cell line used in Tan 2012 was HOS-CD4-CCR5

    fit_input = mono[["nsc", "cell_line", "conc_M", "percent_growth"]]
    fits = fit_all(fit_input, min_points=4)
    fits["drug_code"] = fits["nsc"].map({v: k for k, v in drug_to_nsc.items()})
    n_ok = int(fits["success"].sum())
    print(f"Hill fit success: {n_ok}/{len(fits)}")

    fits.to_parquet(OUT_DIR / "tan_hill_fits.parquet", index=False)
    print(f"wrote results/tan_hill_fits.parquet")
    print()
    sample = fits[["drug_code", "nsc", "e0", "emax", "log_ec50", "slope", "r2", "success"]]
    print(sample.head(8).to_string(index=False))

    # ---- Convert combo to ALMANAC parquet schema -------------------------
    combo = combo.copy()
    # Drop monotherapy-only rows (one drug at zero conc) — keep both drugs > 0.
    combo = combo[(combo["conc_a_uM"] > 0) & (combo["conc_b_uM"] > 0)].copy()
    # Restrict to drugs that have a successful Hill fit
    valid = set(fits[fits["success"]]["drug_code"])
    combo = combo[combo["drug_a"].isin(valid) & combo["drug_b"].isin(valid)].copy()

    combo["nsc1"] = combo["drug_a"].map(drug_to_nsc).astype(int)
    combo["nsc2"] = combo["drug_b"].map(drug_to_nsc).astype(int)
    combo["conc1_M"] = combo["conc_a_uM"].astype(float) * 1e-6
    combo["conc2_M"] = combo["conc_b_uM"].astype(float) * 1e-6
    combo["percent_growth"] = 100.0 * (1.0 - combo["infection_reduction"].astype(float))
    combo["expected_growth"] = 100.0
    combo["score"] = 0.0
    combo["panel"] = "Antiviral"
    combo["cell_line"] = "HIV_HOS"

    out_cols = ["nsc1", "nsc2", "conc1_M", "conc2_M", "percent_growth",
                "expected_growth", "score", "panel", "cell_line"]
    combo_out = combo[out_cols]
    combo_out.to_parquet(OUT_DIR / "tan_almanac_format.parquet", index=False)
    print(f"\nwrote results/tan_almanac_format.parquet  ({len(combo_out)} rows, "
          f"{combo_out[['nsc1','nsc2']].drop_duplicates().shape[0]} pairs, "
          f"{len(set(combo_out['nsc1']) | set(combo_out['nsc2']))} drugs)")


if __name__ == "__main__":
    main()
