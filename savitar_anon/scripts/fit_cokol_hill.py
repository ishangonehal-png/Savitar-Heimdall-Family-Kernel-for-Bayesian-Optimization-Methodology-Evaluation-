"""Fit 4-parameter Hill curves on Cokol 2011 monotherapy data.

Output: `results/cokol_hill_fits.parquet` with the same column layout as
`results/hill_fits.parquet` (ALMANAC), so downstream code (HeimdallKernel,
combo BO) can consume it identically.

Cokol-specific notes
--------------------
- ALMANAC's "cell_line" axis -> Cokol has only one organism (S. cerevisiae). We
  use the constant string "S_cerevisiae" so per-drug fits are keyed on
  (drug, "S_cerevisiae").
- ALMANAC's drug ID is NSC integer -> Cokol uses 3-letter drug codes. We assign
  synthetic NSC-style integer IDs (drug_idx) for compatibility with downstream
  code, and persist the (drug_code -> drug_idx) mapping in the parquet for
  inspection.
- ALMANAC's dose is log10(Molar) -> Cokol uses dose index 0-7 (no drug -> max
  dose). The Hill fit operates on a synthetic log-dose axis:
        log_dose_proxy = -8 + dose_idx * log10(2)
  This makes the fits comparable in shape to ALMANAC fits but the absolute EC50
  values are arbitrary; only the dose ranking matters for BO.
- ALMANAC's percent_growth is in [0, ~100] -> Cokol's growth_fraction is in
  [0, ~1.5]. We multiply by 100 to match.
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
    mono = pd.read_parquet(OUT_DIR / "cokol_mono.parquet")
    print(f"loaded {len(mono)} mono rows, {mono['drug'].nunique()} drugs")

    # Synthetic concentration: 10^(-8 + dose_idx * log10(2)) M
    # NB: fit_all expects raw `conc_M`, not log-conc. fit_one applies log10 internally.
    mono = mono.copy()
    mono["conc_M"] = np.power(10.0, -8.0 + mono["dose_idx"].astype(float) * np.log10(2.0))
    mono["percent_growth"] = mono["growth_fraction"].astype(float) * 100.0

    # Synthetic NSC IDs: enumerate drugs and assign integer codes
    drug_codes = sorted(mono["drug"].unique().tolist())
    drug_to_nsc = {code: 900000 + i for i, code in enumerate(drug_codes)}
    mono["nsc"] = mono["drug"].map(drug_to_nsc).astype(int)
    mono["cell_line"] = "S_cerevisiae"

    # fit_all expects columns [nsc, cell_line, conc_M, percent_growth]
    fit_input = mono[["nsc", "cell_line", "conc_M", "percent_growth"]]
    fits = fit_all(fit_input, min_points=4)
    fits["drug_code"] = fits["nsc"].map({v: k for k, v in drug_to_nsc.items()})
    n_ok = int(fits["success"].sum())
    print(f"fit success: {n_ok}/{len(fits)}")

    out_path = OUT_DIR / "cokol_hill_fits.parquet"
    fits.to_parquet(out_path, index=False)
    print(f"wrote {out_path}")
    print()
    print(fits[["drug_code", "nsc", "e0", "emax", "log_ec50", "slope", "r2", "success"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
