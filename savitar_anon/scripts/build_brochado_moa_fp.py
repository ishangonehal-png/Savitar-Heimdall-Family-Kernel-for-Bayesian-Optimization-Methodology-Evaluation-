"""Build per-drug Mode-of-Action (MoA) class fingerprints for Brochado 2018.

Reference
---------
Brochado et al. 2018 (Nature, doi:10.1038/s41586-018-0278-9), Supplementary
Table 1, "All drugs used in the screen. Drug categories, targeted cellular
process, use and abbreviations ... are listed."

Each drug gets a binary fingerprint of length T = (# drug categories) +
(# cellular processes) — i.e., one bit per published MoA class membership.
The resulting (D, T) tensor plugs into TanimotoPairKernel exactly the way
Morgan ECFP4 fingerprints do for chemistry-aware Tanimoto, giving us:

    MoA-class Jaccard kernel = TanimotoPair on Brochado MoA-binary fingerprints

This is the antibacterial-domain analog of:
    - Tanimoto chem (ALMANAC, Tan): Morgan ECFP4 features
    - GIP biology (Cokol):           drug-target gene profiles
The MoA classification is itself published in Brochado 2018 and used by them
for analysis; reusing it as a kernel feature space is a faithful, cited use.

Output: results/brochado_moa_fp.parquet
    columns: drug_code, drug_nsc, fp_bits (uint8 ndarray of length T)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "brochado_moa_fp.parquet"


def main() -> None:
    moa = pd.read_csv(ROOT / "data" / "brochado2018" / "drug_moa.csv")
    fits = pd.read_parquet(ROOT / "results" / "brochado_hill_fits.parquet")
    fits = fits[fits["success"]].copy()
    code_to_nsc = dict(zip(fits["drug_code"], fits["nsc"].astype(int)))

    # Build feature universe
    all_categories = sorted(moa["Category"].dropna().unique().tolist())
    all_processes = sorted(moa["Process"].dropna().unique().tolist())
    feature_names = [f"cat:{c}" for c in all_categories] + [f"proc:{p}" for p in all_processes]
    print(f"feature universe: {len(all_categories)} categories + {len(all_processes)} processes "
          f"= {len(feature_names)} binary MoA features")

    # Direct lookup by drug name (Brochado supp uses full names)
    moa_lookup = {row["Drug"]: (row["Category"], row["Process"]) for _, row in moa.iterrows()}

    # Pool drugs come from our parsed Brochado data (`drug_code`)
    pool_drugs = sorted(fits["drug_code"].unique().tolist())
    n_bits = len(feature_names)
    rows = []
    n_with_moa = 0
    for code in pool_drugs:
        # Brochado may store some names with extra whitespace or hyphens
        moa_entry = moa_lookup.get(code)
        if moa_entry is None:
            # Try fuzzy-ish match (case-insensitive, strip whitespace)
            for k, v in moa_lookup.items():
                if k.strip().lower() == str(code).strip().lower():
                    moa_entry = v
                    break
        nsc = code_to_nsc.get(code)
        if nsc is None:
            continue
        fp = np.zeros((n_bits,), dtype=np.uint8)
        if moa_entry is not None and not (pd.isna(moa_entry[0]) and pd.isna(moa_entry[1])):
            cat, proc = moa_entry
            if isinstance(cat, str) and not pd.isna(cat):
                idx = all_categories.index(cat)
                fp[idx] = 1
            if isinstance(proc, str) and not pd.isna(proc):
                idx = len(all_categories) + all_processes.index(proc)
                fp[idx] = 1
            n_with_moa += 1
        rows.append({"drug_code": code, "drug_nsc": int(nsc), "fp_bits": fp})

    out = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"MoA fingerprints: {n_with_moa}/{len(rows)} drugs have MoA classification "
          f"({100.0*n_with_moa/max(1,len(rows)):.1f}%)")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
