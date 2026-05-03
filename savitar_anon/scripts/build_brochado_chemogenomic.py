"""Build INDIGO-style chemogenomic profile fingerprints for Brochado drugs.

References
----------
- Nichols, R.J. et al. (2011) "Phenotypic landscape of a bacterial cell."
  Cell 144, 143-156. doi:10.1016/j.cell.2010.11.052.
  → 3,979 E. coli gene-deletion mutants × 324 chemical/stress treatments.
- Chandrasekaran, S. et al. (2016) "Chemogenomics and orthology-based design
  of antibiotic combination therapies." Mol Sys Biol 12, 872. doi:10.15252/msb.20156777.
  → INDIGO model. Predicts antibiotic combination outcomes from chemogenomic
    profile similarity. Implemented in INDIGOpy
    (https://github.com/sriram-lab/INDIGOpy).

Each drug d has a chemogenomic profile y_d ∈ R^G (G = ~3979 genes), measured
as the fitness response of each gene-deletion mutant to drug d.

For drug-pair BO:
    profile(d_a, d_b) = OR-aggregate of profiles, then GIP-RBF on aggregates.
This re-uses our existing GIPPairKernel — same kernel form (Gaussian RBF on
profile distances, mean-norm bandwidth), different feature space (continuous
chemogenomic responses instead of binary target indicators).

Drugs missing chemogenomic profiles get all-zero rows (kernel falls back to
Hamming identity for those).

Output: results/brochado_chemogenomic_fp.parquet
    columns: drug_code, drug_nsc, fp_bits (float32 ndarray of length G)

The "fp_bits" column name is kept to match TanimotoPairKernel/GIPPairKernel
input contract; values are continuous.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INDIGO_XLSX = ROOT / "data" / "INDIGOpy" / "Archived" / "ecoli_sample_data.xlsx"
OUT_PATH = ROOT / "results" / "brochado_chemogenomic_fp.parquet"

# Manual fix-ups for drug name discrepancies (Brochado spelling → INDIGO spelling)
BROCHADO_TO_INDIGO = {
    "Clarithromycin": "CLARYTHROMYCIN",  # INDIGO has typo
    # add more as discovered
}


def normalize(name: str) -> str:
    return re.sub(r"\s+", "", str(name)).upper()


def main() -> None:
    print(f"reading {INDIGO_XLSX}")
    profiles = pd.read_excel(INDIGO_XLSX, sheet_name="profiles")
    print(f"profiles raw shape: {profiles.shape}")

    # First column is "Gene"; remaining are <DRUG>-<CONC> treatments
    gene_col = profiles.columns[0]
    treatment_cols = list(profiles.columns[1:])
    print(f"genes: {len(profiles)}; treatment columns: {len(treatment_cols)}")

    # Group treatment columns by drug (last "-N.N" is the dose)
    drug_to_cols: dict[str, list[str]] = {}
    for c in treatment_cols:
        s = str(c)
        m = re.match(r"^(.+)-([0-9.]+)$", s)
        if m and re.match(r"^[0-9.]+$", m.group(2)):
            drug = m.group(1).strip().upper()
            drug_to_cols.setdefault(drug, []).append(c)
        else:
            # Skip non-drug columns (e.g., environmental conditions like "16C")
            pass
    print(f"unique drugs in chemogenomic data: {len(drug_to_cols)}")

    # Build per-drug profile = mean across that drug's dose columns. NaN
    # entries (~0.4% of cells; failed measurements) are treated as 0 (no
    # response), matching INDIGO's missing-value handling convention.
    drug_to_profile: dict[str, np.ndarray] = {}
    for drug, cols in drug_to_cols.items():
        mat = profiles[cols].to_numpy(dtype=np.float32)
        mat = np.nan_to_num(mat, nan=0.0)
        drug_to_profile[drug] = mat.mean(axis=1)

    # Per-gene z-score across all drugs that have a profile. Stabilises kernel
    # behaviour: without this, raw fitness values vary in scale across genes
    # (some genes have wider response ranges), making the GIP bandwidth
    # mis-calibrated. Standardising puts each gene on equal footing.
    if drug_to_profile:
        all_profiles = np.stack(list(drug_to_profile.values()))
        mu = all_profiles.mean(axis=0)
        sd = all_profiles.std(axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        for k in drug_to_profile:
            drug_to_profile[k] = (drug_to_profile[k] - mu) / sd

    # Binarize each per-gene z-score: a drug "responds at" gene g iff |z| > 1
    # (gene-mutant fitness deviates by >1 SD from the cross-drug mean). This
    # turns each chemogenomic profile into a sparse binary "responsive-gene
    # set", analogous to INDIGO's discretised feature use, and allows the
    # standard PSD Tanimoto/Jaccard kernel to apply (continuous-RBF on the
    # 3979-D profiles produces ill-conditioned kernels in our small data).
    THRESHOLD = 1.0
    drug_to_bin: dict[str, np.ndarray] = {}
    for k, prof in drug_to_profile.items():
        drug_to_bin[k] = (np.abs(prof) > THRESHOLD).astype(np.float32)
    drug_to_profile = drug_to_bin
    if drug_to_profile:
        any_prof = next(iter(drug_to_profile.values()))
        sparsity = float(any_prof.mean())
        print(f"binarization: |z|>{THRESHOLD} -> avg fraction of responsive genes per drug "
              f"~ {np.mean([p.mean() for p in drug_to_profile.values()]):.3f}")

    # Map Brochado drugs (parsed pool order) to INDIGO codes
    fits = pd.read_parquet(ROOT / "results" / "brochado_hill_fits.parquet")
    fits = fits[fits["success"]].copy()
    code_to_nsc = dict(zip(fits["drug_code"], fits["nsc"].astype(int)))
    pool_drugs = sorted(fits["drug_code"].unique().tolist())

    norm_indigo = {normalize(d): d for d in drug_to_profile}

    # Profile dim after PCA (or original if no PCA happened)
    n_dims = next(iter(drug_to_profile.values())).shape[0] if drug_to_profile else len(profiles)
    rows = []
    n_matched = 0
    for code in pool_drugs:
        nsc = code_to_nsc.get(code)
        if nsc is None:
            continue
        # Try direct match (normalized), then BROCHADO_TO_INDIGO override
        norm = normalize(code)
        match_key = norm_indigo.get(norm)
        if match_key is None and code in BROCHADO_TO_INDIGO:
            match_key = norm_indigo.get(normalize(BROCHADO_TO_INDIGO[code]))
        # Substring match fallback (handles minor spelling drift)
        if match_key is None:
            for nk in norm_indigo:
                if nk == norm or nk.startswith(norm[:6]) or norm.startswith(nk[:6]):
                    match_key = nk
                    break
        if match_key is not None:
            indigo_name = norm_indigo[match_key]
            profile = drug_to_profile[indigo_name]
            n_matched += 1
        else:
            profile = np.zeros((n_dims,), dtype=np.float32)
        rows.append({"drug_code": code, "drug_nsc": int(nsc), "fp_bits": profile.astype(np.float32)})

    out = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nchemogenomic profiles built for {n_matched}/{len(out)} drugs "
          f"({100.0*n_matched/max(1,len(out)):.1f}%)")
    print(f"profile dim (after PCA): {n_dims}")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
