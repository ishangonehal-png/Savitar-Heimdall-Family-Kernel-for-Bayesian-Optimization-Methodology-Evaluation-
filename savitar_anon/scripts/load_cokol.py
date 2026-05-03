"""Load Cokol et al. 2011 antifungal drug-pair data.

Dataset: 200 antifungal drug pairs assayed in S. cerevisiae over 24h.
Source: https://www.embopress.org/doi/10.1038/msb.2011.71 (Dataset 1)

Each file `<drugA>-<drugB>.txt` is a 96 × 64 matrix:
  - 96 rows = time points (15-min intervals over 24 h)
  - 64 cols = 8 × 8 dose-pair grid flattened (column-major)
        index = i_A * 8 + i_B, where i_A, i_B ∈ {0..7}
        i = 0  -> highest concentration, i = 7 -> no drug
        (drug-specific concentrations: serial 2-fold dilutions from per-drug IC25)

Output:
  results/cokol_combo.parquet  : one row per (pair, dose_a_idx, dose_b_idx) with
        endpoint OD595 + per-drug growth fraction relative to no-drug control.
  results/cokol_mono.parquet   : per (drug, dose_idx) monotherapy growth fraction
        (averaged across all pair files where that drug appears).

The loader is intentionally light on assumptions: we treat dose as a discrete
index 0–7 per drug. Hill curves can be fit on the index axis (log_dose proxy)
in a separate step.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cokol2011" / "Dataset"
OUT_DIR = ROOT / "results"


def _parse_filename(stem: str) -> tuple[str, str]:
    # Filenames are `<DrugA>-<DrugB>` (3-char codes)
    parts = stem.split("-")
    if len(parts) != 2:
        raise ValueError(f"unexpected filename format: {stem!r}")
    return parts[0], parts[1]


def _load_pair_endpoint(path: Path) -> np.ndarray:
    """Return endpoint OD595 (last time point) as an 8x8 matrix."""
    arr = np.loadtxt(path)             # shape (T, 64) typically T=96
    if arr.shape[1] != 64:
        raise ValueError(f"{path.name}: expected 64 cols, got {arr.shape[1]}")
    last = arr[-1]                     # (64,)
    return last.reshape(8, 8)          # rows = drug A doses, cols = drug B doses


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Skip README.txt and other non-pair files
    files = sorted(p for p in DATA_DIR.glob("*.txt") if p.stem.lower() != "readme")
    print(f"found {len(files)} pair files")

    combo_rows: list[dict] = []
    drug_names: set[str] = set()
    for f in files:
        drug_a, drug_b = _parse_filename(f.stem)
        drug_names.update([drug_a, drug_b])
        endpoint = _load_pair_endpoint(f)
        # Empirically (mean OD across 200 pairs at each corner):
        #   (0,0) -> 0.79 (no drug)        (0,7) -> 0.29 (drug B full)
        #   (7,0) -> 0.28 (drug A full)    (7,7) -> 0.12 (combo full)
        # Convention: index 0 = no drug, index 7 = highest concentration.
        no_drug_corner = endpoint[0, 0]
        if no_drug_corner <= 0:
            continue
        for i in range(8):
            for j in range(8):
                growth = endpoint[i, j] / no_drug_corner
                # Clip to [0, 1.5] to handle assay noise in low-dose region
                growth = float(min(max(growth, 0.0), 1.5))
                combo_rows.append({
                    "drug_a": drug_a,
                    "drug_b": drug_b,
                    "dose_a_idx": int(i),  # 0 = no drug, 7 = highest
                    "dose_b_idx": int(j),
                    "od595_endpoint": float(endpoint[i, j]),
                    "growth_fraction": growth,
                })

    combo = pd.DataFrame(combo_rows)
    print(f"combo rows: {len(combo)}  unique pairs: {combo[['drug_a','drug_b']].drop_duplicates().shape[0]}")
    print(f"unique drugs: {len(drug_names)}")
    print(f"combo head:\n{combo.head()}")

    # Monotherapy: rows where one of dose_a_idx, dose_b_idx is 0 (no drug applied)
    mono_a = combo[combo["dose_b_idx"] == 0][["drug_a", "dose_a_idx", "growth_fraction"]].copy()
    mono_a = mono_a.rename(columns={"drug_a": "drug", "dose_a_idx": "dose_idx"})
    mono_b = combo[combo["dose_a_idx"] == 0][["drug_b", "dose_b_idx", "growth_fraction"]].copy()
    mono_b = mono_b.rename(columns={"drug_b": "drug", "dose_b_idx": "dose_idx"})
    mono = pd.concat([mono_a, mono_b], ignore_index=True)
    # average across all pair files where this drug appears
    mono = mono.groupby(["drug", "dose_idx"], as_index=False)["growth_fraction"].mean()
    print(f"\nmono rows: {len(mono)}  unique drugs: {mono['drug'].nunique()}")

    combo_path = OUT_DIR / "cokol_combo.parquet"
    mono_path = OUT_DIR / "cokol_mono.parquet"
    combo.to_parquet(combo_path, index=False)
    mono.to_parquet(mono_path, index=False)
    print(f"\nwrote {combo_path}")
    print(f"wrote {mono_path}")


if __name__ == "__main__":
    main()
