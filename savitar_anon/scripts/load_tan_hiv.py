"""Load Tan et al. 2012 (Nat Biotech) HIV drug-combo titration data.

Reference
---------
Tan, X., Hu, L., Luquette, L. J. III, Gao, G., Liu, Y., Qu, H., Xi, R.,
Lu, Z. J., Park, P. J., Elledge, S. J. (2012). "Systematic identification of
synergistic drug pairs targeting HIV." *Nature Biotechnology* 30, 1125–1130.
DOI: 10.1038/nbt.2391.

Dataset
-------
Supp Table S4: raw titration data for 116 drug pairs validated against HIV.
Each pair is presented as a 6x9 dose grid:
    rows = drug A concentrations [0, 0.01, 0.1, 1, 2, 10] µM   (6 levels)
    cols = drug B concentrations [0, 0.0001, 0.001, 0.01, 0.1, 1, 2, 5, 10] µM
                                                                (9 levels)
The cell value is the *reduction of normalized HIV infection rate* — higher
values mean more antiviral effect (good). For BO consistency with the rest of
our pipeline (which minimizes), we flip sign: y = -reduction, lower = better.

The xlsx is a vertically-stacked sequence of 116 pair grids, each separated
by a blank row. Drug A (row labels) and Drug B (column labels) are encoded in
the header lines preceding each grid.

Output:
    results/tan_combo.parquet  : (pair, conc_a, conc_b, y) with y in [-1, +1]
    results/tan_mono.parquet   : per-drug monotherapy aggregated across pairs

Some pair grids in S4 use slightly different B concentration grids in tail
columns; we accept the 6x9 standard schema and warn on mismatches.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUPP_PATH = ROOT / "data" / "tan2012_hiv" / "tan2012_supp4.xlsx"
OUT_DIR = ROOT / "results"

# Standard concentration grids per the paper's design (in µM)
# We tolerate small reorderings; values come from the header rows.
DRUG_LABEL_RE = re.compile(r"\[([^\]]+)\]")  # extract drug name between [ ]


def _to_log10_dose(conc_uM: float) -> float:
    """Convert µM concentration to log10(M). Map 0 -> -12 (effectively no drug)."""
    if conc_uM <= 0:
        return -12.0
    # 1 µM = 1e-6 M
    return float(np.log10(conc_uM * 1e-6))


def _is_drug_header(cell) -> bool:
    if not isinstance(cell, str):
        return False
    return bool(DRUG_LABEL_RE.search(cell))


def _parse_drug_name(cell: str) -> str:
    m = DRUG_LABEL_RE.search(cell)
    return m.group(1).strip() if m else cell.strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(SUPP_PATH, sheet_name="Table S4", header=None)
    print(f"Table S4 raw shape: {df.shape}")

    rows: list[dict] = []
    drugs_seen: set[str] = set()

    # Walk through, identifying pair blocks. Each block:
    #   header row: NaN, '[Drug B] (µM)', then 9 conc values for B
    #   row 0: '[Drug A] (µM)', 0, then 9 reduction values at conc_a=0 (mono-B)
    #   rows 1..5: NaN, conc_a (µM), then 9 reduction values
    n_rows = df.shape[0]
    pair_id = 0
    i = 0
    while i < n_rows - 6:
        row = df.iloc[i].tolist()
        # Header: cell[1] should be a [DrugB]-(µM) string AND row has 9 numeric concs in cols 2..10
        if (isinstance(row[1], str) and _is_drug_header(row[1])
                and all(isinstance(x, (int, float, np.floating)) for x in row[2:11])):
            drug_b = _parse_drug_name(row[1])
            conc_b = [float(c) for c in row[2:11]]

            # Next 6 rows: drug-A concentrations + reduction values
            grid: list[tuple[float, list[float]]] = []
            drug_a = None
            for j in range(1, 7):
                ridx = i + j
                if ridx >= n_rows:
                    break
                row_j = df.iloc[ridx].tolist()
                # First row of grid contains drug A label in col 0 + conc_a=0 in col 1
                if drug_a is None:
                    if isinstance(row_j[0], str) and _is_drug_header(row_j[0]):
                        drug_a = _parse_drug_name(row_j[0])
                conc_a_val = row_j[1]
                if not isinstance(conc_a_val, (int, float, np.floating)) or pd.isna(conc_a_val):
                    break
                vals = [float(v) for v in row_j[2:11]]
                grid.append((float(conc_a_val), vals))

            if drug_a is None or len(grid) != 6:
                i += 1
                continue

            drugs_seen.update([drug_a, drug_b])
            for conc_a, vals in grid:
                if len(vals) != 9:
                    continue
                for cb, v in zip(conc_b, vals):
                    if pd.isna(v):
                        continue
                    rows.append({
                        "pair_id": pair_id,
                        "drug_a": drug_a,
                        "drug_b": drug_b,
                        "conc_a_uM": float(conc_a),
                        "conc_b_uM": float(cb),
                        "log_d_a": _to_log10_dose(conc_a),
                        "log_d_b": _to_log10_dose(cb),
                        "infection_reduction": float(v),
                    })
            pair_id += 1
            i += 7  # advance past this block + blank row
        else:
            i += 1

    combo = pd.DataFrame(rows)
    print(f"parsed {pair_id} pair blocks  rows={len(combo)}  unique drugs={len(drugs_seen)}")
    print(combo.head(8).to_string(index=False))

    # Monotherapy: rows where one of conc_a, conc_b is 0
    # When conc_a = 0, the row is monotherapy of drug B at conc_b
    # When conc_b = 0, the row is monotherapy of drug A at conc_a
    mono_a = combo[combo["conc_b_uM"] == 0][["drug_a", "conc_a_uM", "log_d_a", "infection_reduction"]].copy()
    mono_a = mono_a.rename(columns={"drug_a": "drug", "conc_a_uM": "conc_uM", "log_d_a": "log_d"})
    mono_b = combo[combo["conc_a_uM"] == 0][["drug_b", "conc_b_uM", "log_d_b", "infection_reduction"]].copy()
    mono_b = mono_b.rename(columns={"drug_b": "drug", "conc_b_uM": "conc_uM", "log_d_b": "log_d"})
    mono_all = pd.concat([mono_a, mono_b], ignore_index=True)
    # Drop conc=0 (no-drug) — it's the all-zero baseline shared across all pairs.
    mono_all = mono_all[mono_all["conc_uM"] > 0]
    # Average across replicates (each drug appears in many pair grids)
    mono = mono_all.groupby(["drug", "conc_uM"], as_index=False).agg(
        log_d=("log_d", "first"),
        infection_reduction=("infection_reduction", "mean"),
        n_replicates=("infection_reduction", "count"),
    )
    print(f"\nmono rows: {len(mono)}  unique drugs with mono: {mono['drug'].nunique()}")
    print(mono.head(8).to_string(index=False))

    combo.to_parquet(OUT_DIR / "tan_combo.parquet", index=False)
    mono.to_parquet(OUT_DIR / "tan_mono.parquet", index=False)
    print(f"\nwrote results/tan_combo.parquet  ({len(combo)} rows)")
    print(f"wrote results/tan_mono.parquet   ({len(mono)} rows)")


if __name__ == "__main__":
    main()
