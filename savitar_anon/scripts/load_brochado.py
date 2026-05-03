"""Load Brochado et al. 2018 (Nature) antibacterial drug-pair screen.

Reference
---------
Brochado, Telzerow, Bobonis, Banzhaf, Mateus, Selkrig, Huth, Bassler, Beas,
Galardini, Joffroy, Klein, Stockum, Pieper, Gross, Kirschner, Banaszek,
Banaszek, Beas, Bischoff, ...; "Species-specific activity of antibacterial
drug combinations from in vitro screens in three human pathogens." Nature
559, 259-263 (2018). DOI: 10.1038/s41586-018-0278-9.

Dataset
-------
Supplementary File 9: time-resolved screen on 2 E. coli strains (Ecoli_BW
and Ecoli_iAi1), 74 query drugs × 3 doses × ~3 reps, ~64 column drugs ×
3 doses × ~3 reps, ~14,000 rows of (Strain, Query, Time, fitness1...384).

Pipeline:
    Pivot wide -> long (drug, dose, rep, time, fitness)
    Take last timepoint per (Query, ColumnDrug, replicates)
    Average replicates
    Monotherapy = rows with Query == "Control rep N", giving each column
        drug's mono dose-response
    Combination = Query!=Control rows, giving (Query, Column) drug pairs

Outputs:
    results/brochado_combo.parquet (drug_a, drug_b, dose_a_idx, dose_b_idx, fitness)
    results/brochado_mono.parquet  (drug, dose_idx, fitness)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "brochado2018" / "2017-05-06174D-s4"
OUT_DIR = ROOT / "results"

COL_PATTERN = re.compile(r"^([A-Za-z][A-Za-z0-9_/\-+]+(?:\s+[A-Za-z][A-Za-z0-9_/\-+]+)*)\s+(\d+)\s+rep\s+(\d+)$")
QUERY_PATTERN = COL_PATTERN  # same format


def parse_label(s: str) -> tuple[str | None, int | None, int | None]:
    """'DrugName 2 rep 3' -> ('DrugName', 2, 3); 'Control rep 1' -> ('Control', 0, 1)."""
    if not isinstance(s, str):
        return None, None, None
    if s.startswith("Control"):
        # 'Control rep N'
        m = re.match(r"Control\s+rep\s+(\d+)", s)
        if m:
            return "Control", 0, int(m.group(1))
    m = COL_PATTERN.match(s)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3))
    return None, None, None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = DATA_DIR / "Supplementary File 9.txt"
    print(f"reading {src}")
    df = pd.read_csv(src, sep="\t")
    print(f"shape: {df.shape}; strains: {df['Strain'].unique().tolist()}")

    # Focus on Ecoli_BW
    df = df[df["Strain"] == "Ecoli_BW"].copy()
    print(f"Ecoli_BW rows: {len(df)}")

    # Pivot to long (one row per Strain, Query, time, column)
    meta_cols = ["Strain", "Query", "Time_h"]
    val_cols = [c for c in df.columns if c not in meta_cols]
    long = df.melt(id_vars=meta_cols, value_vars=val_cols,
                   var_name="col_label", value_name="fitness")
    long = long.dropna(subset=["fitness"])
    print(f"long rows: {len(long)}")

    # Parse labels
    qparts = long["Query"].apply(parse_label)
    long["q_drug"] = [t[0] for t in qparts]
    long["q_dose"] = [t[1] for t in qparts]
    long["q_rep"] = [t[2] for t in qparts]
    cparts = long["col_label"].apply(parse_label)
    long["c_drug"] = [t[0] for t in cparts]
    long["c_dose"] = [t[1] for t in cparts]
    long["c_rep"] = [t[2] for t in cparts]
    long = long.dropna(subset=["q_drug", "c_drug"])
    print(f"after label parse: {len(long)} rows")

    # For each (q_drug, q_dose, c_drug, c_dose), take the last available time.
    # We accept replicates; average across q_rep × c_rep at the last time per group.
    # Use largest Time_h available per (q_drug, q_dose, q_rep, c_drug, c_dose, c_rep)
    last_idx = long.groupby(
        ["q_drug", "q_dose", "q_rep", "c_drug", "c_dose", "c_rep"], observed=True
    )["Time_h"].idxmax()
    end = long.loc[last_idx].copy()
    print(f"endpoint rows: {len(end)}")

    # Average replicates: groupby (q_drug, q_dose, c_drug, c_dose) -> mean fitness
    grouped = end.groupby(
        ["q_drug", "q_dose", "c_drug", "c_dose"], observed=True
    )["fitness"].agg(["mean", "count"]).reset_index()
    grouped = grouped.rename(columns={"mean": "fitness", "count": "n_reps"})
    print(f"unique (q_drug, q_dose, c_drug, c_dose) rows: {len(grouped)}")

    # Split mono vs combo
    mono = grouped[grouped["q_drug"] == "Control"].copy()
    mono = mono[["c_drug", "c_dose", "fitness", "n_reps"]].rename(
        columns={"c_drug": "drug", "c_dose": "dose_idx"})
    print(f"mono rows: {len(mono)}; unique drugs in mono: {mono['drug'].nunique()}")

    combo = grouped[grouped["q_drug"] != "Control"].copy()
    combo = combo.rename(columns={"q_drug": "drug_a", "c_drug": "drug_b",
                                  "q_dose": "dose_a_idx", "c_dose": "dose_b_idx"})
    combo = combo[["drug_a", "drug_b", "dose_a_idx", "dose_b_idx", "fitness", "n_reps"]]
    # Pair canonicalisation: smaller drug name first
    a = np.minimum(combo["drug_a"], combo["drug_b"])
    b = np.maximum(combo["drug_a"], combo["drug_b"])
    swap = combo["drug_a"] > combo["drug_b"]
    da = np.where(swap, combo["dose_b_idx"], combo["dose_a_idx"])
    db = np.where(swap, combo["dose_a_idx"], combo["dose_b_idx"])
    combo = combo.assign(drug_a=a, drug_b=b, dose_a_idx=da, dose_b_idx=db)
    # Average duplicates that appeared in both query/column orientations
    combo = combo.groupby(["drug_a", "drug_b", "dose_a_idx", "dose_b_idx"], as_index=False)["fitness"].mean()
    print(f"combo rows after canonicalisation: {len(combo)}; unique pairs: "
          f"{combo[['drug_a','drug_b']].drop_duplicates().shape[0]}")
    print()
    print("combo head:")
    print(combo.head(8).to_string(index=False))

    combo.to_parquet(OUT_DIR / "brochado_combo.parquet", index=False)
    mono.to_parquet(OUT_DIR / "brochado_mono.parquet", index=False)
    print(f"\nwrote {OUT_DIR/'brochado_combo.parquet'} ({len(combo)} rows)")
    print(f"wrote {OUT_DIR/'brochado_mono.parquet'} ({len(mono)} rows)")


if __name__ == "__main__":
    main()
