"""ALMANAC CSV loader.

Parses NCI-ALMANAC's ComboDrugGrowth_Nov2017.csv into two tidy tables:

  - monotherapy: one row per (drug, cell line, concentration, replicate)
  - combinations: one row per (drug pair, cell line, dose grid point, replicate)

Encoding notes (verified empirically from the file + ALMANAC Data Fields.docx):
  - Combo well: ConcIndex1 in {1,2,3} AND ConcIndex2 in {1,2,3}
  - Mono drug 1: ConcIndex1 in {1,2,3}, ConcIndex2 == 0, NSC2 empty
  - Mono drug 2: ConcIndex1 == 4, ConcIndex2 in {1,2,3}  (rare alternate)
  - Untreated control: ConcIndex1 == -1, ConcIndex2 == 0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# Columns we keep from the raw CSV. Drops plate/study/date/etc.
_KEEP_COLS = [
    "NSC1", "NSC2",
    "CONCINDEX1", "CONCINDEX2",
    "CONC1", "CONC2",
    "CONCUNIT1", "CONCUNIT2",
    "PERCENTGROWTH",
    "EXPECTEDGROWTH",
    "SCORE",
    "VALID",
    "PANEL", "CELLNAME",
]

# Explicit dtypes for memory efficiency. Pandas 2.x with PyArrow backend would
# be faster but we avoid optional deps.
_DTYPES = {
    "NSC1": "Int64",
    "NSC2": "Int64",
    "CONCINDEX1": "Int8",
    "CONCINDEX2": "Int8",
    "CONC1": "float32",
    "CONC2": "float32",
    "CONCUNIT1": "category",
    "CONCUNIT2": "category",
    "PERCENTGROWTH": "float32",
    "EXPECTEDGROWTH": "float32",
    "SCORE": "float32",
    "VALID": "category",
    "PANEL": "category",
    "CELLNAME": "category",
}


@dataclass
class AlmanacData:
    """Container for parsed ALMANAC tables."""

    monotherapy: pd.DataFrame  # cols: nsc, cell_line, panel, conc_M, percent_growth
    combinations: pd.DataFrame  # cols: nsc1, nsc2, cell_line, panel, conc1_M, conc2_M,
                                #       percent_growth, expected_growth, score
    drugs: list[int]
    cell_lines: list[str]

    def summary(self) -> str:
        return (
            f"ALMANAC: {len(self.drugs)} drugs, {len(self.cell_lines)} cell lines, "
            f"{len(self.monotherapy):,} mono rows, {len(self.combinations):,} combo rows"
        )


def load_almanac(
    csv_path: str | Path,
    *,
    valid_only: bool = True,
    molar_only: bool = True,
) -> AlmanacData:
    """Load and tidy the ALMANAC ComboDrugGrowth CSV.

    Args:
        csv_path: path to ComboDrugGrowth_Nov2017.csv.
        valid_only: keep only VALID=='Y' rows. Default True.
        molar_only: keep only rows where the relevant CONCUNIT is 'M' (Molar).
            ALMANAC also includes a small number of ug/mL rows; mixing units
            would corrupt Hill-curve fits.

    Returns:
        AlmanacData with monotherapy and combinations tables.
    """
    csv_path = Path(csv_path)
    log.info("Reading %s", csv_path)

    df = pd.read_csv(
        csv_path,
        usecols=_KEEP_COLS,
        dtype=_DTYPES,
        engine="c",
        low_memory=False,
    )
    log.info("Loaded %d raw rows", len(df))

    if valid_only:
        df = df[df["VALID"] == "Y"]
        log.info("After VALID filter: %d rows", len(df))

    # Identify row types.
    is_combo = (df["CONCINDEX1"].isin([1, 2, 3])) & (df["CONCINDEX2"].isin([1, 2, 3]))
    is_mono1 = (df["CONCINDEX1"].isin([1, 2, 3])) & (df["CONCINDEX2"] == 0) & (df["NSC2"].isna())
    is_mono2 = (df["CONCINDEX1"] == 4) & (df["CONCINDEX2"].isin([1, 2, 3]))

    # ---- Monotherapy ----
    mono1 = df.loc[is_mono1, ["NSC1", "CONC1", "CONCUNIT1", "PERCENTGROWTH", "PANEL", "CELLNAME"]].copy()
    mono1 = mono1.rename(columns={
        "NSC1": "nsc", "CONC1": "conc", "CONCUNIT1": "unit",
        "PERCENTGROWTH": "percent_growth", "PANEL": "panel", "CELLNAME": "cell_line",
    })
    mono2 = df.loc[is_mono2, ["NSC2", "CONC2", "CONCUNIT2", "PERCENTGROWTH", "PANEL", "CELLNAME"]].copy()
    mono2 = mono2.rename(columns={
        "NSC2": "nsc", "CONC2": "conc", "CONCUNIT2": "unit",
        "PERCENTGROWTH": "percent_growth", "PANEL": "panel", "CELLNAME": "cell_line",
    })
    mono = pd.concat([mono1, mono2], ignore_index=True)

    if molar_only:
        before = len(mono)
        mono = mono[mono["unit"].astype(str).str.upper() == "M"]
        log.info("Mono after Molar filter: %d (dropped %d non-M)", len(mono), before - len(mono))

    # Drop unit column, drop NaN rows, drop NaN response, normalize
    mono = mono.drop(columns=["unit"]).dropna(subset=["nsc", "conc", "percent_growth"])
    mono["nsc"] = mono["nsc"].astype("int32")
    mono["conc"] = mono["conc"].astype("float32")
    mono["percent_growth"] = mono["percent_growth"].astype("float32")
    mono["cell_line"] = mono["cell_line"].astype(str).str.strip()
    mono["panel"] = mono["panel"].astype(str).str.strip()
    mono = mono.rename(columns={"conc": "conc_M"})
    mono = mono.reset_index(drop=True)

    # ---- Combinations ----
    combo = df.loc[is_combo, [
        "NSC1", "NSC2", "CONC1", "CONC2", "CONCUNIT1", "CONCUNIT2",
        "PERCENTGROWTH", "EXPECTEDGROWTH", "SCORE", "PANEL", "CELLNAME",
    ]].copy()
    combo = combo.rename(columns={
        "NSC1": "nsc1", "NSC2": "nsc2",
        "CONC1": "conc1", "CONC2": "conc2",
        "CONCUNIT1": "unit1", "CONCUNIT2": "unit2",
        "PERCENTGROWTH": "percent_growth",
        "EXPECTEDGROWTH": "expected_growth",
        "SCORE": "score",
        "PANEL": "panel", "CELLNAME": "cell_line",
    })
    if molar_only:
        before = len(combo)
        m = (combo["unit1"].astype(str).str.upper() == "M") & (combo["unit2"].astype(str).str.upper() == "M")
        combo = combo[m]
        log.info("Combo after Molar filter: %d (dropped %d non-M)", len(combo), before - len(combo))
    combo = combo.drop(columns=["unit1", "unit2"]).dropna(subset=["nsc1", "nsc2", "conc1", "conc2", "percent_growth"])
    combo["nsc1"] = combo["nsc1"].astype("int32")
    combo["nsc2"] = combo["nsc2"].astype("int32")
    combo["conc1"] = combo["conc1"].astype("float32")
    combo["conc2"] = combo["conc2"].astype("float32")
    combo["percent_growth"] = combo["percent_growth"].astype("float32")
    combo["expected_growth"] = combo["expected_growth"].astype("float32")
    combo["score"] = combo["score"].astype("float32")
    combo["cell_line"] = combo["cell_line"].astype(str).str.strip()
    combo["panel"] = combo["panel"].astype(str).str.strip()
    combo = combo.rename(columns={"conc1": "conc1_M", "conc2": "conc2_M"})
    combo = combo.reset_index(drop=True)

    drugs = sorted(set(mono["nsc"].unique()) | set(combo["nsc1"].unique()) | set(combo["nsc2"].unique()))
    cell_lines = sorted(set(mono["cell_line"].unique()) | set(combo["cell_line"].unique()))

    out = AlmanacData(
        monotherapy=mono,
        combinations=combo,
        drugs=[int(d) for d in drugs],
        cell_lines=cell_lines,
    )
    log.info(out.summary())
    return out


def replicate_means(mono: pd.DataFrame) -> pd.DataFrame:
    """Average percent_growth across replicates for each (nsc, cell_line, conc_M).

    ALMANAC has multiple replicates per (drug, cell, dose). For Hill-curve fitting
    it's cleaner to fit on replicate means rather than weight raw replicates equally.
    """
    g = mono.groupby(["nsc", "cell_line", "conc_M"], observed=True, as_index=False).agg(
        percent_growth=("percent_growth", "mean"),
        n_replicates=("percent_growth", "count"),
    )
    return g
