"""Phase-1 driver: load ALMANAC, average replicates, fit Hill curves, save.

Outputs (under ../results/):
    - almanac_mono.parquet   : tidy monotherapy table (per-replicate)
    - almanac_combo.parquet  : tidy combination table
    - hill_fits.parquet      : one row per (drug, cell line) with fitted Hill params + R^2

Run from the project root:
    python scripts/01_load_and_fit.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# Make `src` importable when running as a script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_almanac, replicate_means
from src.hill_fit import fit_all


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("phase1")

    csv_path = ROOT / "ComboDrugGrowth_Nov2017.csv"
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    t0 = time.time()
    log.info("=== Step 1: load ALMANAC CSV ===")
    data = load_almanac(csv_path)
    log.info(data.summary())
    log.info("Load time: %.1fs", time.time() - t0)

    log.info("=== Step 2: write tidy tables ===")
    data.monotherapy.to_parquet(out_dir / "almanac_mono.parquet", index=False)
    data.combinations.to_parquet(out_dir / "almanac_combo.parquet", index=False)
    log.info("Wrote %s and %s", out_dir / "almanac_mono.parquet", out_dir / "almanac_combo.parquet")

    log.info("=== Step 3: replicate means for Hill fits ===")
    mono_means = replicate_means(data.monotherapy)
    log.info("Replicate means: %d unique (drug, cell, dose) rows", len(mono_means))

    log.info("=== Step 4: fit Hill curves for every (drug, cell line) ===")
    t1 = time.time()
    fits = fit_all(mono_means)
    log.info("Hill fits: %d total in %.1fs", len(fits), time.time() - t1)

    fits.to_parquet(out_dir / "hill_fits.parquet", index=False)
    log.info("Wrote %s", out_dir / "hill_fits.parquet")

    log.info("=== Summary ===")
    n_total = len(fits)
    n_success = int(fits["success"].sum())
    n_fail = n_total - n_success
    log.info("Successful fits: %d / %d (%.1f%%)", n_success, n_total, 100 * n_success / n_total)
    if n_success > 0:
        log.info("R^2 quartiles (success only): %.3f / %.3f / %.3f",
                 fits.loc[fits["success"], "r2"].quantile(0.25),
                 fits.loc[fits["success"], "r2"].median(),
                 fits.loc[fits["success"], "r2"].quantile(0.75))
        log.info("R^2 >= 0.5: %d (%.1f%% of successes)",
                 int((fits.loc[fits["success"], "r2"] >= 0.5).sum()),
                 100 * (fits.loc[fits["success"], "r2"] >= 0.5).mean())
    log.info("Total time: %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
