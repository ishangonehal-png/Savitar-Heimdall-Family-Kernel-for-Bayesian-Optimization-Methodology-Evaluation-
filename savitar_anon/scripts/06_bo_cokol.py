"""BO experiment on Cokol 2011 antifungal dataset.

Runs the same 5 methods used on ALMANAC (random, hamming, activity-Hamming,
Tanimoto, Heimdall) on the Cokol 12,800-candidate pool. One "cell line"
(S_cerevisiae) so the natural evaluation is multi-seed on a single pool.

Heimdall here = MonoFingerprintKernel (the original SD4H Heimdall) — same
kernel that worked on ALMANAC. The activity-gate inputs are the per-drug Hill
fits we just produced from Cokol monotherapy data.

Tanimoto baseline is skipped: Cokol's drugs are 3-letter codes, not NSCs,
and we don't have SDF chemistry files for them. Random + Hamming + Activity-
Hamming + Heimdall give us the meaningful comparisons.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.almanac_bo import make_combo_pool, make_factory
from src.bo_loop import run_bo_loop
from src.combo_kernel import MonoFingerprintKernel
from src.cokol_targets import build_target_fingerprint_tensor, coverage_summary


CELL_LINE      = "S_cerevisiae"
N_SEEDS        = 20
N_INIT         = 10
N_ITER         = 20
FIT_ITERS      = 30
FIT_LR         = 0.05
EMBED_DIM      = 8
INTERACTION_ORDER = 2
POOL_SUBSAMPLE = 4000  # match SD4H ALMANAC config

METHODS = [
    ("random",                   {"kind": "random"}),
    ("hamming+zero",             {"kind": "gp", "kernel_kind": "hamming",          "mean_kind": "zero"}),
    ("act_hamming+zero",         {"kind": "gp", "kernel_kind": "activity_hamming", "mean_kind": "zero"}),
    # GIP = Gaussian Interaction Profile kernel from van Laarhoven et al. 2011
    # Bioinformatics; the canonical published biology-aware drug-similarity
    # baseline (RBF on drug-target interaction profiles).
    ("gip+zero",                 {"kind": "gp", "kernel_kind": "gip",              "mean_kind": "zero"}),
    ("ours+zero",                {"kind": "gp", "kernel_kind": "ours",             "mean_kind": "zero"}),
]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("bo_cokol")

    out_dir = ROOT / "results"
    fits = pd.read_parquet(out_dir / "cokol_hill_fits.parquet")
    combo = pd.read_parquet(out_dir / "cokol_almanac_format.parquet")
    log.info("loaded Cokol: %d combo rows, %d drugs in fits", len(combo), len(fits))

    # Build the kernel once to extract the drug pool, then reuse the pool
    seed_kernel = MonoFingerprintKernel(
        fits, cell_line=CELL_LINE, n_drugs=2,
        embedding_dim=EMBED_DIM, interaction_order=INTERACTION_ORDER,
    )
    x_pool, y_pool, table = make_combo_pool(combo, CELL_LINE, seed_kernel)
    log.info("pool size: %d  oracle min y: %.3f", len(y_pool), float(y_pool.min().item()))

    # Build target-fingerprint tensor in NSC-pool order for the Target-Jaccard kernel.
    drug_codes = [
        fits.loc[fits["nsc"] == int(nsc), "drug_code"].iloc[0]
        for nsc in seed_kernel.nsc_pool.tolist()
    ]
    cov = coverage_summary(drug_codes)
    log.info(
        "target annotations: %d/%d drugs have curated targets (%d missing fall back to Hamming)",
        cov["n_with_targets"], cov["n_total"], cov["n_missing"],
    )
    if cov["missing_codes"]:
        log.info("  missing codes: %s", cov["missing_codes"])
    target_fingerprints = build_target_fingerprint_tensor(drug_codes)

    if POOL_SUBSAMPLE is not None and len(x_pool) > POOL_SUBSAMPLE:
        sub_rng = np.random.default_rng(13)
        sub_idx = np.sort(sub_rng.choice(len(x_pool), size=POOL_SUBSAMPLE, replace=False))
        x_pool = x_pool[torch.tensor(sub_idx, dtype=torch.long)]
        y_pool = y_pool[torch.tensor(sub_idx, dtype=torch.long)]
        log.info("subsampled to %d, new oracle: %.3f", len(y_pool), float(y_pool.min().item()))

    rows: list[dict] = []
    summary_rows: list[dict] = []
    t_total = time.time()

    for method_name, cfg in METHODS:
        for seed in range(N_SEEDS):
            t0 = time.time()
            if cfg["kind"] == "random":
                rng = np.random.default_rng(seed)
                idx_init = rng.choice(len(y_pool), size=N_INIT, replace=False)
                idx_picks = rng.choice(len(y_pool), size=N_ITER, replace=False)
                regret = []
                best = float("inf")
                for i in list(idx_init) + list(idx_picks):
                    y = float(y_pool[i].item())
                    best = min(best, y)
                    regret.append(best - float(y_pool.min().item()))
                trace_regret = regret
            else:
                factory_kwargs = {}
                if cfg["kernel_kind"] in ("target_jaccard", "gip"):
                    factory_kwargs["target_fingerprints"] = target_fingerprints
                factory = make_factory(
                    cfg["kernel_kind"], cfg["mean_kind"],
                    fits, cell_line=CELL_LINE, n_drugs=2,
                    embedding_dim=EMBED_DIM, interaction_order=INTERACTION_ORDER,
                    **factory_kwargs,
                )
                trace = run_bo_loop(
                    x_pool, y_pool, factory,
                    n_init=N_INIT, n_iter=N_ITER, seed=seed,
                    fit_iters=FIT_ITERS, fit_lr=FIT_LR,
                    method=method_name, verbose=False,
                )
                trace_regret = list(trace.regret)

            dt = time.time() - t0
            log.info("[%-18s seed=%d] final_regret=%6.3f  (%.1fs)",
                     method_name, seed, trace_regret[-1], dt)
            for step, r in enumerate(trace_regret):
                rows.append({
                    "method": method_name, "seed": seed,
                    "step": step, "regret": r,
                })
            summary_rows.append({
                "method": method_name, "seed": seed,
                "final_regret": trace_regret[-1], "wall_time_s": dt,
            })

    log.info("total wall time: %.1fs", time.time() - t_total)
    df = pd.DataFrame(rows)
    sumr = pd.DataFrame(summary_rows)
    df.to_parquet(out_dir / "bo_cokol.parquet", index=False)
    sumr.to_parquet(out_dir / "bo_cokol_perseed.parquet", index=False)
    log.info("wrote bo_cokol*.parquet")

    # Aggregate summary
    print()
    print("=== Cokol final regret (mean ± std over %d seeds) ===" % N_SEEDS)
    g = sumr.groupby("method")["final_regret"].agg(["mean", "std", "min", "max", "median"])
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
