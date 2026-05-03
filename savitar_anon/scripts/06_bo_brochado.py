"""BO sweep on Brochado 2018 E. coli BW antibacterial drug-pair pool.

Note on data limits: Brochado's screen used only 3 sub-MIC dose levels per
drug, so Hill fits are degenerate (R² < 0 for most drugs). Heimdall's
activity gate degenerates accordingly. This is an honest stress test of
whether the CP-tensor structure helps without an informative dose gate.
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


CELL_LINE      = "Ecoli_BW"
N_SEEDS        = 20
N_INIT         = 10
N_ITER         = 20
FIT_ITERS      = 30
FIT_LR         = 0.05
EMBED_DIM      = 8
INTERACTION_ORDER = 2
POOL_SUBSAMPLE = 4000

METHODS = [
    ("random",                {"kind": "random"}),
    ("hamming+zero",          {"kind": "gp", "kernel_kind": "hamming",          "mean_kind": "zero"}),
    ("act_hamming+zero",      {"kind": "gp", "kernel_kind": "activity_hamming", "mean_kind": "zero"}),
    # INDIGO-style chemogenomic similarity: GIP-RBF on chemogenomic profile
    # vectors from Nichols 2011 / Chandrasekaran 2016. Drugs without a
    # chemogenomic profile fall back to Hamming identity.
    ("chemogenomic+zero",     {"kind": "gp", "kernel_kind": "gip",              "mean_kind": "zero"}),
    ("ours+zero",             {"kind": "gp", "kernel_kind": "ours",             "mean_kind": "zero"}),
]


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("bo_brochado")

    out_dir = ROOT / "results"
    fits = pd.read_parquet(out_dir / "brochado_hill_fits.parquet")
    combo = pd.read_parquet(out_dir / "brochado_almanac_format.parquet")
    log.info("loaded Brochado E.coli BW: %d combo rows, %d Hill fits", len(combo), len(fits))

    # For the chemogenomic-INDIGO baseline to be PSD, both drugs in every
    # pool entry must have a Nichols-2011 profile. Restrict the pool here so
    # all methods run head-to-head on the same chemogenomically-covered subset
    # (39 / 58 drugs, ~67% of the original pool).
    chem_df = pd.read_parquet(out_dir / "brochado_chemogenomic_fp.parquet")
    chem_covered = set(int(r["drug_nsc"]) for _, r in chem_df.iterrows()
                       if np.any(np.asarray(r["fp_bits"]) != 0))
    n_before = combo[["nsc1", "nsc2"]].drop_duplicates().shape[0]
    combo = combo[combo["nsc1"].isin(chem_covered) & combo["nsc2"].isin(chem_covered)]
    n_after = combo[["nsc1", "nsc2"]].drop_duplicates().shape[0]
    fits = fits[fits["nsc"].isin(chem_covered)].copy()
    log.info("restricted to chemogenomically-covered pairs: %d/%d pairs (%d/%d drugs)",
             n_after, n_before, len(chem_covered), 58)

    seed_kernel = MonoFingerprintKernel(
        fits, cell_line=CELL_LINE, n_drugs=2,
        embedding_dim=EMBED_DIM, interaction_order=INTERACTION_ORDER,
    )
    x_pool, y_pool, _ = make_combo_pool(combo, CELL_LINE, seed_kernel)
    log.info("pool size: %d  oracle min y: %.3f", len(y_pool), float(y_pool.min().item()))

    # Chemogenomic profile tensor in pool drug order (Nichols 2011 features)
    chem_df = pd.read_parquet(out_dir / "brochado_chemogenomic_fp.parquet")
    chem_lookup = {int(r["drug_nsc"]): np.asarray(r["fp_bits"], dtype=np.float32)
                   for _, r in chem_df.iterrows()}
    n_genes = next(iter(chem_lookup.values())).shape[0] if chem_lookup else 3979
    chem_rows = []
    for nsc in seed_kernel.nsc_pool.tolist():
        chem_rows.append(chem_lookup.get(int(nsc), np.zeros((n_genes,), dtype=np.float32)))
    chemogenomic_fp = torch.from_numpy(np.stack(chem_rows, axis=0))
    n_with_chem = int((chemogenomic_fp.abs().sum(dim=-1) > 0).sum().item())
    log.info("chemogenomic profiles available for %d / %d drugs (Nichols 2011)",
             n_with_chem, chemogenomic_fp.shape[0])

    if POOL_SUBSAMPLE is not None and len(x_pool) > POOL_SUBSAMPLE:
        sub_rng = np.random.default_rng(13)
        sub_idx = np.sort(sub_rng.choice(len(x_pool), size=POOL_SUBSAMPLE, replace=False))
        x_pool = x_pool[torch.tensor(sub_idx, dtype=torch.long)]
        y_pool = y_pool[torch.tensor(sub_idx, dtype=torch.long)]
        log.info("subsampled to %d, new oracle: %.3f", len(y_pool), float(y_pool.min().item()))

    rows: list[dict] = []
    summary_rows: list[dict] = []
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
                if cfg["kernel_kind"] == "gip":
                    factory_kwargs["target_fingerprints"] = chemogenomic_fp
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
                rows.append({"method": method_name, "seed": seed, "step": step, "regret": r})
            summary_rows.append({"method": method_name, "seed": seed,
                                 "final_regret": trace_regret[-1], "wall_time_s": dt})

    df = pd.DataFrame(rows)
    sumr = pd.DataFrame(summary_rows)
    df.to_parquet(out_dir / "bo_brochado.parquet", index=False)
    sumr.to_parquet(out_dir / "bo_brochado_perseed.parquet", index=False)

    print()
    print(f"=== Brochado E. coli BW final regret (mean ± std over {N_SEEDS} seeds) ===")
    g = sumr.groupby("method")["final_regret"].agg(["mean", "std", "min", "max", "median"])
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
