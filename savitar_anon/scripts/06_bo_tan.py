"""BO experiment on Tan et al. 2012 HIV antiviral drug-pair dataset.

Reference: Tan, Hu, Luquette et al. (2012), "Systematic identification of
synergistic drug pairs targeting HIV." Nat Biotechnol 30, 1125-1130.

Dataset shape mirrors Cokol/ALMANAC after our converter:
  - 132 drugs, 112 pairs, 4,480 combo measurements (post Hill-filter)
  - 6×9 dose grid per pair (denser than ALMANAC's 3×3, like Cokol's 8×8)
  - "y" = 100 * (1 - HIV infection reduction); lower = more antiviral effect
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


CELL_LINE      = "HIV_HOS"
N_SEEDS        = 20
N_INIT         = 10
N_ITER         = 20
FIT_ITERS      = 30
FIT_LR         = 0.05
EMBED_DIM      = 8
INTERACTION_ORDER = 2
POOL_SUBSAMPLE = 4000

METHODS = [
    ("random",             {"kind": "random"}),
    ("hamming+zero",       {"kind": "gp", "kernel_kind": "hamming",          "mean_kind": "zero"}),
    ("act_hamming+zero",   {"kind": "gp", "kernel_kind": "activity_hamming", "mean_kind": "zero"}),
    # Chemistry-aware baseline: Tanimoto on Morgan ECFP4 (Ralaivola et al.
    # 2005, GAUCHE NeurIPS 2023). SMILES from PubChem; 122/133 drugs resolved.
    ("tanimoto+zero",      {"kind": "gp", "kernel_kind": "tanimoto",         "mean_kind": "zero"}),
    ("ours+zero",          {"kind": "gp", "kernel_kind": "ours",             "mean_kind": "zero"}),
]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("bo_tan")

    out_dir = ROOT / "results"
    fits = pd.read_parquet(out_dir / "tan_hill_fits.parquet")
    combo = pd.read_parquet(out_dir / "tan_almanac_format.parquet")
    log.info("loaded Tan HIV: %d combo rows, %d Hill fits", len(combo), len(fits))

    seed_kernel = MonoFingerprintKernel(
        fits, cell_line=CELL_LINE, n_drugs=2,
        embedding_dim=EMBED_DIM, interaction_order=INTERACTION_ORDER,
    )
    x_pool, y_pool, table = make_combo_pool(combo, CELL_LINE, seed_kernel)
    log.info("pool size: %d  oracle min y: %.3f", len(y_pool), float(y_pool.min().item()))

    # Build Morgan fingerprint tensor in the drug-pool order so chem Tanimoto
    # can be plugged in without going through the bundled NCI SDF path.
    morgan_df = pd.read_parquet(out_dir / "tan_morgan_fp.parquet")
    morgan_lookup = {int(r["drug_nsc"]): np.asarray(r["fp_bits"], dtype=np.float32)
                     for _, r in morgan_df.iterrows()}
    n_bits = next(iter(morgan_lookup.values())).shape[0] if morgan_lookup else 2048
    morgan_rows = []
    for nsc in seed_kernel.nsc_pool.tolist():
        morgan_rows.append(morgan_lookup.get(int(nsc), np.zeros((n_bits,), dtype=np.float32)))
    morgan_fingerprints = torch.from_numpy(np.stack(morgan_rows, axis=0))
    n_with_chem = int((morgan_fingerprints.sum(dim=-1) > 0).sum().item())
    log.info("Morgan FPs: %d / %d drugs have non-empty fingerprints",
             n_with_chem, morgan_fingerprints.shape[0])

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
                if cfg["kernel_kind"] == "tanimoto":
                    factory_kwargs["morgan_fingerprints"] = morgan_fingerprints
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
            summary_rows.append({
                "method": method_name, "seed": seed,
                "final_regret": trace_regret[-1], "wall_time_s": dt,
            })

    log.info("total wall time: %.1fs", time.time() - t_total)
    df = pd.DataFrame(rows)
    sumr = pd.DataFrame(summary_rows)
    df.to_parquet(out_dir / "bo_tan.parquet", index=False)
    sumr.to_parquet(out_dir / "bo_tan_perseed.parquet", index=False)
    log.info("wrote bo_tan*.parquet")

    print()
    print(f"=== Tan HIV final regret (mean ± std over {N_SEEDS} seeds) ===")
    g = sumr.groupby("method")["final_regret"].agg(["mean", "std", "min", "max", "median"])
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
