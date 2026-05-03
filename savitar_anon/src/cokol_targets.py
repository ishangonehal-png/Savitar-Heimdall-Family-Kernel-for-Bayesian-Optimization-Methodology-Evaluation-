"""Cokol 2011 drug -> yeast gene target mapping.

Curated from Cokol et al. 2011 Supplementary Table 1
(https://www.embopress.org/doi/10.1038/msb.2011.71). Each drug is mapped to
the set of S. cerevisiae genes whose protein products it targets / inhibits.

This is the analog of "Morgan ECFP4 fingerprints" for ALMANAC chemistry
baselines, but using a *biology-aware* feature space: drugs are similar if
their mechanism-of-action (yeast pathway) overlaps. The resulting Target-
Jaccard kernel is the natural domain baseline for antifungal drug-combo BO.

Drugs with empty target sets fall back to Hamming pair identity (matches the
Tanimoto kernel's behaviour for missing-chemistry drugs).
"""
from __future__ import annotations

from typing import Dict, Set, List, Iterable

import numpy as np
import torch


# Curated mapping. ~27 of 33 Cokol drugs have confident target annotations
# from Cokol Supp Table 1; the rest have empty sets (graceful Hamming fallback).
COKOL_DRUG_TARGETS: Dict[str, Set[str]] = {
    # Antifungal / antiproliferative — confident mappings
    "5FU": {"CDC21"},                                # 5-fluorouracil
    "AbA": {"AUR1"},                                 # Aureobasidin A
    "AmB": {"ERG11", "ERG28"},                       # Amphotericin B (sterol target)
    "Ani": {"HSC82", "HSP82"},                       # Ansamycin
    "Ben": {"TUB1", "TUB2", "TUB3"},                 # Benomyl (microtubule)
    "Bro": {"PYK1"},                                 # Bromopyruvate
    "Cal": {"GLC7"},                                 # Calyculin A
    "Clo": {"ERG11"},                                # Clotrimazole (azole)
    "Cyc": {"RPL28", "RPL41A", "RPL41B"},            # Cycloheximide (ribosome)
    "Dyc": {"ERG2", "ERG24"},                        # Dyclonine (sterol)
    "Fen": {"ERG2", "ERG24"},                        # Fenpropimorph
    "Hal": {"ERG2", "ERG24"},                        # Haloperidol
    "Hyg": {"HOC1"},                                 # Hygromycin
    "Lat": {"ACT1"},                                 # Latrunculin B (actin)
    "Lit": {"INM1", "MET22"},                        # Lithium
    "MMS": {"TOR2"},                                 # mAMSA (m-amsacrine)
    "Met": {"CDC21", "DFR1"},                        # Methotrexate
    "Myr": {"LCB1", "LCB2"},                         # Myriocin (sphingolipid)
    "Pen": {"PNT1"},                                 # Pentamidine
    "Qnn": {"TAT2"},                                 # Quinine
    "Rad": {"HSC82", "HSP82"},                       # Radicicol (HSP90)
    "Rap": {"TOR1", "TOR2"},                         # Rapamycin
    "Sta": {"PKC1"},                                 # Staurosporine
    "Tac": {"CNB1"},                                 # Tacrolimus (FK506)
    "Ter": {"ERG1"},                                 # Terbinafine (squalene epox.)
    "Tun": {"ALG7"},                                 # Tunicamycin (N-glycos.)
    "Wor": {"STT4"},                                 # Wortmannin (PI4K)
    # Ambiguous codes — left empty so they fall back to Hamming identity:
    # "C3P", "Can", "Chl", "Cis", "Qmy", "Tam"
}


def build_target_fingerprint_tensor(
    drug_codes: List[str],
    code_to_targets: Dict[str, Set[str]] | None = None,
) -> torch.Tensor:
    """Return (D, G) binary tensor: rows = drugs (in given order), cols = genes.

    Args:
        drug_codes: ordered list of drug codes (matches HeimdallKernel pool).
        code_to_targets: drug -> target gene set; defaults to COKOL_DRUG_TARGETS.

    Returns:
        Float32 tensor of shape (D, G) with 0/1 entries.
    """
    table = code_to_targets if code_to_targets is not None else COKOL_DRUG_TARGETS
    # Universe of genes: union over all drugs we know about
    all_genes = sorted({g for genes in table.values() for g in genes})
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    fp = np.zeros((len(drug_codes), len(all_genes)), dtype=np.float32)
    for i, code in enumerate(drug_codes):
        for g in table.get(code, ()):
            j = gene_to_idx[g]
            fp[i, j] = 1.0
    return torch.from_numpy(fp)


def coverage_summary(drug_codes: Iterable[str]) -> dict:
    """Report how many drugs have target annotations for diagnostics."""
    drug_codes = list(drug_codes)
    n_total = len(drug_codes)
    n_with_targets = sum(1 for c in drug_codes if COKOL_DRUG_TARGETS.get(c))
    missing = [c for c in drug_codes if not COKOL_DRUG_TARGETS.get(c)]
    return {
        "n_total": n_total,
        "n_with_targets": n_with_targets,
        "n_missing": n_total - n_with_targets,
        "missing_codes": missing,
    }
