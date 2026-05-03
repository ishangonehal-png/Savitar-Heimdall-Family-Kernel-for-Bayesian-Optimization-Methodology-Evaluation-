"""Curate SMILES for Tan 2012 HIV drugs via PubChem PUG-REST.

For each drug in `tan_hill_fits.parquet`, query PubChem by name and pull the
canonical SMILES. Drugs that fail name resolution get an empty SMILES; the
downstream TanimotoPairKernel falls back to Hamming identity for those.

Output: results/tan_smiles.csv
    columns: drug_code, smiles, source

PubChem rate-limit etiquette: max 5 req/sec, sleep 0.25s between calls.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "tan_smiles.csv"
_CURL = shutil.which("curl") or "/usr/bin/curl"


def _pubchem_smiles_by_name(name: str, timeout: float = 8.0) -> str | None:
    """Look up canonical SMILES from PubChem REST API by drug name.

    Uses curl rather than urllib because Python's SSL config on this machine
    rejects PubChem's certificate chain (self-signed in chain). Returns the
    SMILES string, or None on miss / network error.
    """
    name_q = urllib.parse.quote(name)
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{name_q}/property/ConnectivitySMILES/JSON"
    )
    try:
        result = subprocess.run(
            [_CURL, "-sL", "--max-time", str(int(timeout)), url],
            capture_output=True, text=True, timeout=timeout + 2,
        )
    except Exception:
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        payload = json.loads(result.stdout)
        props = payload["PropertyTable"]["Properties"]
        if props:
            return props[0].get("ConnectivitySMILES")
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        pass
    return None


def main() -> None:
    fits = pd.read_parquet(ROOT / "results" / "tan_hill_fits.parquet")
    drug_codes = sorted(fits[fits["success"]]["drug_code"].unique().tolist())
    print(f"querying PubChem for {len(drug_codes)} drugs...")

    rows = []
    n_hit = 0
    for i, code in enumerate(drug_codes):
        smiles = _pubchem_smiles_by_name(code)
        if smiles:
            n_hit += 1
        rows.append({"drug_code": code, "smiles": smiles or "", "source": "pubchem_name"})
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(drug_codes)}: hit={n_hit}")
        time.sleep(0.25)  # PubChem rate-limit etiquette

    out = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"\nfinal: {n_hit}/{len(drug_codes)} resolved  ({100.0*n_hit/len(drug_codes):.1f}%)")
    print(f"wrote {OUT_PATH}")
    print()
    missing = out[out["smiles"] == ""]["drug_code"].tolist()
    if missing:
        print(f"missing ({len(missing)}): {missing[:20]}{'...' if len(missing)>20 else ''}")


if __name__ == "__main__":
    main()
