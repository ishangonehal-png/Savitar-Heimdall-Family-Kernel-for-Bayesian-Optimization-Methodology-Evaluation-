"""Four-parameter Hill curve fitting for monotherapy dose-response data.

Hill model (in log10-concentration space for numerical stability):

    y(d) = E_0 + (E_max - E_0) / (1 + 10^((log_EC50 - log10(d)) * slope))

Parameters:
    E_0      : baseline response at d -> 0  (ALMANAC: ~100 = full growth, no drug effect)
    E_max    : response at saturating dose  (often ~0 or negative for cytotoxic drugs)
    log_EC50 : log10(M) of half-maximal effect concentration
    slope    : Hill slope (steepness; >0 for inhibitors of growth)

The four-tuple (E_max, log_EC50, slope, E_0) is the per-(drug, cell-line) fingerprint
used downstream by the combo kernel and mean function.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, OptimizeWarning

log = logging.getLogger(__name__)


@dataclass
class HillFit:
    """Result of one Hill fit. nan parameters indicate fit failure."""
    nsc: int
    cell_line: str
    e0: float
    emax: float
    log_ec50: float
    slope: float
    r2: float
    n_points: int
    success: bool
    message: str = ""

    def fingerprint(self) -> np.ndarray:
        """Return the 4-vector e_i = (Emax, log_EC50, slope, E_0)."""
        return np.array([self.emax, self.log_ec50, self.slope, self.e0], dtype=np.float32)


def hill_fn(log_d: np.ndarray, e0: float, emax: float, log_ec50: float, slope: float) -> np.ndarray:
    """Four-parameter Hill function evaluated at log10-doses.

    Args:
        log_d: log10 concentration in Molar.
        e0, emax, log_ec50, slope: Hill parameters.

    Returns:
        Predicted response at each log_d.
    """
    # 10^((log_EC50 - log_d) * slope) — stable; avoids overflow more than (EC50/d)^slope.
    exponent = (log_ec50 - log_d) * slope
    # Clip to avoid 10^huge -> inf in float32. 1e10 is plenty (response saturates anyway).
    exponent = np.clip(exponent, -10.0, 10.0)
    return e0 + (emax - e0) / (1.0 + 10.0 ** exponent)


def _hill_fixed_e0(log_d: np.ndarray, emax: float, log_ec50: float, slope: float, *, e0: float) -> np.ndarray:
    """Three-parameter Hill with E_0 fixed (used as fallback when n<4 or 4-param fails)."""
    return hill_fn(log_d, e0, emax, log_ec50, slope)


def fit_one(
    concs_M: np.ndarray,
    responses: np.ndarray,
    *,
    nsc: int = -1,
    cell_line: str = "",
    e0_fixed: float = 100.0,
) -> HillFit:
    """Fit a Hill curve to one drug-cell-line dose response.

    Strategy:
      1. If n >= 4 distinct positive-concentration points, attempt the full
         4-parameter fit.
      2. If that fails (or n < 4), fall back to a 3-parameter fit with
         E_0 fixed at `e0_fixed` (default 100 = no-drug = full growth).
         The fingerprint records E_0 = e0_fixed in this case.

    Args:
        concs_M: concentrations in Molar (must be positive).
        responses: percent-growth values at those concentrations.
        nsc, cell_line: identifiers for the result record.
        e0_fixed: baseline value to assume when fixing E_0 in the fallback.
            ALMANAC's percent-growth scale defines "no drug = 100", so 100
            is the principled choice.

    Returns:
        HillFit. success=False only if both 4-param and 3-param fits fail.
    """
    concs_M = np.asarray(concs_M, dtype=np.float64)
    responses = np.asarray(responses, dtype=np.float64)
    mask = concs_M > 0
    concs_M = concs_M[mask]
    responses = responses[mask]
    n = len(concs_M)

    if n < 3:
        return HillFit(nsc, cell_line, np.nan, np.nan, np.nan, np.nan, np.nan, n,
                       success=False, message=f"too few positive-conc points ({n}<3)")

    log_d = np.log10(concs_M)

    # Initialization heuristics
    emax_init = float(np.percentile(responses, 10))
    log_ec50_init = float(np.median(log_d))
    slope_init = 1.0

    # Try 4-param first if we have enough data
    if n >= 4:
        e0_init = float(np.percentile(responses, 90))
        p0_4 = [e0_init, emax_init, log_ec50_init, slope_init]
        lo_4 = [   50.0, -200.0, float(log_d.min()) - 2.0, 0.1]
        hi_4 = [  150.0,  120.0, float(log_d.max()) + 2.0, 10.0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                popt, _ = curve_fit(hill_fn, log_d, responses,
                                    p0=p0_4, bounds=(lo_4, hi_4), maxfev=10_000)
            e0_, emax_, log_ec50_, slope_ = popt
            y_pred = hill_fn(log_d, *popt)
            ss_res = float(np.sum((responses - y_pred) ** 2))
            ss_tot = float(np.sum((responses - responses.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
            return HillFit(nsc, cell_line,
                           float(e0_), float(emax_), float(log_ec50_), float(slope_),
                           float(r2), n, success=True, message="4-param")
        except (RuntimeError, ValueError):
            pass  # fall through to 3-param

    # 3-parameter fit with E_0 fixed
    def _f(log_d_, emax, log_ec50, slope):
        return _hill_fixed_e0(log_d_, emax, log_ec50, slope, e0=e0_fixed)

    p0_3 = [emax_init, log_ec50_init, slope_init]
    lo_3 = [-200.0, float(log_d.min()) - 2.0, 0.1]
    hi_3 = [ 120.0, float(log_d.max()) + 2.0, 10.0]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(_f, log_d, responses,
                                p0=p0_3, bounds=(lo_3, hi_3), maxfev=10_000)
        emax_, log_ec50_, slope_ = popt
        y_pred = _f(log_d, *popt)
        ss_res = float(np.sum((responses - y_pred) ** 2))
        ss_tot = float(np.sum((responses - responses.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
        return HillFit(nsc, cell_line,
                       e0_fixed, float(emax_), float(log_ec50_), float(slope_),
                       float(r2), n, success=True, message="3-param (E_0 fixed)")
    except (RuntimeError, ValueError) as e:
        return HillFit(nsc, cell_line, np.nan, np.nan, np.nan, np.nan, np.nan, n,
                       success=False, message=f"both fits failed: {e}")


def fit_all(monotherapy_means: pd.DataFrame, *, min_points: int = 3) -> pd.DataFrame:
    """Fit Hill curves for every (drug, cell line) group with enough data.

    With min_points=3, the fitter falls back to a 3-parameter form (E_0=100 fixed)
    when only 3 distinct doses are available. This handles ALMANAC's sparse
    monotherapy grids cleanly.
    """
    rows = []
    grouped = monotherapy_means.groupby(["nsc", "cell_line"], observed=True, sort=False)
    total = len(grouped)
    for i, ((nsc, cell), g) in enumerate(grouped):
        if i % 500 == 0:
            log.info("Fitting %d / %d", i, total)
        if len(g) < min_points:
            rows.append(HillFit(int(nsc), str(cell), np.nan, np.nan, np.nan, np.nan,
                                np.nan, len(g), success=False, message="insufficient points"))
            continue
        fit = fit_one(g["conc_M"].to_numpy(), g["percent_growth"].to_numpy(),
                      nsc=int(nsc), cell_line=str(cell))
        rows.append(fit)
    df = pd.DataFrame([asdict(r) for r in rows])
    return df
