"""Gompertz tumor + linear-PK simulator for translating BO output to in vivo dynamics.

This module implements the simplified PK/PD model used in our screen-to-schedule
demonstration:

    log-Gompertz tumor:  d(log N)/dt = a * (log K - log N) - gamma(t)
    drug exposure:       gamma(t)    = sum_i gamma_i * sum_d exp(-(t - t_d) * ln2 / t_half_i)
    bolus dosing:        t_d in {t_start, t_start + period, ..., < t_end}

The per-drug effective kill rate gamma_i is derived from the in vitro Hill curve
prediction at the BO-selected dose: gamma_i = -log(viability_i / 100) / t_invitro,
giving units of 1/day. This is illustrative -- it preserves rank order across BO
methods (better in vitro = better gamma), so any method whose chosen combo wins
in vitro also wins in this ODE model. The contribution being demonstrated is
SAMPLE EFFICIENCY of finding low-viability combos, not a separate in-vivo claim.

Toxicity proxies tracked:
    Cmax-analog : peak instantaneous gamma(t)            [1/day]
    Dtot-analog : cumulative gamma over the schedule     [1/day * day = unitless]
    AUC-analog  : same as Dtot-analog (single timeseries)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


# ---- Default parameters (illustrative, fixed across all simulations) ----
DEFAULT_A = 0.10        # Gompertz growth rate [1/day]
DEFAULT_K = 1e12        # carrying capacity [cells]
DEFAULT_T0 = 1e9        # initial tumor [cells]
DEFAULT_T_HALF = 1.0    # drug half-life [day]
DEFAULT_T_TOTAL = 30.0  # simulation horizon [day]
DEFAULT_T_START = 2.0   # first dose at day 2
DEFAULT_PERIOD = 1.0    # daily dosing
DEFAULT_T_INVITRO = 2.0 # in vitro readout window [day]


def gamma_from_in_vitro_viability(viability_pct: float,
                                  t_invitro_days: float = DEFAULT_T_INVITRO) -> float:
    """Map in vitro viability (%, 0..100) to effective kill rate gamma [1/day].

    If a drug at dose d gives viability v in t_invitro days under no growth, then
    v = exp(-gamma * t_invitro)  =>  gamma = -log(v) / t_invitro.

    For v >= 100 (no kill, possibly net stimulation), returns 0.
    For v <= 0 (clipping artefacts), uses a small positive floor.
    """
    v_norm = float(viability_pct) / 100.0
    if v_norm >= 1.0:
        return 0.0
    v_norm = max(v_norm, 1e-3)
    return -np.log(v_norm) / float(t_invitro_days)


@dataclass
class TrajectoryResult:
    t: np.ndarray              # time grid [day]
    N: np.ndarray              # tumor volume [cells]
    log_N: np.ndarray          # log tumor [log cells]
    gamma_t: np.ndarray        # total kill rate at each t
    dose_times: np.ndarray     # bolus times
    cmax_analog: float         # peak gamma [1/day]
    dtot_analog: float         # integrated gamma [unitless]
    final_N: float             # final tumor cells
    final_log_reduction: float # log10(N0 / N_final), positive = shrinkage


def make_kill_rate_func(gammas, t_start, t_end, period, t_half=DEFAULT_T_HALF):
    """Build a callable t -> total drug kill rate at time t.

    Each drug contributes gamma_i * exp(-(t - t_d) * ln2 / t_half) for every
    dose time t_d <= t. Drugs share t_half by default.
    """
    decay_rate = np.log(2.0) / float(t_half)
    dose_times = np.arange(t_start, t_end, period, dtype=np.float64)
    gammas_arr = np.asarray(gammas, dtype=np.float64)

    def gamma_t(t: float) -> float:
        if t < dose_times[0]:
            return 0.0
        # Sum exponential decays from each past dose
        active = dose_times[dose_times <= t]
        decays = np.exp(-(t - active) * decay_rate)
        return float(gammas_arr.sum() * decays.sum())

    return gamma_t, dose_times


def simulate_trajectory(gammas,
                        T_initial: float = DEFAULT_T0,
                        a: float = DEFAULT_A,
                        K: float = DEFAULT_K,
                        t_total: float = DEFAULT_T_TOTAL,
                        t_start: float = DEFAULT_T_START,
                        period: float = DEFAULT_PERIOD,
                        t_half: float = DEFAULT_T_HALF,
                        n_eval: int = 600) -> TrajectoryResult:
    """Integrate log-Gompertz + drug PK for a combo with per-drug kill rates `gammas`.

    `gammas` is iterable of per-drug effective kill rates [1/day]; an empty list
    means no treatment (control).
    """
    if len(list(gammas)) == 0:
        gammas = [0.0]

    gamma_func, dose_times = make_kill_rate_func(
        gammas, t_start=t_start, t_end=t_total, period=period, t_half=t_half)
    log_K = np.log(K)
    log_N0 = np.log(T_initial)

    def rhs(t, y):
        return [a * (log_K - y[0]) - gamma_func(t)]

    t_eval = np.linspace(0.0, t_total, n_eval)
    sol = solve_ivp(rhs, (0.0, t_total), [log_N0],
                    t_eval=t_eval, method="LSODA", rtol=1e-6, atol=1e-9)
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    log_N = sol.y[0]
    N = np.exp(log_N)
    gamma_trace = np.array([gamma_func(float(t)) for t in sol.t])
    cmax = float(np.max(gamma_trace))
    # np.trapezoid is the post-2.0 name; np.trapz the legacy one. Fall back if either is unavailable.
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if trapz_fn is None:
        # crude fallback
        dtot = float(np.sum(0.5 * (gamma_trace[1:] + gamma_trace[:-1]) * np.diff(sol.t)))
    else:
        dtot = float(trapz_fn(gamma_trace, sol.t))
    final_N = float(N[-1])
    final_log_red = float((log_N0 - log_N[-1]) / np.log(10.0))

    return TrajectoryResult(
        t=sol.t, N=N, log_N=log_N, gamma_t=gamma_trace, dose_times=dose_times,
        cmax_analog=cmax, dtot_analog=dtot, final_N=final_N,
        final_log_reduction=final_log_red,
    )


def in_vitro_viability_to_gamma_per_drug(viability_pct_per_drug,
                                          t_invitro_days: float = DEFAULT_T_INVITRO):
    """Convenience: list of per-drug in vitro viabilities -> list of per-drug gammas.

    Note: when callers only have the COMBO viability (one number for the pair),
    it is principled to split it 50/50 across the two drugs in log space, i.e.
    each drug gets gamma_combo / 2. Use `gamma_from_combo_viability_split` for that.
    """
    return [gamma_from_in_vitro_viability(v, t_invitro_days)
            for v in viability_pct_per_drug]


def gamma_from_combo_viability_split(viability_pct_combo: float,
                                     n_drugs: int = 2,
                                     t_invitro_days: float = DEFAULT_T_INVITRO):
    """Split a combo viability into per-drug gamma contributions.

    Under multiplicative independence (Bliss-like) at the kill-rate level,
    log(v_combo) = sum_i log(v_i)  =>  gamma_combo = sum_i gamma_i.
    With no extra info we split equally: gamma_i = gamma_combo / n_drugs.

    Returns a list of length n_drugs.
    """
    g = gamma_from_in_vitro_viability(viability_pct_combo, t_invitro_days)
    return [g / float(n_drugs)] * int(n_drugs)


def percent_growth_to_viability_pct(percent_growth: float) -> float:
    """Linearly remap NCI ALMANAC percent_growth [-100, 100] -> viability [0, 100].

    Convention:
        percent_growth = +100  => no drug effect; v = 100
        percent_growth =    0  => no net growth;  v = 50
        percent_growth = -100  => total kill;     v = 0
    """
    pg = float(np.clip(percent_growth, -100.0, 100.0))
    return (pg + 100.0) / 2.0


def gamma_per_drug_from_percent_growth(percent_growth: float,
                                       n_drugs: int = 2,
                                       t_invitro_days: float = DEFAULT_T_INVITRO):
    """End-to-end: ALMANAC percent_growth -> per-drug gamma list."""
    v = percent_growth_to_viability_pct(percent_growth)
    return gamma_from_combo_viability_split(v, n_drugs=n_drugs,
                                            t_invitro_days=t_invitro_days)
