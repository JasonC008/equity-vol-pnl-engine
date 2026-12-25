"""Gatheral Raw SVI volatility surface calibration and static no-arbitrage checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Raw SVI parameter tuple: (a, b, rho, m, s)
SVIParams = Tuple[float, float, float, float, float]


def raw_svi_w(k: np.ndarray | float, params: SVIParams) -> np.ndarray:
    """Total implied variance w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + s^2))."""
    a, b, rho, m, s = params
    k_a = np.asarray(k, dtype=float)
    x = k_a - m
    return a + b * (rho * x + np.sqrt(x * x + s * s))


def raw_svi_derivatives(k: np.ndarray | float, params: SVIParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact analytical (w, w', w'') for raw SVI."""
    a, b, rho, m, s = params
    k_a = np.asarray(k, dtype=float)
    x = k_a - m
    r = np.sqrt(x * x + s * s)
    w = a + b * (rho * x + r)
    wp = b * (rho + x / r)
    wpp = b * (s * s) / (r * r * r)
    return w, wp, wpp


def durrleman_g(k: np.ndarray | float, params: SVIParams) -> np.ndarray:
    """Gatheral-Jacquier Durrleman butterfly arbitrage function g(k).

    A slice is free of butterfly arbitrage iff g(k) >= 0 and w(k) > 0 for all k.
    """
    w, wp, wpp = raw_svi_derivatives(k, params)
    k_a = np.asarray(k, dtype=float)
    w_safe = np.maximum(w, 1e-12)
    term1 = (1.0 - (k_a * wp) / (2.0 * w_safe)) ** 2
    term2 = 0.25 * (wp * wp) * (1.0 / w_safe + 0.25)
    return term1 - term2 + 0.5 * wpp


@dataclass
class SVISlice:
    expiry: str
    dte: int
    T: float
    forward: float
    q_imp: float
    params: SVIParams
    n_quotes: int
    rmse_iv_bps: float
    max_abs_err_bps: float
    pct_within_bid_ask: float
    min_durrleman_g: float
    min_total_var: float
    roger_lee_slope: float
    butterfly_arb_free: bool

    def total_variance(self, k: np.ndarray | float) -> np.ndarray:
        return raw_svi_w(k, self.params)

    def iv(self, k: np.ndarray | float) -> np.ndarray:
        return np.sqrt(np.maximum(self.total_variance(k), 1e-12) / self.T)

    def to_dict(self) -> Dict:
        a, b, rho, m, s = self.params
        return {
            "expiry": self.expiry,
            "dte": self.dte,
            "T": round(self.T, 6),
            "forward": round(self.forward, 4),
            "q_imp": round(self.q_imp, 6),
            "a": round(a, 7),
            "b": round(b, 7),
            "rho": round(rho, 6),
            "m": round(m, 6),
            "s": round(s, 6),
            "n_quotes": self.n_quotes,
            "rmse_iv_bps": round(self.rmse_iv_bps, 2),
            "max_abs_err_bps": round(self.max_abs_err_bps, 2),
            "pct_within_bid_ask": round(self.pct_within_bid_ask, 2),
            "min_durrleman_g": round(self.min_durrleman_g, 5),
            "roger_lee_slope": round(self.roger_lee_slope, 5),
            "butterfly_arb_free": self.butterfly_arb_free,
        }


def calibrate_svi_slice(
    k: np.ndarray,
    mid_iv: np.ndarray,
    T: float,
    bid_iv: Optional[np.ndarray] = None,
    ask_iv: Optional[np.ndarray] = None,
    expiry: str = "",
    dte: int = 0,
    forward: float = 1.0,
    q_imp: float = 0.0,
    g_grid: Optional[np.ndarray] = None,
) -> SVISlice:
    """Calibrate Gatheral Raw SVI parameters to one expiry slice.

    Minimizes inverse-bid-ask-spread-weighted total variance error with explicit
    soft penalties enforcing:
      1. Positive variance floor: a + b*s*sqrt(1 - rho^2) > 0
      2. Roger Lee asymptotic wing bound: b*(1 + |rho|) <= 2.0
      3. Durrleman butterfly no-arbitrage: g(k) >= 0 on [-0.8, 0.5]
    """
    k_a = np.asarray(k, dtype=float)
    iv_a = np.asarray(mid_iv, dtype=float)
    w_mkt = (iv_a * iv_a) * T

    if bid_iv is not None and ask_iv is not None:
        bid_a = np.asarray(bid_iv, dtype=float)
        ask_a = np.asarray(ask_iv, dtype=float)
        iv_spd = np.maximum(ask_a - bid_a, 1e-4)
        # Inverse IV bid-ask spread weighting (capped at 25th pct to avoid single-quote dominance)
        weights = 1.0 / np.maximum(iv_spd, np.percentile(iv_spd, 25))
    else:
        bid_a = ask_a = None
        weights = np.ones_like(iv_a)
    weights = weights / np.mean(weights)

    if g_grid is None:
        g_grid = np.linspace(-0.8, 0.5, 261)

    w_min_mkt = float(np.min(w_mkt))
    w_atm = float(np.interp(0.0, k_a, w_mkt))

    def objective(theta: np.ndarray) -> float:
        a, b, rho, m, s = theta
        p = (float(a), float(b), float(rho), float(m), float(s))
        w_fit = raw_svi_w(k_a, p)

        # Positive total-variance guard inside optimizer
        min_var = a + b * s * np.sqrt(max(1.0 - rho * rho, 1e-12))
        if np.any(w_fit <= 1e-7) or min_var < 1e-6:
            return 1e6 + 1e8 * float(np.sum(np.maximum(1e-6 - w_fit, 0.0) ** 2) + max(1e-6 - min_var, 0.0) ** 2)

        # Minimize inverse-spread-weighted implied-volatility error (balanced across put & call wings)
        iv_fit = np.sqrt(w_fit / T)
        iv_err = (iv_fit - iv_a) / 0.01  # scaled in vol points
        loss = float(np.mean(weights * iv_err * iv_err))

        rl = b * (1.0 + abs(rho))
        if rl > 1.98:
            loss += 5e3 * (rl - 1.98) ** 2

        # Check Durrleman g(k) >= 0 on grid
        g_vals = durrleman_g(g_grid, p)
        g_viol = np.maximum(-g_vals, 0.0)
        if np.any(g_viol > 0.0):
            loss += 5e3 * float(np.mean(g_viol * g_viol) + np.max(g_viol) ** 2)

        return loss

    bounds = [
        (-0.8 * max(w_atm, float(np.max(w_mkt))), 2.0 * max(w_atm, float(np.max(w_mkt)))),  # a
        (1e-4, 2.0),                                                                       # b
        (-0.98, 0.98),                                                                     # rho
        (-0.4, 0.4),                                                                       # m
        (0.005, 1.5),                                                                      # s
    ]

    # Diverse equity-skew multi-start guesses (including sharp-curvature short-dated smiles)
    starts = [
        [0.4 * w_min_mkt, 0.15 * np.sqrt(T) * 2.0, -0.70, 0.03, 0.04],
        [0.5 * w_min_mkt, 0.25 * np.sqrt(T) * 2.0, -0.60, 0.02, 0.07],
        [0.2 * w_min_mkt, 0.40 * np.sqrt(T) * 2.0, -0.78, 0.05, 0.10],
        [0.7 * w_min_mkt, 0.08, -0.50, 0.03, 0.03],
        [0.3 * w_min_mkt, 0.20, -0.82, 0.04, 0.14],
        [0.5 * w_min_mkt, 0.12, -0.65, 0.00, 0.06],
    ]

    best_res = None
    for x0 in starts:
        x0_c = [float(np.clip(x0[j], bounds[j][0] + 1e-6, bounds[j][1] - 1e-6)) for j in range(5)]
        res = minimize(
            objective,
            x0=np.array(x0_c, dtype=float),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 800, "ftol": 1e-13},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    a, b, rho, m, s = [float(v) for v in best_res.x]
    params: SVIParams = (a, b, rho, m, s)

    w_fit = np.maximum(raw_svi_w(k_a, params), 1e-12)
    iv_fit = np.sqrt(w_fit / T)
    iv_err_bps = (iv_fit - iv_a) * 1e4
    rmse_bps = float(np.sqrt(np.mean(iv_err_bps * iv_err_bps)))
    max_abs_bps = float(np.max(np.abs(iv_err_bps)))

    if bid_a is not None and ask_a is not None:
        in_ba = (iv_fit >= bid_a - 1e-6) & (iv_fit <= ask_a + 1e-6)
        pct_in_ba = float(100.0 * np.mean(in_ba))
    else:
        pct_in_ba = float("nan")

    min_g = float(np.min(durrleman_g(g_grid, params)))
    min_var = float(a + b * s * np.sqrt(max(1.0 - rho * rho, 0.0)))
    rl_slope = float(b * (1.0 + abs(rho)))
    bfly_ok = bool(min_g >= -1e-4 and min_var > 0.0 and rl_slope <= 2.0)

    return SVISlice(
        expiry=expiry,
        dte=dte,
        T=float(T),
        forward=float(forward),
        q_imp=float(q_imp),
        params=params,
        n_quotes=int(len(k_a)),
        rmse_iv_bps=rmse_bps,
        max_abs_err_bps=max_abs_bps,
        pct_within_bid_ask=pct_in_ba,
        min_durrleman_g=min_g,
        min_total_var=min_var,
        roger_lee_slope=rl_slope,
        butterfly_arb_free=bfly_ok,
    )


class SVISurface:
    """Calibrated multi-expiry Raw SVI surface with calendar-spread diagnostics."""

    def __init__(self, slices: List[SVISlice]):
        if not slices:
            raise ValueError("SVISurface requires at least one calibrated SVISlice.")
        self.slices = sorted(slices, key=lambda sl: sl.T)
        self.Ts = np.array([sl.T for sl in self.slices], dtype=float)

    @classmethod
    def from_chain_df(cls, chain_df: pd.DataFrame) -> "SVISurface":
        slices: List[SVISlice] = []
        for exp, grp in chain_df.groupby("expiry", sort=False):
            grp = grp.sort_values("k")
            sl = calibrate_svi_slice(
                k=grp["k"].to_numpy(dtype=float),
                mid_iv=grp["mid_iv"].to_numpy(dtype=float),
                T=float(grp["T"].iloc[0]),
                bid_iv=grp["bid_iv"].to_numpy(dtype=float) if "bid_iv" in grp else None,
                ask_iv=grp["ask_iv"].to_numpy(dtype=float) if "ask_iv" in grp else None,
                expiry=str(exp),
                dte=int(grp["dte"].iloc[0]),
                forward=float(grp["forward"].iloc[0]),
                q_imp=float(grp["q_imp"].iloc[0]),
            )
            slices.append(sl)
        return cls(slices)

    def total_variance(self, k: np.ndarray | float, T: float) -> np.ndarray:
        """Linear-in-total-variance interpolation across maturities."""
        k_a = np.asarray(k, dtype=float)
        if T <= self.Ts[0]:
            # Flat implied variance extrapolation below first expiry
            return self.slices[0].total_variance(k_a) * (T / self.Ts[0])
        if T >= self.Ts[-1]:
            return self.slices[-1].total_variance(k_a) * (T / self.Ts[-1])

        idx = int(np.searchsorted(self.Ts, T) - 1)
        T0, T1 = self.Ts[idx], self.Ts[idx + 1]
        alpha = (T - T0) / (T1 - T0)
        w0 = self.slices[idx].total_variance(k_a)
        w1 = self.slices[idx + 1].total_variance(k_a)
        return (1.0 - alpha) * w0 + alpha * w1

    def iv(self, k: np.ndarray | float, T: float) -> np.ndarray:
        w = self.total_variance(k, T)
        return np.sqrt(np.maximum(w, 1e-12) / max(T, 1e-8))

    def calendar_arbitrage_report(self, k_grid: Optional[np.ndarray] = None) -> Dict:
        """Check w(k, T_{i+1}) >= w(k, T_i) across adjacent expiries."""
        if k_grid is None:
            k_grid = np.linspace(-0.45, 0.30, 151)
        violations = []
        worst_diff = 0.0
        for i in range(len(self.slices) - 1):
            s0, s1 = self.slices[i], self.slices[i + 1]
            diff = s1.total_variance(k_grid) - s0.total_variance(k_grid)
            min_diff = float(np.min(diff))
            worst_diff = min(worst_diff, min_diff)
            if min_diff < -1e-6:
                violations.append(
                    {
                        "pair": f"{s0.expiry}->{s1.expiry}",
                        "min_w_diff": round(min_diff, 6),
                        "k_at_worst": round(float(k_grid[int(np.argmin(diff))]), 4),
                    }
                )
        return {
            "calendar_arb_free": len(violations) == 0,
            "n_pair_violations": len(violations),
            "worst_w_diff": round(worst_diff, 6),
            "violations": violations,
        }

    def nearest_slice(self, target_dte: int = 30) -> SVISlice:
        return min(self.slices, key=lambda sl: abs(sl.dte - target_dte))

    def extract_normalized_skew_profile(self, target_dte: int = 30) -> Dict[str, float]:
        """Extract normalized ATM skew slope and curvature from the calibrated slice.

        Returns slope d(sigma/sigma_atm)/dk and quadratic curvature around k=0,
        used to anchor the empirical historical skew curve in the hedging engine.
        """
        sl = self.nearest_slice(target_dte)
        atm_iv = float(sl.iv(0.0))
        dk = 1e-3
        iv_p = float(sl.iv(dk))
        iv_m = float(sl.iv(-dk))
        slope_abs = (iv_p - iv_m) / (2.0 * dk)
        curv_abs = (iv_p - 2.0 * atm_iv + iv_m) / (dk * dk)
        return {
            "ref_expiry": sl.expiry,
            "ref_dte": sl.dte,
            "atm_iv": atm_iv,
            "slope_abs": slope_abs,
            "slope_rel": slope_abs / atm_iv,
            "curv_abs": curv_abs,
            "curv_rel": curv_abs / atm_iv,
            "svi_params": sl.params,
        }

    def summary_table(self) -> pd.DataFrame:
        return pd.DataFrame([sl.to_dict() for sl in self.slices])
