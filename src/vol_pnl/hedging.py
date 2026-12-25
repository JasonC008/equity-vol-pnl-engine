"""Dynamic delta-hedging simulator & exact 2nd-order Greeks PnL attribution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .bsm import bsm_greeks, bsm_price
from .svi import SVIParams, raw_svi_w

StructureType = Literal["short_straddle", "short_25d_put", "risk_reversal_25d"]
SkewRegime = Literal["sticky_delta", "sticky_strike"]


@dataclass
class OptionLeg:
    is_call: bool
    strike: float
    qty: float           # Positive = long, negative = short (e.g. -1.0 = short 1 option)
    expiry_idx: int      # Index in history DataFrame at expiry
    entry_k0: float      # Initial log-moneyness ln(K / F_entry)
    entry_atm_iv: float  # Initial ATM vol for sticky-strike anchoring
    entry_T: float


@dataclass
class BacktestConfig:
    structure: StructureType = "short_straddle"
    skew_regime: SkewRegime = "sticky_delta"
    delta_band: float = 0.0           # 0.0 = daily delta rebalance
    rebalance_every: int = 1          # 1 = evaluate hedge daily
    maturity_days: int = 21           # ~30 calendar days
    roll_dte_days: int = 5            # Roll when remaining trading days <= roll_dte_days
    tc_bps: float = 1.5               # Underlying half-spread cost in bps of notional
    opt_half_spread_pct: float = 0.0  # Optional option entry/exit half-spread (% of mid)
    div_yield: float = 0.013          # Continuous SPY dividend yield for hedging carry
    use_mv_delta: bool = False        # Use strictly causal rolling skew-adjusted (MV) delta
    mv_window: int = 63               # Lookback trading days for causal spot-vol beta
    mv_min_obs: int = 21              # Warm-up window before applying MV adjustment
    mv_beta_scale: float = 1.0        # Scale factor on estimated spot-vol beta (1.0 = full MV)
    notional_contracts: float = 100.0 # Standard US equity option multiplier (100 shares)
    use_svi_skew: bool = True         # Apply calibrated SPY SVI skew profile vs flat VIX vol
    skew_svi_params: Optional[SVIParams] = None
    skew_ref_T: float = 30.0 / 365.0
    skew_ref_atm_iv: float = 0.16


def _term_atm_iv(vix: float, vix3m: float, T_years: float) -> float:
    """Interpolate ATM implied vol between 30D (^VIX) and 90D (^VIX3M)."""
    T1 = 30.0 / 365.0
    T2 = 90.0 / 365.0
    w1 = vix * vix * T1
    w2 = max(vix3m * vix3m * T2, w1 * (T2 / T1) * 0.85)  # soft floor against extreme inversion noise
    if T_years <= T1:
        return float(np.clip(vix, 0.05, 1.5))
    if T_years >= T2:
        # Flat volatility extrapolation past 90D
        return float(np.clip(vix3m, 0.05, 1.5))
    alpha = (T_years - T1) / (T2 - T1)
    w = (1.0 - alpha) * w1 + alpha * w2
    return float(np.clip(np.sqrt(max(w, 1e-8) / T_years), 0.05, 1.5))


def _skew_addon(
    k: float,
    atm_iv: float,
    svi_params: Optional[SVIParams],
    ref_T: float,
    ref_atm_iv: float,
) -> float:
    """Compute multiplicative relative skew offset scaled to current ATM vol."""
    if svi_params is None:
        return 0.0
    k_c = float(np.clip(k, -0.35, 0.25))
    w_k = float(max(raw_svi_w(k_c, svi_params), 1e-10))
    w_0 = float(max(raw_svi_w(0.0, svi_params), 1e-10))
    ratio = np.sqrt(w_k / w_0)
    # Preserve relative skew shape across vol regimes (bounded for numerical stability)
    ratio = float(np.clip(ratio, 0.65, 2.2))
    return atm_iv * (ratio - 1.0)


def _leg_iv(
    leg: OptionLeg,
    F_t: float,
    T_t: float,
    vix_t: float,
    vix3m_t: float,
    cfg: BacktestConfig,
) -> float:
    atm_now = _term_atm_iv(vix_t, vix3m_t, max(T_t, 1.0 / 252.0))
    if not cfg.use_svi_skew or cfg.skew_svi_params is None:
        return atm_now

    if cfg.skew_regime == "sticky_delta":
        k_eff = float(np.log(leg.strike / F_t))
        addon = _skew_addon(k_eff, atm_now, cfg.skew_svi_params, cfg.skew_ref_T, cfg.skew_ref_atm_iv)
    else:
        # Sticky-strike: strike retains its initial skew level plus parallel ATM vol change
        addon = _skew_addon(
            leg.entry_k0,
            leg.entry_atm_iv,
            cfg.skew_svi_params,
            cfg.skew_ref_T,
            cfg.skew_ref_atm_iv,
        )
    return float(np.clip(atm_now + addon, 0.05, 2.0))


def _find_delta_strike(
    S: float,
    T: float,
    r: float,
    q: float,
    vix: float,
    vix3m: float,
    is_call: bool,
    target_abs_delta: float,
    cfg: BacktestConfig,
) -> float:
    """Find strike K whose BSM |delta| matches target_abs_delta under the active smile."""
    F = S * np.exp((r - q) * T)
    atm_iv = _term_atm_iv(vix, vix3m, T)
    k_grid = np.linspace(-0.25, 0.20, 91) if not is_call else np.linspace(-0.10, 0.25, 71)
    best_K = F
    best_err = 1e9
    for k in k_grid:
        K = float(F * np.exp(k))
        sig = float(
            np.clip(
                atm_iv + (_skew_addon(k, atm_iv, cfg.skew_svi_params, cfg.skew_ref_T, cfg.skew_ref_atm_iv) if cfg.use_svi_skew else 0.0),
                0.05,
                2.0,
            )
        )
        d = abs(float(bsm_greeks(S, K, T, r, q, sig, is_call)["delta"]))
        err = abs(d - target_abs_delta)
        if err < best_err:
            best_err = err
            best_K = K
    # Round to nearest $1 listed SPY strike
    return float(max(round(best_K), 1.0))


def _open_structure(
    idx: int,
    S: float,
    r: float,
    vix: float,
    vix3m: float,
    cfg: BacktestConfig,
) -> List[OptionLeg]:
    T = cfg.maturity_days / 252.0
    q = cfg.div_yield
    F = S * np.exp((r - q) * T)
    atm_iv = _term_atm_iv(vix, vix3m, T)
    exp_idx = idx + cfg.maturity_days
    m = cfg.notional_contracts

    if cfg.structure == "short_straddle":
        K_atm = float(round(F))
        k0 = float(np.log(K_atm / F))
        return [
            OptionLeg(True, K_atm, -m, exp_idx, k0, atm_iv, T),
            OptionLeg(False, K_atm, -m, exp_idx, k0, atm_iv, T),
        ]
    elif cfg.structure == "short_25d_put":
        K_p = _find_delta_strike(S, T, r, q, vix, vix3m, False, 0.25, cfg)
        return [OptionLeg(False, K_p, -m, exp_idx, float(np.log(K_p / F)), atm_iv, T)]
    elif cfg.structure == "risk_reversal_25d":
        K_p = _find_delta_strike(S, T, r, q, vix, vix3m, False, 0.25, cfg)
        K_c = _find_delta_strike(S, T, r, q, vix, vix3m, True, 0.25, cfg)
        return [
            OptionLeg(True, K_c, m, exp_idx, float(np.log(K_c / F)), atm_iv, T),
            OptionLeg(False, K_p, -m, exp_idx, float(np.log(K_p / F)), atm_iv, T),
        ]
    else:
        raise ValueError(f"Unknown structure: {cfg.structure}")


def _causal_spot_vol_beta(log_rets: np.ndarray, d_vix: np.ndarray, window: int, min_obs: int) -> float:
    """Strictly causal OLS slope of delta_vix on fractional spot return dS/S.

    Note: beta_SV = d(sigma) / (dS/S) is typically negative for equities (leverage effect).
    To hedge VIX rising when SPY falls, MV delta adds (Vega * beta_SV / S), which is
    more negative than standard BSM delta for a long call / less negative for a short put.
    """
    n = len(log_rets)
    if n < min_obs:
        return 0.0
    start = max(0, n - window)
    x = log_rets[start:]
    y = d_vix[start:]
    vx = float(np.var(x))
    if vx < 1e-10:
        return 0.0
    cov = float(np.mean((x - np.mean(x)) * (y - np.mean(y))))
    beta = cov / vx
    # Sanity clamp on empirical beta (d_sigma per 100% spot return)
    return float(np.clip(beta, -2.5, 0.5))


def _portfolio_snapshot(
    legs: Sequence[OptionLeg],
    idx: int,
    S: float,
    r: float,
    vix: float,
    vix3m: float,
    cfg: BacktestConfig,
) -> Tuple[float, Dict[str, float], List[float]]:
    """Aggregate option value, 1st/2nd-order Greeks, and individual leg IVs."""
    q = cfg.div_yield
    val = 0.0
    agg = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "vanna": 0.0, "volga": 0.0}
    ivs: List[float] = []

    for leg in legs:
        T_rem = max((leg.expiry_idx - idx) / 252.0, 0.0)
        F_t = S * np.exp((r - q) * T_rem)
        sig = _leg_iv(leg, F_t, T_rem, vix, vix3m, cfg)
        g = bsm_greeks(S, leg.strike, T_rem, r, q, sig, leg.is_call)
        val += leg.qty * float(g["price"])
        for name in agg:
            agg[name] += leg.qty * float(g[name])
        ivs.append(sig)
    return val, agg, ivs


def run_delta_hedge_backtest(
    history: pd.DataFrame,
    cfg: BacktestConfig,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Run causal dynamic delta-hedging backtest with full 2nd-order Greeks PnL explain."""
    df = history.copy().sort_index()
    if start_date is not None:
        df = df[df.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        df = df[df.index <= pd.Timestamp(end_date)]
    if len(df) < cfg.maturity_days + 10:
        raise ValueError("History slice too short for requested maturity_days.")

    dates = df.index.to_numpy()
    S_arr = df["spot"].to_numpy(dtype=float)
    vix_arr = df["vix"].to_numpy(dtype=float)
    vix3m_arr = df["vix3m"].to_numpy(dtype=float)
    r_arr = df["r"].to_numpy(dtype=float)
    q = cfg.div_yield
    dt = 1.0 / 252.0
    tc_rate = cfg.tc_bps / 1e4

    # Strictly causal past return/vol buffers (populated ONLY with changes <= t)
    past_ret: List[float] = []
    past_dvix: List[float] = []

    # Initialize portfolio at t=0
    legs = _open_structure(0, S_arr[0], r_arr[0], vix_arr[0], vix3m_arr[0], cfg)
    opt_val, greeks, ivs = _portfolio_snapshot(legs, 0, S_arr[0], r_arr[0], vix_arr[0], vix3m_arr[0], cfg)
    opt_entry_tc = abs(opt_val) * cfg.opt_half_spread_pct
    hedge_shares = -greeks["delta"]
    hedge_tc0 = abs(hedge_shares) * S_arr[0] * tc_rate
    cash = -opt_val - hedge_shares * S_arr[0] - opt_entry_tc - hedge_tc0
    equity_prev = opt_val + hedge_shares * S_arr[0] + cash

    records: List[Dict] = []
    n_rebalances = 1
    n_rolls = 0
    total_turnover = abs(hedge_shares) * S_arr[0]
    total_tc = hedge_tc0 + opt_entry_tc

    for t in range(len(df) - 1):
        S_t = S_arr[t]
        r_t = r_arr[t]
        vix_t = vix_arr[t]
        vix3m_t = vix3m_arr[t]

        S_n = S_arr[t + 1]
        r_n = r_arr[t + 1]
        vix_n = vix_arr[t + 1]
        vix3m_n = vix3m_arr[t + 1]

        dS = S_n - S_t
        # Net unhedged delta held over [t, t+1]
        unhedged_delta = greeks["delta"] + hedge_shares

        # Value existing legs at t+1 (BEFORE any roll decision at t+1)
        opt_val_n_pre = 0.0
        theta_pnl = 0.0
        gamma_pnl = 0.0
        vega_pnl = 0.0
        vanna_pnl = 0.0
        volga_pnl = 0.0
        delta_opt_pnl = 0.0

        for leg, sig_t in zip(legs, ivs):
            T_t = max((leg.expiry_idx - t) / 252.0, 0.0)
            T_n = max((leg.expiry_idx - (t + 1)) / 252.0, 0.0)
            F_t = S_t * np.exp((r_t - q) * T_t)
            F_n = S_n * np.exp((r_n - q) * T_n)
            sig_n = _leg_iv(leg, F_n, T_n, vix_n, vix3m_n, cfg)
            d_sig = sig_n - sig_t

            g_t = bsm_greeks(S_t, leg.strike, T_t, r_t, q, sig_t, leg.is_call)
            px_n = float(bsm_price(S_n, leg.strike, T_n, r_n, q, sig_n, leg.is_call))
            opt_val_n_pre += leg.qty * px_n

            delta_opt_pnl += leg.qty * float(g_t["delta"]) * dS
            theta_pnl += leg.qty * float(g_t["theta"]) * dt
            gamma_pnl += leg.qty * 0.5 * float(g_t["gamma"]) * (dS * dS)
            vega_pnl += leg.qty * float(g_t["vega"]) * d_sig
            vanna_pnl += leg.qty * float(g_t["vanna"]) * dS * d_sig
            volga_pnl += leg.qty * 0.5 * float(g_t["volga"]) * (d_sig * d_sig)

        # Carry: cash earns r_t, stock hedge earns continuous dividend yield q
        cash_interest = cash * r_t * dt
        div_cash = hedge_shares * S_t * q * dt
        cash_pre = cash + cash_interest + div_cash
        carry_pnl = cash_interest + div_cash

        stock_pnl = hedge_shares * dS
        delta_pnl = unhedged_delta * dS

        # Update causal return/vol history using ONLY data now realized at t+1
        past_ret.append(float((S_n - S_t) / S_t))
        past_dvix.append(float(vix_n - vix_t))

        # Check option roll (at t+1 close, if DTE <= roll_dte_days)
        rolled = False
        opt_roll_tc = 0.0
        min_rem = min(leg.expiry_idx - (t + 1) for leg in legs)
        if min_rem <= cfg.roll_dte_days and (t + 1 + cfg.maturity_days < len(df)):
            # Close old legs at mid - half-spread
            close_cash = opt_val_n_pre
            opt_roll_tc += abs(opt_val_n_pre) * cfg.opt_half_spread_pct
            # Open new legs at t+1
            legs = _open_structure(t + 1, S_n, r_n, vix_n, vix3m_n, cfg)
            opt_val_n, greeks_n, ivs_n = _portfolio_snapshot(legs, t + 1, S_n, r_n, vix_n, vix3m_n, cfg)
            opt_roll_tc += abs(opt_val_n) * cfg.opt_half_spread_pct
            cash_pre = cash_pre + close_cash - opt_val_n - opt_roll_tc
            rolled = True
            n_rolls += 1
        else:
            opt_val_n, greeks_n, ivs_n = _portfolio_snapshot(legs, t + 1, S_n, r_n, vix_n, vix3m_n, cfg)

        # Compute target hedge delta at t+1 (strictly causal)
        beta_sv = 0.0
        target_delta = greeks_n["delta"]
        if cfg.use_mv_delta:
            beta_sv = _causal_spot_vol_beta(
                np.asarray(past_ret, dtype=float),
                np.asarray(past_dvix, dtype=float),
                cfg.mv_window,
                cfg.mv_min_obs,
            )
            target_delta = greeks_n["delta"] + cfg.mv_beta_scale * greeks_n["vega"] * (beta_sv / S_n)

        net_delta_after = target_delta + hedge_shares
        do_rebalance = False
        if rolled:
            do_rebalance = True
        elif (t + 1) % cfg.rebalance_every == 0:
            if abs(net_delta_after) > cfg.delta_band * cfg.notional_contracts:
                do_rebalance = True

        hedge_trade = 0.0
        hedge_tc = 0.0
        if do_rebalance:
            desired_shares = -target_delta
            hedge_trade = desired_shares - hedge_shares
            hedge_tc = abs(hedge_trade) * S_n * tc_rate
            cash_n = cash_pre - hedge_trade * S_n - hedge_tc
            hedge_shares = desired_shares
            n_rebalances += 1
            total_turnover += abs(hedge_trade) * S_n
        else:
            cash_n = cash_pre

        tc_pnl = -(hedge_tc + opt_roll_tc)
        total_tc += hedge_tc + opt_roll_tc

        equity_n = opt_val_n + hedge_shares * S_n + cash_n
        actual_pnl = equity_n - equity_prev

        # Exact attribution identities
        explained_1st = delta_pnl + theta_pnl + vega_pnl + carry_pnl + tc_pnl
        explained_2nd = explained_1st + gamma_pnl + vanna_pnl + volga_pnl
        residual = actual_pnl - explained_2nd

        # Pre-TC, pre-carry mark-to-market change for pure Greeks R^2 diagnostic
        pure_actual = (opt_val_n_pre - opt_val) + stock_pnl
        pure_1st = delta_pnl + theta_pnl + vega_pnl
        pure_2nd = pure_1st + gamma_pnl + vanna_pnl + volga_pnl

        records.append(
            {
                "date": pd.Timestamp(dates[t + 1]),
                "spot": S_n,
                "vix": vix_n,
                "dS": dS,
                "unhedged_delta": unhedged_delta,
                "target_delta": target_delta,
                "beta_sv": beta_sv,
                "hedge_shares": hedge_shares,
                "hedge_trade": hedge_trade,
                "rolled": rolled,
                "opt_val": opt_val_n,
                "net_gamma": greeks_n["gamma"],
                "net_vega": greeks_n["vega"],
                "net_theta": greeks_n["theta"],
                "actual_pnl": actual_pnl,
                "pure_actual": pure_actual,
                "pure_1st": pure_1st,
                "pure_2nd": pure_2nd,
                "delta_pnl": delta_pnl,
                "theta_pnl": theta_pnl,
                "gamma_pnl": gamma_pnl,
                "vega_pnl": vega_pnl,
                "vanna_pnl": vanna_pnl,
                "volga_pnl": volga_pnl,
                "carry_pnl": carry_pnl,
                "tc_pnl": tc_pnl,
                "explained_1st": explained_1st,
                "explained_2nd": explained_2nd,
                "residual": residual,
                "cum_pnl": equity_n,
            }
        )

        # Advance state
        opt_val, greeks, ivs = opt_val_n, greeks_n, ivs_n
        cash = cash_n
        equity_prev = equity_n

    res = pd.DataFrame(records).set_index("date")
    summary = compute_summary_metrics(res, cfg, n_rebalances, n_rolls, total_turnover, total_tc)
    return res, summary


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return 1.0
    return 1.0 - ss_res / ss_tot


def compute_summary_metrics(
    res: pd.DataFrame,
    cfg: BacktestConfig,
    n_rebalances: int,
    n_rolls: int,
    total_turnover: float,
    total_tc: float,
) -> Dict:
    pnl = res["actual_pnl"].to_numpy(dtype=float)
    cum = res["cum_pnl"].to_numpy(dtype=float)
    running_max = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd = cum - running_max
    max_dd = float(np.min(dd))

    daily_std = float(np.std(pnl, ddof=1))
    ann_pnl = float(np.mean(pnl) * 252.0)
    ann_vol = float(daily_std * np.sqrt(252.0))
    sharpe = float(ann_pnl / ann_vol) if ann_vol > 1e-9 else 0.0

    y = res["pure_actual"].to_numpy(dtype=float)
    r2_1st = _r2_score(y, res["pure_1st"].to_numpy(dtype=float))
    r2_2nd = _r2_score(y, res["pure_2nd"].to_numpy(dtype=float))
    rmse_1st = float(np.sqrt(np.mean((y - res["pure_1st"].to_numpy(dtype=float)) ** 2)))
    rmse_2nd = float(np.sqrt(np.mean((y - res["pure_2nd"].to_numpy(dtype=float)) ** 2)))

    # Pure hedged PnL excluding rate/TC (residual risk metric for delta hedging)
    mean_spot = float(res["spot"].mean())
    ann_turnover_mult = float((total_turnover / (mean_spot * cfg.notional_contracts)) * (252.0 / len(res)))

    return {
        "structure": cfg.structure,
        "skew_regime": cfg.skew_regime,
        "delta_band": cfg.delta_band,
        "use_mv_delta": cfg.use_mv_delta,
        "tc_bps": cfg.tc_bps,
        "n_days": int(len(res)),
        "total_pnl": round(float(cum[-1]), 2),
        "ann_pnl": round(ann_pnl, 2),
        "ann_vol": round(ann_vol, 2),
        "daily_pnl_std": round(daily_std, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd, 2),
        "n_rebalances": int(n_rebalances),
        "n_rolls": int(n_rolls),
        "rebalance_pct": round(100.0 * n_rebalances / len(res), 1),
        "ann_turnover_notional_x": round(ann_turnover_mult, 2),
        "total_tc": round(float(total_tc), 2),
        "r2_1st_order": round(r2_1st, 4),
        "r2_2nd_order": round(r2_2nd, 4),
        "rmse_1st_order": round(rmse_1st, 2),
        "rmse_2nd_order": round(rmse_2nd, 2),
        "components_total": {
            "delta_pnl": round(float(res["delta_pnl"].sum()), 2),
            "theta_pnl": round(float(res["theta_pnl"].sum()), 2),
            "gamma_pnl": round(float(res["gamma_pnl"].sum()), 2),
            "vega_pnl": round(float(res["vega_pnl"].sum()), 2),
            "vanna_pnl": round(float(res["vanna_pnl"].sum()), 2),
            "volga_pnl": round(float(res["volga_pnl"].sum()), 2),
            "carry_pnl": round(float(res["carry_pnl"].sum()), 2),
            "tc_pnl": round(float(res["tc_pnl"].sum()), 2),
            "residual": round(float(res["residual"].sum()), 2),
        },
    }


def stress_window_summary(res: pd.DataFrame, start: str, end: str, label: str = "") -> Dict:
    """Aggregate Greeks PnL attribution across a specific stress regime window."""
    sub = res[(res.index >= pd.Timestamp(start)) & (res.index <= pd.Timestamp(end))]
    if sub.empty:
        return {"label": label, "start": start, "end": end, "n_days": 0}
    spot_chg_pct = 100.0 * (float(sub["spot"].iloc[-1]) / float(sub["spot"].iloc[0]) - 1.0)
    vix_start_pts = 100.0 * float(sub["vix"].iloc[0])
    vix_peak_pts = 100.0 * float(sub["vix"].max())
    vix_end_pts = 100.0 * float(sub["vix"].iloc[-1])
    return {
        "label": label,
        "start": sub.index[0].strftime("%Y-%m-%d"),
        "end": sub.index[-1].strftime("%Y-%m-%d"),
        "n_days": int(len(sub)),
        "spot_chg_pct": round(spot_chg_pct, 2),
        "vix_start": round(vix_start_pts, 2),
        "vix_peak": round(vix_peak_pts, 2),
        "vix_end": round(vix_end_pts, 2),
        "actual_pnl": round(float(sub["actual_pnl"].sum()), 2),
        "delta_pnl": round(float(sub["delta_pnl"].sum()), 2),
        "theta_pnl": round(float(sub["theta_pnl"].sum()), 2),
        "gamma_pnl": round(float(sub["gamma_pnl"].sum()), 2),
        "vega_pnl": round(float(sub["vega_pnl"].sum()), 2),
        "vanna_pnl": round(float(sub["vanna_pnl"].sum()), 2),
        "volga_pnl": round(float(sub["volga_pnl"].sum()), 2),
        "carry_pnl": round(float(sub["carry_pnl"].sum()), 2),
        "tc_pnl": round(float(sub["tc_pnl"].sum()), 2),
        "residual": round(float(sub["residual"].sum()), 2),
        "worst_day_pnl": round(float(sub["actual_pnl"].min()), 2),
        "worst_day_date": sub["actual_pnl"].idxmin().strftime("%Y-%m-%d"),
    }
