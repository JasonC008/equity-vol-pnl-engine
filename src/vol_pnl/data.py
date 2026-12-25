"""Market data loader & caching for SPY listed option chains and VIX history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from .bsm import implied_vol


def _latest_irx_rate(fallback: float = 0.043) -> float:
    """Fetch annualized continuously compounded 13-week US T-bill yield (^IRX)."""
    try:
        hist = yf.Ticker("^IRX").history(period="1mo")
        if not hist.empty and np.isfinite(hist["Close"].dropna().iloc[-1]):
            y_pct = float(hist["Close"].dropna().iloc[-1])
            return float(np.log1p(y_pct / 100.0))
    except Exception:
        pass
    return fallback


def _extract_forward_pcp(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    spot: float,
    T: float,
    r: float,
    fallback_q: float = 0.012,
) -> Tuple[float, float, int]:
    """Extract put-call parity implied forward F(T) and dividend yield q_imp(T).

    Uses liquidity-weighted median across the tightest near-ATM strike pairs:
        F(T) = K + exp(r*T) * (C_mid - P_mid)
    """
    c = calls[["strike", "bid", "ask", "openInterest", "volume"]].copy()
    p = puts[["strike", "bid", "ask", "openInterest", "volume"]].copy()
    c = c.rename(columns={"bid": "c_bid", "ask": "c_ask", "openInterest": "c_oi", "volume": "c_vol"})
    p = p.rename(columns={"bid": "p_bid", "ask": "p_ask", "openInterest": "p_oi", "volume": "p_vol"})
    m = pd.merge(c, p, on="strike", how="inner")

    m = m[(m["c_bid"] > 0) & (m["c_ask"] > m["c_bid"]) & (m["p_bid"] > 0) & (m["p_ask"] > m["p_bid"])]
    if m.empty:
        F = spot * np.exp((r - fallback_q) * T)
        return float(F), float(fallback_q), 0

    m["c_mid"] = 0.5 * (m["c_bid"] + m["c_ask"])
    m["p_mid"] = 0.5 * (m["p_bid"] + m["p_ask"])
    m["c_rel_spd"] = (m["c_ask"] - m["c_bid"]) / m["c_mid"]
    m["p_rel_spd"] = (m["p_ask"] - m["p_bid"]) / m["p_mid"]
    m["moneyness_dist"] = np.abs(m["strike"] - spot) / spot

    near = m[(m["moneyness_dist"] <= 0.05) & (m["c_rel_spd"] <= 0.15) & (m["p_rel_spd"] <= 0.15)].copy()
    if len(near) < 3:
        near = m[m["moneyness_dist"] <= 0.08].copy()
    if near.empty:
        F = spot * np.exp((r - fallback_q) * T)
        return float(F), float(fallback_q), 0

    near["F_i"] = near["strike"] + np.exp(r * T) * (near["c_mid"] - near["p_mid"])
    near["pair_spd"] = (near["c_ask"] - near["c_bid"]) + (near["p_ask"] - near["p_bid"])
    near = near.sort_values("pair_spd").head(12)
    # Robust weighted median: use inverse spread^2 weighting around median filter
    med = float(near["F_i"].median())
    mad = float(np.median(np.abs(near["F_i"] - med)))
    if mad > 0:
        keep = near[np.abs(near["F_i"] - med) <= max(3.0 * mad, 0.005 * spot)]
        if not keep.empty:
            near = keep
    w = 1.0 / np.maximum(near["pair_spd"].to_numpy(dtype=float), 0.01) ** 2
    F_est = float(np.sum(w * near["F_i"].to_numpy(dtype=float)) / np.sum(w))

    # Guard against wild deep-dividend/stale quotes
    if not (0.85 * spot <= F_est <= 1.15 * spot):
        F_est = spot * np.exp((r - fallback_q) * T)
        return float(F_est), float(fallback_q), 0

    q_imp = float(r - np.log(F_est / spot) / T)
    q_imp = float(np.clip(q_imp, -0.02, 0.08))
    F_clean = float(spot * np.exp((r - q_imp) * T))
    return F_clean, q_imp, int(len(near))


def fetch_and_cache_spy_chain(
    data_dir: Path | str,
    ticker: str = "SPY",
    max_expiries: int = 8,
    min_dte: int = 7,
    max_dte: int = 190,
) -> Tuple[pd.DataFrame, Dict]:
    """Fetch a listed equity/ETF option chain, filter clean OTM quotes, and cache locally."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    tk = yf.Ticker(ticker)
    hist = tk.history(period="10d")
    if hist.empty:
        raise RuntimeError(f"Failed to fetch spot history for {ticker}.")
    spot = float(hist["Close"].dropna().iloc[-1])
    asof_date = pd.Timestamp(hist.index[-1]).tz_localize(None).normalize()
    r = _latest_irx_rate()

    expirations = list(tk.options or [])
    if not expirations:
        raise RuntimeError(f"No listed option expirations returned for {ticker}.")

    # Select well-spaced expirations across [min_dte, max_dte]
    candidates = []
    for exp_str in expirations:
        exp_dt = pd.Timestamp(exp_str)
        dte = int((exp_dt - asof_date).days)
        if min_dte <= dte <= max_dte:
            candidates.append((dte, exp_str))
    if not candidates:
        raise RuntimeError(f"No expirations found for {ticker} in [{min_dte}, {max_dte}] DTE.")

    # Target monthly-like spacing across available expiries
    target_dtes = np.array([14, 21, 30, 45, 60, 90, 120, 165], dtype=float)
    chosen: List[Tuple[int, str]] = []
    used = set()
    for td in target_dtes:
        best = min(candidates, key=lambda x: abs(x[0] - td))
        if best[1] not in used:
            chosen.append(best)
            used.add(best[1])
        if len(chosen) >= max_expiries:
            break
    if len(chosen) < min(max_expiries, len(candidates)):
        for c in candidates:
            if c[1] not in used:
                chosen.append(c)
                used.add(c[1])
            if len(chosen) >= max_expiries:
                break
    chosen = sorted(chosen, key=lambda x: x[0])

    rows: List[pd.DataFrame] = []
    expiry_meta: Dict[str, Dict] = {}

    for dte, exp_str in chosen:
        T = dte / 365.0
        chain = tk.option_chain(exp_str)
        calls = chain.calls.copy()
        puts = chain.puts.copy()
        if calls.empty or puts.empty:
            continue

        F, q_imp, n_pcp = _extract_forward_pcp(calls, puts, spot, T, r)

        # Clean OTM puts (K < F) and OTM calls (K >= F)
        otm_puts = puts[puts["strike"] < F].copy()
        otm_puts["option_type"] = "put"
        otm_puts["is_call"] = False

        otm_calls = calls[calls["strike"] >= F].copy()
        otm_calls["option_type"] = "call"
        otm_calls["is_call"] = True

        df = pd.concat([otm_puts, otm_calls], ignore_index=True)
        df = df[(df["bid"] > 0) & (df["ask"] > df["bid"])].copy()
        df["mid"] = 0.5 * (df["bid"] + df["ask"])
        df["rel_spread"] = (df["ask"] - df["bid"]) / df["mid"]
        df["k"] = np.log(df["strike"] / F)
        df = df[(df["rel_spread"] <= 0.35) & (df["k"].abs() <= 0.45)].copy()

        # Require meaningful minimum price to avoid penny deep-OTM noise
        df = df[df["mid"] >= 0.05].copy()
        if df.empty:
            continue

        df["expiry"] = exp_str
        df["dte"] = dte
        df["T"] = T
        df["spot"] = spot
        df["forward"] = F
        df["r"] = r
        df["q_imp"] = q_imp

        df["bid_iv"] = implied_vol(df["bid"], spot, df["strike"], T, r, q_imp, df["is_call"])
        df["mid_iv"] = implied_vol(df["mid"], spot, df["strike"], T, r, q_imp, df["is_call"])
        df["ask_iv"] = implied_vol(df["ask"], spot, df["strike"], T, r, q_imp, df["is_call"])

        df = df.dropna(subset=["mid_iv", "bid_iv", "ask_iv"]).copy()
        df = df[(df["mid_iv"] > 0.03) & (df["mid_iv"] < 2.0) & (df["ask_iv"] >= df["bid_iv"])].copy()
        if len(df) < 8:
            continue

        keep_cols = [
            "expiry",
            "dte",
            "T",
            "option_type",
            "is_call",
            "strike",
            "k",
            "bid",
            "mid",
            "ask",
            "rel_spread",
            "bid_iv",
            "mid_iv",
            "ask_iv",
            "volume",
            "openInterest",
            "spot",
            "forward",
            "r",
            "q_imp",
        ]
        rows.append(df[keep_cols])
        expiry_meta[exp_str] = {
            "dte": dte,
            "T": T,
            "forward": round(F, 4),
            "q_imp": round(q_imp, 6),
            "pcp_pairs": n_pcp,
            "n_quotes": int(len(df)),
        }

    if not rows:
        raise RuntimeError(f"No clean OTM option slices survived filtering for {ticker}.")

    out_df = pd.concat(rows, ignore_index=True).sort_values(["T", "strike"]).reset_index(drop=True)
    meta = {
        "ticker": ticker,
        "asof_date": asof_date.strftime("%Y-%m-%d"),
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spot": round(spot, 4),
        "r_irx": round(r, 6),
        "n_expiries": len(expiry_meta),
        "n_quotes": int(len(out_df)),
        "expiries": expiry_meta,
    }

    out_df.to_csv(data_path / "spy_chain_snapshot.csv", index=False)
    with open(data_path / "spy_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out_df, meta


def fetch_and_cache_history(
    data_dir: Path | str,
    start: str = "2022-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch and cache daily SPY, ^VIX, ^VIX3M, and ^IRX closes."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    tickers = ["SPY", "^VIX", "^VIX3M", "^IRX"]
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    if raw.empty:
        raise RuntimeError("Empty history returned by yfinance.")

    close = raw["Close"].copy()
    if isinstance(close, pd.Series):
        raise RuntimeError("Expected multi-ticker Close frame.")

    # Use Adj Close / Close: for SPY options hedging we want unadjusted market spot
    # (or Close; note yfinance Close is split-adjusted but not dividend-adjusted when auto_adjust=False).
    df = pd.DataFrame(
        {
            "spot": close["SPY"],
            "vix": close["^VIX"] / 100.0,
            "vix3m": close["^VIX3M"] / 100.0,
            "r": np.log1p(close["^IRX"].clip(lower=0.0) / 100.0),
        }
    )
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    # Forward-fill tiny holiday mismatches on rates/VIX3M (max 3 days), drop rows missing SPY/VIX
    df["vix3m"] = df["vix3m"].ffill(limit=3)
    df["r"] = df["r"].ffill(limit=3)
    df = df.dropna(subset=["spot", "vix", "vix3m", "r"]).sort_index()

    df.to_csv(data_path / "spy_vix_history.csv")
    return df


def load_cached_chain(data_dir: Path | str) -> Tuple[pd.DataFrame, Dict]:
    """Load cached SPY option chain snapshot and metadata from disk."""
    data_path = Path(data_dir)
    df = pd.read_csv(data_path / "spy_chain_snapshot.csv")
    with open(data_path / "spy_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return df, meta


def load_cached_history(data_dir: Path | str) -> pd.DataFrame:
    """Load cached SPY / VIX / VIX3M / IRX daily history from disk."""
    data_path = Path(data_dir)
    df = pd.read_csv(data_path / "spy_vix_history.csv", parse_dates=["date"], index_col="date")
    return df.sort_index()
