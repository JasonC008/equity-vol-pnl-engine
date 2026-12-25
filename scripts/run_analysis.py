"""End-to-end SVI calibration, dynamic delta-hedging, and Greeks PnL-attribution pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vol_pnl import (
    BacktestConfig,
    SVISurface,
    durrleman_g,
    fetch_and_cache_history,
    fetch_and_cache_spy_chain,
    load_cached_chain,
    load_cached_history,
    run_delta_hedge_backtest,
    stress_window_summary,
)

# Clean institutional palette
NAVY = "#1B365D"
BLUE = "#2E6DA4"
TEAL = "#1F8A70"
AMBER = "#D9822B"
CRIMSON = "#B03A2E"
SLATE = "#5D6D7E"
PURPLE = "#6C4AB6"
LIGHT_GRAY = "#EAECEE"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#BDC3C7",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D5DBDB",
        "legend.fontsize": 8.2,
        "figure.facecolor": "white",
    }
)


def plot_svi_surface(chain_df: pd.DataFrame, meta: dict, surface: SVISurface, cal_report: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    fig.suptitle(
        f"Listed {meta['ticker']} Option Chain — Gatheral Raw SVI Surface & Static No-Arbitrage Diagnostics "
        f"(Spot={meta['spot']:.2f}, As-of {meta['asof_date']})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    # Select 3 representative slices: short, ~30-60D, longest
    n_sl = len(surface.slices)
    pick_idxs = sorted(set([0, min(n_sl // 2, n_sl - 1), n_sl - 1]))
    colors = [CRIMSON, NAVY, TEAL]

    # Panel 1: Market bid-ask IV bars vs SVI fits
    ax = axes[0, 0]
    k_line = np.linspace(-0.35, 0.22, 200)
    for col, idx in zip(colors, pick_idxs):
        sl = surface.slices[idx]
        sub = chain_df[chain_df["expiry"] == sl.expiry].sort_values("k")
        sub = sub[(sub["k"] >= -0.35) & (sub["k"] <= 0.22)]
        ax.vlines(sub["k"], sub["bid_iv"] * 100, sub["ask_iv"] * 100, color=col, alpha=0.45, linewidth=1.6)
        ax.scatter(sub["k"], sub["mid_iv"] * 100, color=col, s=14, alpha=0.75, zorder=3)
        ax.plot(
            k_line,
            sl.iv(k_line) * 100,
            color=col,
            linewidth=2.0,
            label=f"{sl.expiry} ({sl.dte}D) | RMSE={sl.rmse_iv_bps:.0f} bps, {sl.pct_within_bid_ask:.0f}% in B/A",
        )
    ax.axvline(0.0, color=SLATE, linestyle=":", linewidth=1.0)
    ax.set_title("SVI Smile Fit vs. Market Bid–Ask IV Quotes")
    ax.set_xlabel(r"Log-Moneyness $k = \ln(K / F)$")
    ax.set_ylabel("Implied Volatility (%)")
    ax.legend(loc="upper right")

    # Panel 2: Total implied variance curves w(k, T) (calendar-spread arb check)
    ax = axes[0, 1]
    cmap = plt.cm.viridis(np.linspace(0.12, 0.9, len(surface.slices)))
    k_cal = np.linspace(-0.38, 0.24, 200)
    for col, sl in zip(cmap, surface.slices):
        ax.plot(k_cal, sl.total_variance(k_cal) * 100, color=col, linewidth=1.7, label=f"{sl.dte}D")
    cal_badge = "PASS" if cal_report["calendar_arb_free"] else f"{cal_report['n_pair_violations']} VIOLATIONS"
    ax.set_title(f"Total Variance Curves $w(k, T)$ — Calendar Arb Check: {cal_badge}")
    ax.set_xlabel(r"Log-Moneyness $k = \ln(K / F)$")
    ax.set_ylabel(r"Total Variance $w(k,T) \times 100$")
    ax.legend(ncol=2, fontsize=7.6, title="DTE", title_fontsize=8)

    # Panel 3: Durrleman g(k) butterfly arbitrage check
    ax = axes[1, 0]
    k_g = np.linspace(-0.6, 0.4, 240)
    for col, sl in zip(cmap, surface.slices):
        ax.plot(k_g, durrleman_g(k_g, sl.params), color=col, linewidth=1.6, label=f"{sl.dte}D (min={sl.min_durrleman_g:.2f})")
    ax.axhline(0.0, color=CRIMSON, linestyle="--", linewidth=1.3, label="No-Arb Floor (g=0)")
    n_bfly_ok = sum(sl.butterfly_arb_free for sl in surface.slices)
    ax.set_title(f"Durrleman Butterfly Function $g(k)$ — {n_bfly_ok}/{len(surface.slices)} Slices Arb-Free")
    ax.set_xlabel(r"Log-Moneyness $k = \ln(K / F)$")
    ax.set_ylabel("g(k)")
    ax.set_ylim(bottom=min(-0.08, min(sl.min_durrleman_g for sl in surface.slices) - 0.05))
    ax.legend(ncol=2, fontsize=7.4, loc="upper center")

    # Panel 4: Surface heatmap across (k, DTE)
    ax = axes[1, 1]
    k_hm = np.linspace(-0.30, 0.20, 60)
    dte_hm = np.linspace(surface.slices[0].dte, surface.slices[-1].dte, 50)
    Z = np.array([surface.iv(k_hm, d / 365.0) * 100 for d in dte_hm])
    im = ax.contourf(k_hm, dte_hm, Z, levels=18, cmap="RdYlBu_r")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Implied Vol (%)")
    ax.axvline(0.0, color="white", linestyle=":", linewidth=1.1, alpha=0.85)
    ax.set_title("Interpolated SVI Implied Volatility Surface (%)")
    ax.set_xlabel(r"Log-Moneyness $k = \ln(K / F)$")
    ax.set_ylabel("Days to Expiry (DTE)")

    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pnl_explain(res: pd.DataFrame, summary: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})
    start_s = res.index[0].strftime("%Y-%m-%d")
    end_s = res.index[-1].strftime("%Y-%m-%d")
    fig.suptitle(
        f"Short 30D SPY ATM Straddle (100x, Daily Delta-Hedged, Sticky-Delta) — 2nd-Order Greeks PnL Explain ({start_s} to {end_s})",
        fontsize=11.3,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Waterfall of cumulative PnL attribution
    ax = axes[0]
    comp = summary["components_total"]
    labels = ["Theta", "Gamma", "Vega", "Vanna", "Volga", "Delta\nResid.", "Carry", "TC", "Taylor\nResid.", "Actual\nPnL"]
    vals = [
        comp["theta_pnl"],
        comp["gamma_pnl"],
        comp["vega_pnl"],
        comp["vanna_pnl"],
        comp["volga_pnl"],
        comp["delta_pnl"],
        comp["carry_pnl"],
        comp["tc_pnl"],
        comp["residual"],
        summary["total_pnl"],
    ]
    running = 0.0
    bottoms = []
    bar_colors = []
    for i, v in enumerate(vals):
        if i == len(vals) - 1:
            bottoms.append(0.0)
            bar_colors.append(NAVY)
        else:
            bottoms.append(running if v >= 0 else running + v)
            running += v
            bar_colors.append(TEAL if v >= 0 else CRIMSON)

    x = np.arange(len(labels))
    bars = ax.bar(x, [abs(v) for v in vals], bottom=bottoms, color=bar_colors, width=0.68, edgecolor="white", linewidth=0.7)
    ax.axhline(0.0, color=SLATE, linewidth=0.9)
    # Connector lines
    run_line = 0.0
    for i in range(len(vals) - 1):
        run_line += vals[i]
        ax.plot([i + 0.34, i + 0.66], [run_line, run_line], color=SLATE, linewidth=0.7, linestyle=":")
    # Direct value labels
    yrange = max(max(b + abs(v) for b, v in zip(bottoms, vals)) - min(bottoms), 1.0)
    for i, (b, v) in enumerate(zip(bottoms, vals)):
        if v >= 0:
            ytxt = b + abs(v) + 0.025 * yrange
            va = "bottom"
        else:
            ytxt = b - 0.025 * yrange
            va = "top"
        ax.text(i, ytxt, f"${v:,.0f}", ha="center", va=va, fontsize=7.2, fontweight="bold" if i == len(vals) - 1 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Cumulative PnL ($ per 100-share contract)")
    ax.set_title("Cumulative Greeks PnL Attribution Waterfall")
    ax.margins(y=0.14)

    # Panel 2: Daily 1st-order vs 2nd-order explain scatter
    ax = axes[1]
    y = res["pure_actual"].to_numpy()
    p1 = res["pure_1st"].to_numpy()
    p2 = res["pure_2nd"].to_numpy()
    lim = max(np.percentile(np.abs(y), 99.5), 100.0) * 1.15
    ax.scatter(
        p1,
        y,
        s=13,
        alpha=0.45,
        color=AMBER,
        label=f"1st-Order (Δ+Θ+V) | R²={summary['r2_1st_order']:.4f}, RMSE=${summary['rmse_1st_order']:.0f}",
    )
    ax.scatter(
        p2,
        y,
        s=13,
        alpha=0.65,
        color=NAVY,
        label=f"2nd-Order (+Γ+Vanna+Volga) | R²={summary['r2_2nd_order']:.4f}, RMSE=${summary['rmse_2nd_order']:.0f}",
    )
    ax.plot([-lim, lim], [-lim, lim], color=CRIMSON, linestyle="--", linewidth=1.2, label="Perfect Explain (y = x)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_title("Daily Greeks Model-Predicted vs. Actual MtM PnL")
    ax.set_xlabel("Predicted Daily PnL ($)")
    ax.set_ylabel("Actual Daily Pre-TC/Carry PnL ($)")
    ax.legend(loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_stress_regimes(res: pd.DataFrame, windows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 8.2), gridspec_kw={"height_ratios": [1.0, 1.15]})
    fig.suptitle(
        "Short 30D SPY ATM Straddle — Real Vol-Shock Stress Regimes & Greeks PnL Attribution",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: SPY, VIX, and shaded stress windows + cumulative PnL
    ax = axes[0]
    ax.plot(res.index, res["cum_pnl"], color=NAVY, linewidth=1.7, label="Cumulative Delta-Hedged PnL ($)")
    ax.axhline(0.0, color=SLATE, linewidth=0.8, linestyle=":")
    ax2 = ax.twinx()
    ax2.plot(res.index, res["vix"] * 100, color=AMBER, linewidth=1.1, alpha=0.65, label="^VIX (%)")
    ax2.set_ylabel("^VIX Level (%)", color=AMBER)
    ax2.tick_params(axis="y", labelcolor=AMBER)
    ax2.grid(False)

    win_colors = [CRIMSON, PURPLE]
    for w, wc in zip(windows, win_colors):
        if w["n_days"] > 0:
            s_dt, e_dt = pd.Timestamp(w["start"]), pd.Timestamp(w["end"])
            ax.axvspan(s_dt, e_dt, color=wc, alpha=0.16, label=f"{w['label']} (PnL ${w['actual_pnl']:,.0f})")

    ax.set_title("Cumulative Strategy PnL vs. Realized ^VIX Regimes (2022–2026)")
    ax.set_ylabel("Cumulative PnL ($)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=8.0)

    # Panel 2: Side-by-side grouped bar Greeks attribution for each stress window
    ax = axes[1]
    keys = ["theta_pnl", "gamma_pnl", "vega_pnl", "vanna_pnl", "volga_pnl", "tc_pnl", "residual", "actual_pnl"]
    names = ["Theta", "Gamma", "Vega", "Vanna", "Volga", "TC", "Residual", "Actual PnL"]
    x = np.arange(len(keys))
    width = 0.36
    for idx, (w, wc) in enumerate(zip(windows, win_colors)):
        if w["n_days"] == 0:
            continue
        vals = [w[k] for k in keys]
        offset = (idx - 0.5) * width if len(windows) > 1 else 0.0
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.94,
            color=wc,
            alpha=0.86,
            edgecolor="white",
            label=f"{w['label']} | SPY {w['spot_chg_pct']:+.1f}%, VIX {w['vix_start']:.1f}->{w['vix_peak']:.1f}",
        )
        for bar, v in zip(bars, vals):
            if abs(v) < 5:
                continue
            va = "bottom" if v >= 0 else "top"
            yoff = 12 if v >= 0 else -12
            ax.annotate(
                f"${v:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3 if v >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=7.3,
            )

    ax.axhline(0.0, color=SLATE, linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.0)
    ax.set_ylabel("Stress-Window PnL Attribution ($)")
    ax.set_title("2nd-Order Greeks Breakdown During Major Volatility Shocks")
    ax.legend(loc="upper right", fontsize=8.4)
    ax.margins(y=0.18)

    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_frontier_and_skew_delta(
    frontier_rows: list[dict],
    mv_comparison: dict,
    res_bsm_put: pd.DataFrame,
    res_mv_put: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.15))
    fig.suptitle(
        "Execution Frictions & Skew-Adjusted Hedging: Delta-Band Frontier and Causal Minimum-Variance Delta",
        fontsize=11.6,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Delta-band hedging frontier (TC drag vs daily PnL std)
    ax = axes[0]
    tcs = [r["total_tc"] for r in frontier_rows]
    stds = [r["daily_pnl_std"] for r in frontier_rows]
    bands = [r["delta_band"] for r in frontier_rows]
    rebs = [r["rebalance_pct"] for r in frontier_rows]
    ax.plot(tcs, stds, color=NAVY, linewidth=2.0, zorder=2)
    sc = ax.scatter(tcs, stds, c=bands, cmap="viridis", s=78, edgecolor="white", linewidth=0.9, zorder=3)
    offsets = {
        0.00: (6, 22),
        0.02: (-18, -28),
        0.05: (-40, -16),
        0.08: (-22, 14),
        0.12: (-28, -15),
        0.18: (8, 5),
        0.25: (8, 5),
        0.35: (8, -4),
    }
    for tc, sd, b, rp in zip(tcs, stds, bands, rebs):
        label = f"Daily ({rp:.0f}%)" if b == 0 else f"±{b:.2f} ({rp:.0f}%)"
        dx, dy = offsets.get(b, (6, 6))
        use_arrow = b in (0.00, 0.02, 0.05, 0.08)
        ax.annotate(
            label,
            (tc, sd),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center" if b in (0.00, 0.02) else "left",
            fontsize=7.3,
            arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7) if use_arrow else None,
        )
    ax.set_xlim(min(tcs) - 45, max(tcs) + 90)
    ax.set_ylim(min(stds) - 2.2, max(stds) + 1.8)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Delta Band (Fraction of 100 Shares)")
    ax.set_title("Delta-Band Hedging Frontier (1.5 bps Half-Spread, Short Straddle)")
    ax.set_xlabel("Cumulative Underlying Hedging Transaction Cost ($)")
    ax.set_ylabel("Daily Hedged PnL Std Dev ($)")

    # Panel 2: Rolling causal spot-vol beta + Sticky-Strike vs Sticky-Delta MV comparison
    ax = axes[1]
    beta_s = res_mv_put["beta_sv"]
    ax.plot(beta_s.index, beta_s, color=BLUE, linewidth=1.35, label="Causal 63D Spot–Vol Beta (ΔVIX / ret)")
    ax.axhline(0.0, color=SLATE, linewidth=0.9, linestyle=":")
    ax.fill_between(beta_s.index, beta_s, 0.0, where=beta_s < 0, color=BLUE, alpha=0.14)
    ax.set_title("Causal Spot–Vol Beta & MV Delta Variance Check")
    ax.set_ylabel(r"Estimated $\hat{\beta}_{\mathrm{SV}} = \Delta\sigma / (\Delta S/S)$")
    ax.set_ylim(min(float(beta_s.min()) - 0.15, -2.7), 0.25)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=9))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    def _line(label: str, key_bsm: str, key_mv: str) -> str:
        sb = mv_comparison[key_bsm]["daily_pnl_std"]
        sm = mv_comparison[key_mv]["daily_pnl_std"]
        return f"{label:<21s}${sb:3.0f} -> ${sm:3.0f} ({100.0*(sm/sb-1.0):+5.1f}%)"

    box_txt = "\n".join(
        [
            "Daily PnL Std: BSM -> MV Delta (w=63D, causal)",
            "Sticky-Strike (no skew slide double-count):",
            "  " + _line("ATM Straddle:", "short_straddle_sticky_strike_bsm", "short_straddle_sticky_strike_mv"),
            "  " + _line("Short 25D Put:", "short_25d_put_sticky_strike_bsm", "short_25d_put_sticky_strike_mv"),
            "  " + _line("25D Risk Rev:", "risk_reversal_25d_sticky_strike_bsm", "risk_reversal_25d_sticky_strike_mv"),
            "Sticky-Delta (full β_VIX over-hedges):",
            "  " + _line("ATM Straddle:", "short_straddle_sticky_delta_bsm", "short_straddle_sticky_delta_mv"),
            "  " + _line("Short 25D Put:", "short_25d_put_sticky_delta_bsm", "short_25d_put_sticky_delta_mv"),
        ]
    )
    ax.text(
        0.025,
        0.035,
        box_txt,
        transform=ax.transAxes,
        fontsize=6.9,
        va="bottom",
        ha="left",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#BDC3C7", alpha=0.95),
    )
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SVI Vol-Surface & Greeks PnL-Attribution Analysis")
    parser.add_argument("--fetch", action="store_true", help="Fetch fresh SPY chain & history from Yahoo Finance")
    parser.add_argument("--history-start", default="2022-01-01", help="Start date for SPY/VIX history")
    args = parser.parse_args()

    data_dir = ROOT / "data"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    chain_file = data_dir / "spy_chain_snapshot.csv"
    hist_file = data_dir / "spy_vix_history.csv"

    if args.fetch or not chain_file.exists() or not hist_file.exists():
        print("Fetching live SPY option chain and daily SPY/VIX/VIX3M/IRX history...")
        chain_df, meta = fetch_and_cache_spy_chain(data_dir, ticker="SPY", max_expiries=8, min_dte=7, max_dte=190)
        history = fetch_and_cache_history(data_dir, start=args.history_start)
        print(f"Cached {len(chain_df)} OTM option quotes across {meta['n_expiries']} expiries (spot={meta['spot']:.2f}).")
        print(f"Cached {len(history)} trading days ({history.index[0].date()} -> {history.index[-1].date()}).")
    else:
        chain_df, meta = load_cached_chain(data_dir)
        history = load_cached_history(data_dir)
        print(f"Loaded cached SPY chain ({len(chain_df)} quotes, as-of {meta['asof_date']}) and history ({len(history)} days).")

    # 1. Calibrate Gatheral Raw SVI surface
    surface = SVISurface.from_chain_df(chain_df)
    cal_report = surface.calendar_arbitrage_report()
    skew_prof = surface.extract_normalized_skew_profile(target_dte=30)
    svi_table = surface.summary_table()

    print("\n=== SVI Surface Calibration Summary ===")
    print(svi_table[["expiry", "dte", "n_quotes", "rmse_iv_bps", "pct_within_bid_ask", "min_durrleman_g", "butterfly_arb_free"]].to_string(index=False))
    print(f"Calendar Arbitrage Free: {cal_report['calendar_arb_free']} (worst w diff: {cal_report['worst_w_diff']})")
    print(
        f"Ref 30D Slice ({skew_prof['ref_expiry']}, {skew_prof['ref_dte']}D): "
        f"ATM IV={skew_prof['atm_iv']*100:.2f}%, d(vol)/dk={skew_prof['slope_abs']:.3f}"
    )

    ref_svi_params = skew_prof["svi_params"]
    ref_T = skew_prof["ref_dte"] / 365.0
    ref_atm = skew_prof["atm_iv"]

    # 2. Baseline Short 30D ATM Straddle (Sticky-Delta, daily hedge)
    base_cfg = BacktestConfig(
        structure="short_straddle",
        skew_regime="sticky_delta",
        delta_band=0.0,
        tc_bps=1.5,
        skew_svi_params=ref_svi_params,
        skew_ref_T=ref_T,
        skew_ref_atm_iv=ref_atm,
    )
    res_base, sum_base = run_delta_hedge_backtest(history, base_cfg)

    # Compare Sticky-Strike baseline
    ss_cfg = BacktestConfig(
        structure="short_straddle",
        skew_regime="sticky_strike",
        delta_band=0.0,
        tc_bps=1.5,
        skew_svi_params=ref_svi_params,
        skew_ref_T=ref_T,
        skew_ref_atm_iv=ref_atm,
    )
    _, sum_ss = run_delta_hedge_backtest(history, ss_cfg)

    print("\n=== Baseline Short 30D ATM Straddle (Daily Hedged, 1.5 bps TC) ===")
    print(f"Sticky-Delta  | Total PnL=${sum_base['total_pnl']:,.2f} | Sharpe={sum_base['sharpe']:.3f} | 1st-Ord R²={sum_base['r2_1st_order']:.4f} -> 2nd-Ord R²={sum_base['r2_2nd_order']:.4f} | TC=${sum_base['total_tc']:,.2f}")
    print(f"Sticky-Strike | Total PnL=${sum_ss['total_pnl']:,.2f} | Sharpe={sum_ss['sharpe']:.3f} | 1st-Ord R²={sum_ss['r2_1st_order']:.4f} -> 2nd-Ord R²={sum_ss['r2_2nd_order']:.4f} | TC=${sum_ss['total_tc']:,.2f}")

    # 3. Stress regime attribution (Aug 2024 Yen-Carry / VIX Spike & Apr 2025 Tariff Shock)
    stress_windows = [
        stress_window_summary(res_base, "2024-07-24", "2024-08-20", "Aug 2024 VIX Shock"),
        stress_window_summary(res_base, "2025-03-28", "2025-04-25", "Apr 2025 Tariff Shock"),
    ]
    print("\n=== Stress Window Greeks PnL Attribution (Short ATM Straddle) ===")
    for w in stress_windows:
        print(
            f"{w['label']} ({w['start']}..{w['end']}): SPY {w['spot_chg_pct']:+.2f}%, VIX {w['vix_start']:.1f}->{w['vix_peak']:.1f} | "
            f"Actual=${w['actual_pnl']:,.0f} | Theta=${w['theta_pnl']:,.0f} Gamma=${w['gamma_pnl']:,.0f} "
            f"Vega=${w['vega_pnl']:,.0f} Vanna=${w['vanna_pnl']:,.0f} Volga=${w['volga_pnl']:,.0f} Resid=${w['residual']:,.0f}"
        )

    # 4. Delta-band hedging frontier
    bands = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35]
    frontier_rows = []
    for b in bands:
        c = BacktestConfig(
            structure="short_straddle",
            skew_regime="sticky_delta",
            delta_band=b,
            tc_bps=1.5,
            skew_svi_params=ref_svi_params,
            skew_ref_T=ref_T,
            skew_ref_atm_iv=ref_atm,
        )
        _, sm = run_delta_hedge_backtest(history, c)
        frontier_rows.append(
            {
                "delta_band": b,
                "rebalance_pct": sm["rebalance_pct"],
                "ann_turnover_notional_x": sm["ann_turnover_notional_x"],
                "total_tc": sm["total_tc"],
                "daily_pnl_std": sm["daily_pnl_std"],
                "total_pnl": sm["total_pnl"],
                "sharpe": sm["sharpe"],
            }
        )
    print("\n=== Delta-Band Hedging Frontier ===")
    print(pd.DataFrame(frontier_rows).to_string(index=False))

    # 5. Skew-adjusted (MV) delta vs BSM delta across 3 structures & both skew regimes
    mv_comparison = {}
    res_map = {}
    for regime in ["sticky_delta", "sticky_strike"]:
        for struct in ["short_straddle", "short_25d_put", "risk_reversal_25d"]:
            for use_mv in [False, True]:
                key = f"{struct}_{regime}_{'mv' if use_mv else 'bsm'}"
                c = BacktestConfig(
                    structure=struct,
                    skew_regime=regime,
                    delta_band=0.0,
                    tc_bps=1.5,
                    use_mv_delta=use_mv,
                    mv_window=63,
                    mv_min_obs=21,
                    skew_svi_params=ref_svi_params,
                    skew_ref_T=ref_T,
                    skew_ref_atm_iv=ref_atm,
                )
                r_df, sm = run_delta_hedge_backtest(history, c)
                mv_comparison[key] = sm
                res_map[key] = r_df

    print("\n=== BSM vs. Causal Minimum-Variance (Skew-Adjusted) Delta ===")
    for regime in ["sticky_delta", "sticky_strike"]:
        print(f"  [{regime}]")
        for struct in ["short_straddle", "short_25d_put", "risk_reversal_25d"]:
            b_sm = mv_comparison[f"{struct}_{regime}_bsm"]
            m_sm = mv_comparison[f"{struct}_{regime}_mv"]
            pct = 100.0 * (m_sm["daily_pnl_std"] / b_sm["daily_pnl_std"] - 1.0)
            print(
                f"    {struct:18s} | BSM Std=${b_sm['daily_pnl_std']:,.2f} -> MV Std=${m_sm['daily_pnl_std']:,.2f} ({pct:+.1f}%) | "
                f"BSM Sharpe={b_sm['sharpe']:.3f} vs MV Sharpe={m_sm['sharpe']:.3f} | TC ${b_sm['total_tc']:,.0f} vs ${m_sm['total_tc']:,.0f}"
            )

    # 6. Generate 4 charts
    plot_svi_surface(chain_df, meta, surface, cal_report, out_dir / "01_svi_vol_surface.png")
    plot_pnl_explain(res_base, sum_base, out_dir / "02_pnl_explain_waterfall.png")
    plot_stress_regimes(res_base, stress_windows, out_dir / "03_stress_regime_attribution.png")
    plot_frontier_and_skew_delta(
        frontier_rows,
        mv_comparison,
        res_map["short_25d_put_sticky_strike_bsm"],
        res_map["short_25d_put_sticky_strike_mv"],
        out_dir / "04_hedging_frontier_and_skew_delta.png",
    )

    # 7. Save JSON summary
    payload = {
        "chain_meta": meta,
        "history_range": {
            "start": history.index[0].strftime("%Y-%m-%d"),
            "end": history.index[-1].strftime("%Y-%m-%d"),
            "n_days": int(len(history)),
        },
        "svi_slices": svi_table.to_dict(orient="records"),
        "calendar_arbitrage": cal_report,
        "ref_skew_profile": {k: v for k, v in skew_prof.items() if k != "svi_params"},
        "baseline_sticky_delta": sum_base,
        "baseline_sticky_strike": sum_ss,
        "stress_windows": stress_windows,
        "delta_band_frontier": frontier_rows,
        "mv_delta_comparison": {
            k: {
                "daily_pnl_std": v["daily_pnl_std"],
                "ann_vol": v["ann_vol"],
                "total_pnl": v["total_pnl"],
                "sharpe": v["sharpe"],
                "total_tc": v["total_tc"],
                "max_drawdown": v["max_drawdown"],
            }
            for k, v in mv_comparison.items()
        },
    }
    with open(out_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved 4 charts and summary_metrics.json to {out_dir}")


if __name__ == "__main__":
    main()
