"""Unit tests verifying pricing identities, Greeks, SVI no-arbitrage, zero-lookahead, and PnL explain."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vol_pnl.bsm import bsm_greeks, bsm_price, implied_vol
from vol_pnl.hedging import BacktestConfig, run_delta_hedge_backtest
from vol_pnl.svi import calibrate_svi_slice, durrleman_g, raw_svi_derivatives, raw_svi_w


class TestBSMAndGreeks(unittest.TestCase):
    def test_put_call_parity(self):
        S = np.array([100.0, 450.0, 580.0])
        K = np.array([95.0, 460.0, 580.0])
        T = np.array([0.08, 0.25, 1.0])
        r = np.array([0.04, 0.05, 0.045])
        q = np.array([0.015, 0.013, 0.02])
        sigma = np.array([0.22, 0.18, 0.30])

        c = bsm_price(S, K, T, r, q, sigma, True)
        p = bsm_price(S, K, T, r, q, sigma, False)
        lhs = c - p
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        np.testing.assert_allclose(lhs, rhs, atol=1e-10)

    def test_greeks_match_finite_differences(self):
        S, K, T, r, q, sig = 520.0, 505.0, 0.18, 0.045, 0.013, 0.21
        for is_call in (True, False):
            g = bsm_greeks(S, K, T, r, q, sig, is_call)

            hS = 1e-4 * S
            p_up = bsm_price(S + hS, K, T, r, q, sig, is_call)
            p_dn = bsm_price(S - hS, K, T, r, q, sig, is_call)
            p_0 = bsm_price(S, K, T, r, q, sig, is_call)
            delta_fd = (p_up - p_dn) / (2.0 * hS)
            gamma_fd = (p_up - 2.0 * p_0 + p_dn) / (hS * hS)

            hSig = 1e-4
            v_up = bsm_price(S, K, T, r, q, sig + hSig, is_call)
            v_dn = bsm_price(S, K, T, r, q, sig - hSig, is_call)
            vega_fd = (v_up - v_dn) / (2.0 * hSig)
            volga_fd = (v_up - 2.0 * p_0 + v_dn) / (hSig * hSig)

            hT = 1e-5
            t_up = bsm_price(S, K, T + hT, r, q, sig, is_call)
            t_dn = bsm_price(S, K, T - hT, r, q, sig, is_call)
            theta_fd = -(t_up - t_dn) / (2.0 * hT)

            hR = 1e-5
            rho_fd = (bsm_price(S, K, T, r + hR, q, sig, is_call) - bsm_price(S, K, T, r - hR, q, sig, is_call)) / (2.0 * hR)

            vanna_fd = (
                bsm_price(S + hS, K, T, r, q, sig + hSig, is_call)
                - bsm_price(S + hS, K, T, r, q, sig - hSig, is_call)
                - bsm_price(S - hS, K, T, r, q, sig + hSig, is_call)
                + bsm_price(S - hS, K, T, r, q, sig - hSig, is_call)
            ) / (4.0 * hS * hSig)

            self.assertAlmostEqual(float(g["delta"]), delta_fd, places=6)
            self.assertAlmostEqual(float(g["gamma"]), gamma_fd, places=5)
            self.assertAlmostEqual(float(g["vega"]), vega_fd, places=4)
            self.assertAlmostEqual(float(g["theta"]), theta_fd, places=3)
            self.assertAlmostEqual(float(g["rho"]), rho_fd, places=3)
            self.assertAlmostEqual(float(g["vanna"]), vanna_fd, places=4)
            self.assertAlmostEqual(float(g["volga"]), volga_fd, places=3)

    def test_implied_vol_roundtrip(self):
        S, r, q = 500.0, 0.045, 0.012
        Ks = np.array([380.0, 440.0, 480.0, 500.0, 520.0, 560.0])
        Ts = np.array([0.04, 0.12, 0.25, 0.50, 0.75, 1.0])
        sigs = np.array([0.38, 0.26, 0.20, 0.17, 0.15, 0.14])
        is_calls = Ks >= S

        pxs = bsm_price(S, Ks, Ts, r, q, sigs, is_calls)
        rec = implied_vol(pxs, S, Ks, Ts, r, q, is_calls)
        np.testing.assert_allclose(rec, sigs, atol=1e-8)

        # Price below intrinsic should return NaN
        self.assertTrue(np.isnan(implied_vol(0.01, 500.0, 400.0, 0.1, 0.04, 0.01, True)))


class TestSVIAndNoArbitrage(unittest.TestCase):
    def test_svi_analytic_derivatives(self):
        params = (0.004, 0.08, -0.72, 0.02, 0.11)
        k = np.linspace(-0.4, 0.3, 15)
        w, wp, wpp = raw_svi_derivatives(k, params)
        h = 1e-5
        wp_fd = (raw_svi_w(k + h, params) - raw_svi_w(k - h, params)) / (2.0 * h)
        wpp_fd = (raw_svi_w(k + h, params) - 2.0 * w + raw_svi_w(k - h, params)) / (h * h)
        np.testing.assert_allclose(wp, wp_fd, atol=1e-7)
        np.testing.assert_allclose(wpp, wpp_fd, atol=1e-5)

    def test_durrleman_matches_positive_call_density(self):
        # Generate a well-behaved equity-like SVI slice and recover it
        true_params = (0.002, 0.06, -0.75, 0.02, 0.10)
        T = 0.25
        k = np.linspace(-0.30, 0.18, 35)
        iv = np.sqrt(raw_svi_w(k, true_params) / T)
        sl = calibrate_svi_slice(k, iv, T, expiry="SYNTH", dte=91)
        self.assertTrue(sl.butterfly_arb_free)
        self.assertLess(sl.rmse_iv_bps, 10.0)
        self.assertGreaterEqual(float(np.min(durrleman_g(np.linspace(-0.5, 0.3, 121), sl.params))), -1e-4)

        # Verify positive risk-neutral butterfly density (d^2 C / dK^2 >= 0)
        S, r, q = 500.0, 0.04, 0.01
        F = S * np.exp((r - q) * T)
        K_grid = F * np.exp(np.linspace(-0.35, 0.20, 80))
        iv_grid = sl.iv(np.log(K_grid / F))
        call_px = bsm_price(S, K_grid, T, r, q, iv_grid, True)
        dK = np.diff(K_grid)
        # Non-uniform second derivative sign check (convexity)
        slopes = np.diff(call_px) / dK
        self.assertTrue(np.all(np.diff(slopes) >= -1e-7))


class TestHedgingAndPnLExplain(unittest.TestCase):
    @staticmethod
    def _synthetic_history(n: int = 120, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2024-01-02", periods=n)
        rets = rng.normal(0.0003, 0.01, size=n)
        spot = 500.0 * np.cumprod(1.0 + rets)
        # Negative spot-vol correlation (equity leverage effect)
        dvix = -0.8 * rets + rng.normal(0.0, 0.005, size=n)
        vix = np.clip(0.16 + np.cumsum(dvix), 0.11, 0.45)
        vix3m = np.clip(vix * 0.92 + 0.02, 0.12, 0.42)
        r = np.full(n, 0.045)
        return pd.DataFrame({"spot": spot, "vix": vix, "vix3m": vix3m, "r": r}, index=dates)

    def test_exact_accounting_identity_and_2nd_order_r2(self):
        hist = self._synthetic_history(140, seed=7)
        cfg = BacktestConfig(
            structure="short_straddle",
            skew_regime="sticky_delta",
            delta_band=0.0,
            tc_bps=1.5,
            use_svi_skew=True,
            skew_svi_params=(0.001, 0.05, -0.72, 0.02, 0.10),
        )
        res, summary = run_delta_hedge_backtest(hist, cfg)
        diff = np.abs(res["explained_2nd"] + res["residual"] - res["actual_pnl"])
        self.assertLess(float(np.max(diff)), 1e-10)
        self.assertGreater(summary["r2_2nd_order"], summary["r2_1st_order"])
        self.assertGreater(summary["r2_2nd_order"], 0.95)

    def test_zero_lookahead_perturbation(self):
        hist1 = self._synthetic_history(110, seed=11)
        hist2 = hist1.copy()
        pivot = 70
        # Wildly shock future spot and VIX strictly AFTER pivot
        hist2.iloc[pivot + 1 :, hist2.columns.get_loc("spot")] *= 1.45
        hist2.iloc[pivot + 1 :, hist2.columns.get_loc("vix")] *= 2.1

        cfg = BacktestConfig(
            structure="short_25d_put",
            skew_regime="sticky_delta",
            delta_band=0.0,
            use_mv_delta=True,
            mv_window=40,
            mv_min_obs=15,
            skew_svi_params=(0.001, 0.05, -0.72, 0.02, 0.10),
        )
        res1, _ = run_delta_hedge_backtest(hist1, cfg)
        res2, _ = run_delta_hedge_backtest(hist2, cfg)

        # Every decision, Greek, causal beta, and hedge share up to and including pivot date must be identical
        pivot_dt = hist1.index[pivot]
        cols = ["target_delta", "beta_sv", "hedge_shares", "actual_pnl", "cum_pnl"]
        pd.testing.assert_frame_equal(
            res1.loc[:pivot_dt, cols],
            res2.loc[:pivot_dt, cols],
            atol=0.0,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
