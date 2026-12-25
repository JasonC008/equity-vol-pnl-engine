"""Vectorized forward-form Black-Scholes-Merton pricing, Greeks, and IV solver."""

from __future__ import annotations

from typing import Dict, Union

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

ArrayLike = Union[float, np.ndarray]

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _prepare_inputs(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    q: ArrayLike,
    sigma: ArrayLike,
    is_call: ArrayLike,
):
    S_a, K_a, T_a, r_a, q_a, sig_a, call_a = np.broadcast_arrays(
        np.asarray(S, dtype=float),
        np.asarray(K, dtype=float),
        np.asarray(T, dtype=float),
        np.asarray(r, dtype=float),
        np.asarray(q, dtype=float),
        np.asarray(sigma, dtype=float),
        np.asarray(is_call, dtype=bool),
    )
    return S_a, K_a, T_a, r_a, q_a, sig_a, call_a


def bsm_price(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    q: ArrayLike,
    sigma: ArrayLike,
    is_call: ArrayLike,
) -> np.ndarray:
    """European option price using forward-form Black-Scholes-Merton.

    Parameters
    ----------
    S, K, T, r, q, sigma : float or ndarray
        Spot price, strike, time to expiry (years), continuously compounded
        risk-free rate, continuous dividend yield, and annualized volatility.
    is_call : bool or ndarray
        True for call options, False for put options.
    """
    S_a, K_a, T_a, r_a, q_a, sig_a, call_a = _prepare_inputs(S, K, T, r, q, sigma, is_call)
    scalar = S_a.ndim == 0
    intrinsic = np.where(call_a, np.maximum(S_a - K_a, 0.0), np.maximum(K_a - S_a, 0.0))

    live = (T_a > 0.0) & (sig_a > 0.0) & (S_a > 0.0) & (K_a > 0.0)
    price = intrinsic.copy()

    if np.any(live):
        S_l = S_a[live]
        K_l = K_a[live]
        T_l = T_a[live]
        r_l = r_a[live]
        q_l = q_a[live]
        sig_l = sig_a[live]
        c_l = call_a[live]

        df_r = np.exp(-r_l * T_l)
        df_q = np.exp(-q_l * T_l)
        F = S_l * (df_q / df_r)
        vol_sqrt_t = sig_l * np.sqrt(T_l)
        d1 = (np.log(F / K_l) + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        call_px = df_r * (F * ndtr(d1) - K_l * ndtr(d2))
        put_px = df_r * (K_l * ndtr(-d2) - F * ndtr(-d1))
        price[live] = np.where(c_l, call_px, put_px)

    # Zero-vol discounted forward payoff edge case (T > 0, sigma <= 0)
    zero_vol = (T_a > 0.0) & (sig_a <= 0.0) & (S_a > 0.0) & (K_a > 0.0)
    if np.any(zero_vol):
        df_r = np.exp(-r_a[zero_vol] * T_a[zero_vol])
        F = S_a[zero_vol] * np.exp((r_a[zero_vol] - q_a[zero_vol]) * T_a[zero_vol])
        price[zero_vol] = np.where(
            call_a[zero_vol],
            df_r * np.maximum(F - K_a[zero_vol], 0.0),
            df_r * np.maximum(K_a[zero_vol] - F, 0.0),
        )

    return float(price) if scalar else price


def bsm_greeks(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    q: ArrayLike,
    sigma: ArrayLike,
    is_call: ArrayLike,
) -> Dict[str, np.ndarray]:
    """Exact analytical 1st- and 2nd-order Black-Scholes-Merton Greeks.

    Conventions:
    - ``vega``: dV / d(sigma) per 1.00 (100 vol pts) unit of volatility.
    - ``theta``: dV / dt per calendar year (i.e. -dV / dT; negative for long options).
    - ``rho``: dV / dr per 1.00 rate unit.
    - ``vanna``: d^2 V / (dS d(sigma)).
    - ``volga``: d^2 V / d(sigma)^2 (also known as vomma).
    """
    S_a, K_a, T_a, r_a, q_a, sig_a, call_a = _prepare_inputs(S, K, T, r, q, sigma, is_call)
    shape = S_a.shape

    price = np.where(call_a, np.maximum(S_a - K_a, 0.0), np.maximum(K_a - S_a, 0.0))
    delta = np.where(
        call_a,
        np.where(S_a > K_a, 1.0, 0.0),
        np.where(S_a < K_a, -1.0, 0.0),
    ).astype(float)
    gamma = np.zeros(shape, dtype=float)
    vega = np.zeros(shape, dtype=float)
    theta = np.zeros(shape, dtype=float)
    rho = np.zeros(shape, dtype=float)
    vanna = np.zeros(shape, dtype=float)
    volga = np.zeros(shape, dtype=float)

    live = (T_a > 0.0) & (sig_a > 0.0) & (S_a > 0.0) & (K_a > 0.0)
    if np.any(live):
        S_l = S_a[live]
        K_l = K_a[live]
        T_l = T_a[live]
        r_l = r_a[live]
        q_l = q_a[live]
        sig_l = sig_a[live]
        c_l = call_a[live]

        sqrt_t = np.sqrt(T_l)
        vol_sqrt_t = sig_l * sqrt_t
        df_r = np.exp(-r_l * T_l)
        df_q = np.exp(-q_l * T_l)
        F = S_l * (df_q / df_r)

        d1 = (np.log(F / K_l) + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        phi_d1 = _norm_pdf(d1)
        N_d1 = ndtr(d1)
        N_d2 = ndtr(d2)
        N_md1 = ndtr(-d1)
        N_md2 = ndtr(-d2)

        price[live] = np.where(
            c_l,
            df_r * (F * N_d1 - K_l * N_d2),
            df_r * (K_l * N_md2 - F * N_md1),
        )
        delta[live] = np.where(c_l, df_q * N_d1, -df_q * N_md1)
        gamma[live] = df_q * phi_d1 / (S_l * vol_sqrt_t)
        vega_l = S_l * df_q * phi_d1 * sqrt_t
        vega[live] = vega_l

        decay = -S_l * df_q * phi_d1 * sig_l / (2.0 * sqrt_t)
        theta_c = decay - r_l * K_l * df_r * N_d2 + q_l * S_l * df_q * N_d1
        theta_p = decay + r_l * K_l * df_r * N_md2 - q_l * S_l * df_q * N_md1
        theta[live] = np.where(c_l, theta_c, theta_p)

        rho_c = K_l * T_l * df_r * N_d2
        rho_p = -K_l * T_l * df_r * N_md2
        rho[live] = np.where(c_l, rho_c, rho_p)

        vanna[live] = -df_q * phi_d1 * d2 / sig_l
        volga[live] = vega_l * d1 * d2 / sig_l

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
        "vanna": vanna,
        "volga": volga,
    }


def implied_vol(
    price: ArrayLike,
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    q: ArrayLike,
    is_call: ArrayLike,
    tol: float = 1e-10,
    max_iter: int = 40,
    sigma_min: float = 1e-5,
    sigma_max: float = 5.0,
) -> np.ndarray:
    """Safeguarded Newton-Raphson implied volatility solver with Brent fallback.

    Returns ``np.nan`` for quotes outside strict no-arbitrage bounds.
    """
    px_a, S_a, K_a, T_a, r_a, q_a, call_a = np.broadcast_arrays(
        np.asarray(price, dtype=float),
        np.asarray(S, dtype=float),
        np.asarray(K, dtype=float),
        np.asarray(T, dtype=float),
        np.asarray(r, dtype=float),
        np.asarray(q, dtype=float),
        np.asarray(is_call, dtype=bool),
    )
    scalar = px_a.ndim == 0
    out = np.full(px_a.shape, np.nan, dtype=float)

    flat_px = px_a.ravel()
    flat_S = S_a.ravel()
    flat_K = K_a.ravel()
    flat_T = T_a.ravel()
    flat_r = r_a.ravel()
    flat_q = q_a.ravel()
    flat_c = call_a.ravel()
    flat_out = out.ravel()

    for i in range(flat_px.size):
        p = float(flat_px[i])
        s = float(flat_S[i])
        k = float(flat_K[i])
        t = float(flat_T[i])
        rf = float(flat_r[i])
        qd = float(flat_q[i])
        c = bool(flat_c[i])

        if not (np.isfinite(p) and np.isfinite(s) and np.isfinite(k) and t > 0.0 and s > 0.0 and k > 0.0):
            continue

        df_r = np.exp(-rf * t)
        df_q = np.exp(-qd * t)
        lower = max(s * df_q - k * df_r, 0.0) if c else max(k * df_r - s * df_q, 0.0)
        upper = s * df_q if c else k * df_r

        if p <= lower + 1e-12 or p >= upper - 1e-12:
            continue

        # Initial guess: Brenner-Subrahmanyam clamped safely
        F = s * (df_q / df_r)
        guess = np.sqrt(2.0 * np.pi / t) * p / max(F, 1e-6)
        sig = float(np.clip(guess, 0.05, 1.5))

        converged = False
        for _ in range(max_iter):
            g = bsm_greeks(s, k, t, rf, qd, sig, c)
            diff = float(g["price"]) - p
            if abs(diff) < tol:
                flat_out[i] = sig
                converged = True
                break
            v = float(g["vega"])
            if v < 1e-10:
                break
            nxt = sig - diff / v
            if not (sigma_min < nxt < sigma_max):
                break
            if abs(nxt - sig) < tol:
                flat_out[i] = nxt
                converged = True
                break
            sig = nxt

        if not converged:
            def f_obj(x: float) -> float:
                return float(bsm_price(s, k, t, rf, qd, x, c)) - p

            fa = f_obj(sigma_min)
            fb = f_obj(sigma_max)
            if fa * fb < 0.0:
                flat_out[i] = float(brentq(f_obj, sigma_min, sigma_max, xtol=tol, maxiter=100))

    return float(out) if scalar else out
