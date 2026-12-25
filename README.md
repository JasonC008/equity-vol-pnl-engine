# Listed Equity Options SVI Vol-Surface & Dynamic Delta-Hedging PnL-Attribution Engine

A Python equity derivatives analytics and risk engine that calibrates Gatheral's **Raw SVI volatility surface** to a live listed **`SPY`** option chain (975 clean OTM quotes, 8 expiries, put–call parity implied forwards), validates static **Durrleman butterfly** and **calendar-spread no-arbitrage**, and simulates **dynamic delta-hedging** over 1,250 trading days (`2022-01-03` → `2026-12-24`) using real daily `SPY`, `^VIX`, `^VIX3M`, and `^IRX` data with **exact 2nd-order Greeks PnL attribution** ($\Theta$, $\Gamma$, $\mathcal{V}$, Vanna, Volga, carry, transaction costs, and Taylor residual).

---

## Key Empirical Results

### 1. SVI Surface Calibration & Static No-Arbitrage (`SPY`, Spot = 740.23, As-of `2026-12-24`)

![SVI Volatility Surface & Static No-Arbitrage Diagnostics](outputs/01_svi_vol_surface.png)

* **IV-space inverse-spread-weighted calibration** fits all 8 listed expiries (15D–155D) with **10.7–29.4 bps RMSE** and **8/8 slices Durrleman butterfly arb-free** ($\min g(k) \ge -8\times10^{-5}$ across $k \in [-0.8, 0.5]$).
* Reference 30D slice (`2027-01-22`, 29D): ATM IV = **11.61%**, normalized ATM skew $\partial\sigma/\partial k = -0.701$.
* Explicit **calendar-spread diagnostics** flag **3 minor far-right-wing crossings** (worst $\Delta w = -0.001187$ between steep short-dated holiday call wings and longer expiries)—surfacing real-world quote dispersion rather than smoothing it away silently.

| Expiry | DTE | OTM Quotes | RMSE (bps) | % in Bid–Ask | Min Durrleman $g(k)$ | Butterfly Arb-Free |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2027-01-08` | 15 | 131 | 16.51 | 42.8% | −0.00003 | Yes |
| `2027-01-15` | 22 | 126 | 18.38 | 38.1% | −0.00005 | Yes |
| `2027-01-22` | 29 | 168 | 21.55 | 20.8% | −0.00006 | Yes |
| `2027-01-29` | 36 | 183 | 29.37 | 12.0% | −0.00008 | Yes |
| `2027-02-19` | 57 | 67 | 28.49 | 16.4% | −0.00008 | Yes |
| `2027-03-19` | 85 | 81 | 23.99 | 14.8% | −0.00004 | Yes |
| `2027-04-16` | 113 | 87 | 19.79 | 19.5% | −0.00002 | Yes |
| `2027-05-28` | 155 | 132 | 10.72 | 49.2% | −0.00001 | Yes |

---

### 2. Full 2nd-Order Greeks PnL Explain (Short 30D `SPY` ATM Straddle, 100×, `2022–2026`)

![Cumulative Greeks PnL Attribution Waterfall](outputs/02_pnl_explain_waterfall.png)

Decomposing realized daily MtM PnL as:
$$\Delta \text{PnL} \approx \Delta_{\text{res}}\Delta S + \Theta\,\Delta t + \tfrac{1}{2}\Gamma(\Delta S)^2 + \mathcal{V}\,\Delta\sigma + \text{Vanna}\,\Delta S\,\Delta\sigma + \tfrac{1}{2}\text{Volga}(\Delta\sigma)^2 + \text{Carry} - \text{TC} + \text{Residual}$$

* **Sticky-Delta (daily hedge, 1.5 bps half-spread):** Total PnL = **$21,249** (Sharpe **1.63**, TC = **$1,429**). Adding 2nd-order Greeks lifts daily PnL-explain **$R^2$ from `0.6700` → `0.9618`** (RMSE **`$95` → `$32`**).
* **Sticky-Strike (daily hedge, 1.5 bps half-spread):** Total PnL = **$24,709** (Sharpe **1.67**, TC = **$1,481**). Daily PnL-explain **$R^2$ jumps `0.6999` → `0.9594`**.

---

### 3. Real Volatility-Shock Stress Regimes

![Stress Regime Attribution](outputs/03_stress_regime_attribution.png)

| Stress Window | SPY Move | ^VIX Move | Actual PnL | Theta | Gamma | Vega | Vanna | Volga | Residual |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aug 2024 VIX Shock** (`2024-07-24..08-20`) | +3.23% | 18.0 → 38.6 | **−$722** | +$900 | −$1,395 | −$833 | +$933 | −$426 | +$33 |
| **Apr 2025 Tariff Shock** (`2025-03-28..04-25`) | −0.90% | 21.6 → 52.3 | **−$2,657** | +$2,605 | −$5,282 | −$1,214 | +$947 | −$201 | +$518 |

Notice how **Vanna (`+$933` / `+$947`)** partially cushions short-gamma/vega bleed during two-way vol-shock whipsaws when spot recovers while vol collapses back down.

---

### 4. Delta-Band Hedging Frontier & Causal Skew-Adjusted (Minimum-Variance) Delta

![Hedging Frontier & Causal MV Delta](outputs/04_hedging_frontier_and_skew_delta.png)

* **Delta-Band Frontier (Short Straddle, 1.5 bps half-spread):** Moving from daily hedging (`±0.00`, 99% of days, TC = **$1,429**, std = **$166.12**) to a **`±0.12` delta band** cuts rebalance frequency to **45%** and TC drag by **16.2%** (**$1,197**) with *lower* realized daily PnL std (**$162.22**, Sharpe **1.63 → 1.74**).
* **Regime Dependence of Causal Minimum-Variance Delta** ($\Delta_{\text{MV}} = \Delta_{\text{BS}} + \mathcal{V}\,\hat{\beta}_{\text{SV}}/S$, strictly causal 63D rolling `ΔVIX ~ ret` OLS):
  * **Sticky-Strike** (where $\sigma(K)$ stays pinned until `^VIX` moves): MV delta cuts daily hedged PnL std by **−25.2%** on ATM Straddles (**$188.04 → $140.66**), **−26.3%** on Short 25D Puts (**$88.75 → $65.41**, Sharpe **3.36 → 3.91**), and **−16.9%** on 25D Risk Reversals (**$56.37 → $46.82**, Sharpe **2.47 → 2.91**).
  * **Sticky-Delta** (where skew slope $\partial\sigma/\partial k = -0.70$ already shifts $\sigma$ as spot falls): applying full unshrunk $\hat{\beta}_{\text{VIX}}$ **double-counts the skew slide**, increasing ATM Straddle std **+27.6%** (**$166.12 → $211.95**)—directly illustrating the classic Derman / Hull–White caveat that MV delta must match the realized skew-dynamics regime.

---

## Verification & Data Scope

All core identities and causality guarantees are verified in `tests/test_engine.py` (`7/7` passing):
* Put–call parity (`< 1e-10`)
* Analytical `delta`, `gamma`, `vega`, `theta`, `rho`, `vanna`, `volga` vs. central finite differences
* Safeguarded Newton–Raphson + Brent implied-vol round-trip (`< 1e-8`)
* Analytical SVI $w'(k), w''(k)$ vs. finite differences + Durrleman $g(k) \ge 0 \iff$ positive risk-neutral call convexity
* Exact daily accounting identity (`explained_2nd + residual == actual_pnl` to `< 1e-10`)
* **Zero-lookahead perturbation test** (shocking future `t+1` spot/VIX leaves `t` Greeks, causal beta, and hedge shares bit-for-bit identical)

**Modeling Scope & Honest Limitations:**
* Historical daily hedging combines real `SPY`, `^VIX`, `^VIX3M`, and `^IRX` closes with the calibrated `SPY` SVI skew profile (`sticky_delta` vs. `sticky_strike`) rather than tick-level historical listed option chains (which require paid vendor data such as OptionMetrics/Cboe).
* American early-exercise premium on deep ITM/dividend-week `SPY` options is approximated away by calibrating exclusively on clean OTM quotes with put–call parity implied forwards $F(T)$.

---

## Quick Start

```bash
# Run unit tests (offline)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Re-run full analysis & regenerate charts from cached data/ (offline)
python3 scripts/run_analysis.py

# Refresh live SPY option chain & daily history from Yahoo Finance
python3 scripts/run_analysis.py --fetch
```
