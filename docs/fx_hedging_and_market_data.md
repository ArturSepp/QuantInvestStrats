---
myst:
  html_meta:
    description: >-
      Translate local-currency assets, apply covered-interest-parity FX hedges, and distinguish
      opening-principal hedges, cash payoffs and excess-return conventions in qis.
---

# FX hedging and market-data boundaries

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-15](https://github.com/ArturSepp/QuantInvestStrats/commit/8a10dc6b72ed8db593e42d5eafe6d3e4b23419e6)*

Implemented in [qis — Quantitative Investment Strategies](https://github.com/ArturSepp/QuantInvestStrats).
Software citation: [CITATION.cff](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).

FX translation expresses a local-currency asset in a reference currency. An FX hedge adds a
forward payoff to offset a stated amount of currency exposure. The result depends on quote
direction, hedge sizing, forward carry and timing; a hedge of opening principal does not also
hedge an unknown future investment gain.

## Overview

`qis.FxRatesData` accepts spot and annual short-rate panels and applies currency analytics to
supplied asset prices. Data acquisition is a separate step. Core calculations require pandas
inputs and no vendor connection.

For the end-to-end multi-asset workflow, see
[reference-currency conversion and excess returns](reference_currency_excess_returns.md):
per-asset hedge ratios, reference-cash subtraction and MATF estimation inputs, with executed
monthly and quarterly examples.

[Covered interest parity (CIP)](https://www.bis.org/publications/qr-201609/covered-interest-parity-lost-understanding-cross-currency-basis)
relates spot, forward and matched cash-growth factors under a no-arbitrage funding model.
The qis getter derives its premium from short rates. Real forward quotes can include a
cross-currency basis and trading costs, so the model premium is not an executable quotation.

<a id="data-and-calculation-contract"></a>

## Inputs, notation, and assumptions

| Convention | This article |
|---|---|
| Return basis | Simple returns; log output is $\log(1+r^R_t)$ of the complete payoff |
| Sampling grid | The `freq` grid of the pair calculation, default `ME` |
| Annualisation | ACT/365 Fixed cash; statistical $\mathrm{af}$ remains periods per year |
| Mean adjustment | None for currency valuation; EWMA for hedge volatility and beta estimation |
| Timing | Hedge ratio and CIP cash-growth premium set at $t-1$ apply to the return at $t$ |
| Output units | Decimal returns in the reference currency |
| qis default | Typed asset requests require kind and coordinate; `hedge_ratios=0.0`, `frequency='ME'`; the low-level pair kernel uses `is_log_returns=False` and an explicit `hedge_ratio` |

| Symbol or input | Meaning | Units or convention |
|---|---|---|
| `fx_spots` | Spot panel by currency | USD per one unit of each currency; USD column is 1 |
| $S_t$ | Local-to-reference cross | Reference currency per one unit of local currency |
| $P_t$ | Asset price in local currency | Positive level on a dated index |
| $r^{L}_t$, $r^{FX}_{c,t}$ | Local asset and cross-rate returns over $(t-1,t]$ | Simple periodic returns |
| $y^L_{t-1}$, $y^R_{t-1}$ | Local and reference short rates | Annualised decimal rates |
| $\mathrm{af}$, $\tau_t$ | Statistical periods per year and cash year fraction | $\tau_t=\mathrm{calendar\ days}(t-1,t)/365$ on the reset grid |
| $f_{t-1,t}$ | CIP cash-growth premium | Simple fraction; inverse quote to $F_{t-1,t}/S_{t-1}-1$ |
| $F_{t-1,t}$ | Forward fixed at $t-1$ and maturing at $t$ | Reference per local, same direction as $S_t$ |
| $h_{t-1}$ | Local opening principal sold forward | Fraction; 0 unhedged, 1 principal hedge |

The cross is `fx_spots[local] / fx_spots[reference]`. For EUR assets viewed in CHF, it is CHF per
EUR. Asset and currency labels must agree, and the panels must contain the necessary currencies.

Construction sorts and forward-fills spots chronologically. Rates are sorted and forward-filled on
the union of their source calendar and the spot calendar before being selected at the spot dates,
so off-grid rate updates remain available to later observations. Missing leading values remain
missing; future quotes are never carried backward.

The pair calculation aligns and forward-fills asset prices and cross rates. Hedge ratios and
CIP cash-growth premiums are as-of aligned to its return grid, then lagged one observation. Return $t$
uses the hedge and premium set at $t-1$. The standalone payoff kernel initializes its first
output return to zero. Typed `compute_fx_returns` results leave that first row missing; it is not a realised hedge period or an estimation observation.

## Methodology

### Cross-rate translation and covered interest parity

For the stated quote direction:

$$
S_t=\frac{\operatorname{spot}_t(\mathrm{local})}
          {\operatorname{spot}_t(\mathrm{reference})},
\qquad
1+r^{FX}_{c,t}=\frac{S_t}{S_{t-1}}.
$$

The getter's CIP cash-growth premium and the corresponding forward satisfy

$$
1+f_{t-1,t}=\frac{1+\tau_t y^L_{t-1}}{1+\tau_t y^R_{t-1}},
\qquad
\frac{F_{t-1,t}}{S_{t-1}}=\frac{1+\tau_t y^R_{t-1}}{1+\tau_t y^L_{t-1}}
              =\frac{1}{1+f_{t-1,t}}.
$$

The API retains the names `get_forward_rate_for_local_ccy` and `forward_premium` for $f$.
Thus `get_forward_rate_for_local_ccy` does **not** return $F_{t-1,t}/S_{t-1}-1$ under the displayed spot
direction. With `is_log_returns=True` it returns $\log(1+f_{t-1,t})$ instead. Supplied premiums must
match the convention selected for the hedge function.

The short-forward cost is $\kappa_{t-1,t}=f_{t-1,t}/(1+f_{t-1,t})$.
The **forward FX return** $\varphi_{c,t}=r^{FX}_{c,t}+\kappa_{t-1,t}$ is the long-local
forward payoff per opening reference notional; the short hedge contributes $-h_{t-1}\varphi_{c,t}$.
A negative cost is a gain to this hedge under the model. Cash uses opening quotes and
actual elapsed days through $r^{f,k}_t=y^k_{t-1}\tau_t$; it is never divided by the
statistical annualisation factor. The supplied reset schedule remains unchanged.

### Hedged, unhedged, cash, and futures exposures

For a cash asset, the reference-currency simple return is

$$
r^R_t
=r^L_t(1+r^{FX}_{c,t})
 +(1-h_{t-1})r^{FX}_{c,t}
 -h_{t-1}\kappa_{t-1,t}.
$$

Setting $h=0$ gives $(1+r^L_t)(1+r^{FX}_{c,t})-1$. Setting $h=1$ removes the direct spot-return term,
but retains $r^L_t r^{FX}_{c,t}$: local investment gains remain exposed to terminal FX.
Log output is $\log(1+r^R_t)$ after computing the complete payoff. For an unhedged position only,
this decomposes into local log return plus FX log return.

An independent cash-flow derivation makes the hedge notional explicit. Let $V^L_{t-1}$ be local
opening asset value and sell $h_{t-1}V^L_{t-1}$ local currency forward:

$$
\begin{aligned}
W^R_t
&=V^L_{t-1}\frac{P_t}{P_{t-1}}S_t
  +h_{t-1}V^L_{t-1}(F_{t-1,t}-S_t),\\
r^R_t&=\frac{W^R_t}{V^L_{t-1}S_{t-1}}-1.
\end{aligned}
$$

For a *known local cash payoff* with periodic interest $r^{f,L}_t$, hedge the terminal amount by
setting $h=1+r^{f,L}_t$. Under the same CIP rates this locks terminal gross wealth at $1+r^{f,R}_t$,
independent of terminal FX. Hedging only opening principal leaves the interest exposed.
A risky asset's future gain is not known in advance, so this cash identity is not a general
equal-excess-return identity for hedged investments.

Futures require a separate exposure model: currency translation applies to P&L rather than
a fully funded cash-asset principal. Use `compute_futures_fx_adjusted_returns` for that convention,
and `compute_cash_fx_adjusted_returns` for funded cash exposures.

### Mean-variance optimal hedge ratio

`compute_fx_optimal_hedge` chooses the hedge ratio from a one-period mean-variance trade-off on
the log-return legs. Write the local return as a regression on the FX return,
$\ell^{L}_t=\beta\,\ell^{FX}_t+\varepsilon_t$, with $\varepsilon_t$ uncorrelated with
$\ell^{FX}_t$. Selling $h$ units of local currency forward earns $-h\,\ell^{FX}_t$ and costs the
annualised forward carry $c$, so to first order the hedged reference-currency return is

$$
r^R_t(h)\approx(1+\beta-h)\,\ell^{FX}_t+\varepsilon_t-h\,c .
$$

**Proposition (optimal hedge ratio).** Maximising
$\mathbb{E}[R(h)]-\lambda\operatorname{Var}(R(h))$ over $h$, with FX variance $\sigma^2_{FX}$ and
risk aversion $\lambda$, gives

$$
h^{*}=1+\beta-\frac{c}{2\lambda\,\sigma^{2}_{FX}} .
$$

**Proof.** The objective is $-h\,c-\lambda\big[(1+\beta-h)^2\sigma^2_{FX}+\sigma^2_\varepsilon\big]$
plus terms free of $h$. It is concave in $h$; setting its derivative
$-c+2\lambda(1+\beta-h)\sigma^2_{FX}$ to zero gives $h^{*}$. $\square$

The two limiting cases are returned alongside the optimum. `Beta Hedge` is $1+\beta$, which
removes the FX exposure implied by the regression. `Max Carry` is $1-c/(2\lambda\sigma^2_{FX})$,
which ignores the beta and tilts away from a full principal hedge when hedging is expensive.
All three ratios are clipped to `min_max_hedge`, $[0,1]$ by default.

The inputs are point-in-time EW estimates on the `freq` grid with span 36 by default.
For continuity, `compute_fx_optimal_hedge` uses each FX return's deviation from its own
updated EW mean. The hedge variance starts at $0.08^2/\mathrm{af}$, the period variance of
an 8% annual volatility. Standalone `compute_fx_vol_beta` reports annualised volatility
using the mean at the estimation date and the observed-weight divisor, with no prior.
Both functions use the same beta from `qis.compute_ewm_cross_xy`. Its cross moment
starts at zero and its FX variance at the first squared FX return.
The carry $c$ is the short-forward
cost $\kappa=f/(1+f)$ divided by the priced interval's ACT/365F fraction $\tau$.
The opening-labelled premium and its calendar maturity refer to the next reset.
Statistical annualisation remains separate and scales only risk estimates. The default
$\lambda=4/3$ is a modelling choice, not an estimate.

> **Pitfall.** The optimum rises one-for-one with $\beta$. A positive local-on-FX beta, common
> for foreign equities viewed from a funding currency, can call for a hedge ratio above one
> before the clip; the clip then hides how far the unconstrained optimum sits from the bound.

### Total and excess returns

The panel helpers form excess returns using the reference currency's simple cash accrual $r^{f,R}_t$:

$$
\tilde r^R_t(h)=r^R_t-r^{f,R}_t,
\qquad
\tilde\ell^R_t(h)=\log(1+r^R_t)-\log(1+r^{f,R}_t).
$$

These are distinct conventions; `expm1` of log excess is not generally simple excess.
Simple and log **total** returns describe the same NAV when converted consistently.

For reference/local asset requests passed to `compute_fx_returns`, raw annual
rate quotes are as-of aligned to the asset grid, shifted by `FxCashPolicy.quote_lag` observations
(default 1), then multiplied by actual interval days / 365. Statistical annualisation and
the existing reset schedules are unchanged. The setting affects cash subtraction only, not spot
translation or the one-period hedge carry. For reporting,
`get_local_rate(annualise=True)` supplies annual quotes;
do not substitute them directly for periodic lagged cash accruals.
See [cash rate timing and FX adjustments](cash_rate_timing_and_fx_adjustments.md) for lag 0,
lag 1 and midpoint comparisons against observed cash-index returns.

## Worked example

Consider 31 January to 29 February 2024 with a EUR asset rising from 100 to 102, EUR/USD rising from 1.10 to 1.21,
annual EUR rates of 2.4% and annual USD rates of 4.8%. These are synthetic anchors.

| Quantity | Result |
|---|---:|
| Local asset return | 2% |
| FX return, USD per EUR | 10% |
| Unhedged USD return | 12.2% |
| Opening-principal-hedged USD return | Approximately 2.390322% |
| Known EUR cash payoff, with terminal amount hedged | 0.381370%, the ACT/365F USD period cash rate |

The hedged asset return includes the 0.2 percentage-point local/FX cross-product and approximately
0.190322 percentage points of forward gain. The following compares qis with the independent
terminal-cash-flow calculation.

```python
from math import isclose
import pandas as pd
import qis

dates = pd.date_range('2024-01-31', periods=2, freq='ME')
spots = pd.DataFrame({'USD': [1.0, 1.0], 'EUR': [1.10, 1.21]}, index=dates)
rates = pd.DataFrame({'USD': 0.048, 'EUR': 0.024}, index=dates)
fx = qis.FxRatesData(fx_spots=spots, domestic_rates=rates)
asset = pd.Series([100.0, 102.0], index=dates, name='EUR asset')

unhedged_result = qis.compute_fx_returns(
    fx, qis.FxAssetReturnsRequest(
        prices=(asset).to_frame(), local_ccys='EUR',
        return_type=qis.FxReturnType.REFERENCE_TOTAL,
        coordinate=qis.FxReturnCoordinate.SIMPLE,
        reference_ccy='USD', hedge_ratios=0.0,
        frequency='ME', cash_policy=qis.FxCashPolicy(quote_lag=1),
    ))['ME']
unhedged = unhedged_result.values.iloc[:, 0]
hedged_result = qis.compute_fx_returns(
    fx, qis.FxAssetReturnsRequest(
        prices=(asset).to_frame(), local_ccys='EUR',
        return_type=qis.FxReturnType.REFERENCE_TOTAL,
        coordinate=qis.FxReturnCoordinate.SIMPLE,
        reference_ccy='USD', hedge_ratios=1.0,
        frequency='ME', cash_policy=qis.FxCashPolicy(quote_lag=1),
    ))['ME']
hedged = hedged_result.values.iloc[:, 0]
dt = (dates[1] - dates[0]).days / 365
local_growth, usd_cash = 1 + 0.024 * dt, 0.048 * dt
forward = 1.10 * (1 + usd_cash) / local_growth
terminal_usd = 102.0 * 1.21 + 100.0 * (forward - 1.21)
cash_flow_return = terminal_usd / 110.0 - 1.0
assert isclose(unhedged.iloc[-1], 0.122, abs_tol=1e-12)
assert isclose(hedged.iloc[-1], cash_flow_return, abs_tol=1e-12)

local_cash = pd.Series([100.0, 100.0 * local_growth], index=dates, name='EUR cash')
covered_cash_result = qis.compute_fx_returns(
    fx, qis.FxAssetReturnsRequest(
        prices=(local_cash).to_frame(), local_ccys='EUR',
        return_type=qis.FxReturnType.REFERENCE_TOTAL,
        coordinate=qis.FxReturnCoordinate.SIMPLE,
        reference_ccy='USD', hedge_ratios=local_growth,
        frequency='ME', cash_policy=qis.FxCashPolicy(quote_lag=1),
    ))['ME']
covered_cash = covered_cash_result.values.iloc[:, 0]
assert isclose(covered_cash.iloc[-1], usd_cash, abs_tol=1e-12)
```

### Hedging the opening principal of a global equity portfolio

A USD investor starts with USD 10 million, split 50% in the S&P 500, 25% in the EURO STOXX 50
and 25% in the S&P/TSX Composite. The fund holds the same ETF shares for one period. At the
opening it sells the entire EUR and CAD principal forward against USD for settlement at the
close. The example uses the hypothetical ETF prices, spots and **contractual forward strikes**
from Elkamhi and Lee, Chapter 12, Tables 12.7–12.14. [Chapter DOI](https://doi.org/10.1007/978-3-032-36706-8_12).

| Portfolio P&L over one period | USD |
|---|---:|
| Local equity P&L valued at opening spot | −1,397,163.82 |
| Unhedged equity P&L valued at closing spot | −1,511,587.81 |
| Short EUR forward settlement | +135,135.14 |
| Short CAD forward settlement | −63,291.14 |
| Combined forward settlement | +71,844.00 |
| Equity plus the two forwards | −1,439,743.81 |
| Hedged P&L less local equity P&L | −42,579.99 |

The euro equity holding lost value, so the fund had sold more EUR forward than the holding
was worth at settlement. As EUR also fell, the equity–FX interaction added USD 20,711.15
relative to local P&L. CAD spot stayed at 0.79 USD per CAD, but the fund had agreed to sell
CAD at 0.77. That discount cost USD 63,291.14. Together these explain the USD 42,579.99
shortfall after a 100% opening-principal hedge.

To use a supplied strike, pass the opening inverse premium $S_0/F-1$ to the QIS pair
function and request simple returns. The preceding example derives the strike from cash
rates under covered interest parity. Here the two month-end labels identify the opening
and maturity of the illustrative contract. Each dollar P&L uses the opening USD holding.

```python
import numpy as np
import pandas as pd
import qis

dates = pd.date_range('2024-01-31', periods=2, freq='ME')
capital = pd.Series({'USD': 5_000_000, 'EUR': 2_500_000, 'CAD': 2_500_000})
prices = pd.DataFrame({'USD': [437.64, 369.66], 'EUR': [39.54, 33.48],
                       'CAD': [31.60, 28.60]}, index=dates)
spot = pd.DataFrame({'USD': [1.0, 1.0], 'EUR': [1.11, 1.05],
                     'CAD': [0.79, 0.79]}, index=dates)  # USD per local unit
strike = pd.Series({'USD': 1.0, 'EUR': 1.11, 'CAD': 0.77})

# Apply the QIS simple return to each opening USD holding.
pnl = pd.DataFrame(index=capital.index, columns=['unhedged', 'hedged'], dtype=float)
for ccy in capital.index:
    opening_premium = pd.Series([spot[ccy].iloc[0] / strike[ccy] - 1], index=dates[:1])
    for label, ratio in [('unhedged', 0.0), ('hedged', float(ccy != 'USD'))]:
        _, returns = qis.compute_performance_of_local_ccy_asset_in_reference_ccy(
            asset_price_local_ccy=prices[ccy], local_to_reference_fx_rate=spot[ccy],
            forward_rate_for_local_ccy=opening_premium, hedge_ratio=ratio,
            freq='ME', is_log_returns=False,
        )
        pnl.loc[ccy, label] = capital[ccy] * returns.iloc[-1]

# Independent check using ETF shares and forward settlement in USD.
local_principal = capital / spot.iloc[0]
shares = local_principal / prices.iloc[0]
equity_pnl = shares * prices.iloc[-1] * spot.iloc[-1] - capital
settlement = local_principal * (strike - spot.iloc[-1])
np.testing.assert_allclose(pnl['unhedged'], equity_pnl, rtol=0, atol=1e-7)
np.testing.assert_allclose(pnl['hedged'], equity_pnl + settlement, rtol=0, atol=1e-7)

local_return = prices.iloc[-1] / prices.iloc[0] - 1
local_pnl = (capital * local_return).sum()
interaction = (capital * local_return * (spot.iloc[-1] / spot.iloc[0] - 1)).sum()
unhedged, hedged = pnl['unhedged'].sum(), pnl['hedged'].sum()
np.testing.assert_allclose(
    [local_pnl, unhedged, settlement['EUR'], settlement['CAD'], settlement.sum(),
     hedged, hedged - local_pnl, interaction],
    [-1_397_163.82, -1_511_587.81, 135_135.14, -63_291.14, 71_844.00,
     -1_439_743.81, -42_579.99, 20_711.15], rtol=0, atol=0.005,
)
```

For a hedge with a margin deadline, a gain on the underlying equity may settle
after the forward payment falls due. The USD investor example traces the sale
value date and the hedge payment to the first funding shortfall.
[Cash available at a hedge payment cutoff](self_financed_fx_accounting.md#cash-available-at-a-hedge-payment-cutoff).

### Comparing fixed, beta, carry and optimal hedges

Both figures below are generated by the canonical producer using ACT/365 Fixed,
the same cash convention as the executable comparison. Their hedge decisions, lagged
forward payoffs and performance tables are checked against independent calculations;
the complete analytics bundle records the effective source and input provenance.

The following offline comparison uses four assets from the frozen synthetic universe, seed
20260725: US equity (`SEQ_US`), Treasuries (`SBD_TSY`), investment-grade bonds (`SBD_IG`) and gold
(`SCM_GLD`), without missing-price quirks. Treat these teaching assets as USD-denominated and
view them in CHF. **Neither the currency path nor the rates are observed market data.**

To make the local/FX relationship visible, the CHF-per-USD cross is the synthetic Treasury
price divided by its initial value, raised to 1.5. `fx_spots['CHF']` is its inverse because
the container stores USD per CHF. Constant annual rates are 3.5% for USD and 3.0% for CHF.
This explicit construction illustrates the method; it is not an estimated model of USD/CHF.

Hedge estimation starts in January 2005, using monthly log-return legs and a 36-month EWMA
span. The report covers **31 December 2010–31 December 2025**, allowing almost six years of
pre-report observations. At each month-end, the beta, carry and optimal decisions use only
information available then; their hedge ratios and contracted forwards apply to the next month.
All dynamic ratios are clipped to $[0,1]$ and compared with fixed 0%, 50% and 100% hedges.

![Synthetic US-equity optimal, beta and carry hedge ratios above the six resulting CHF NAV paths](images/handbook_fx_hedge_strategies.png)

[Open Figure 1 at full resolution](images/handbook_fx_hedge_strategies.png).

*Figure 1.* Does the asset/FX beta change the hedge chosen from carry alone? The upper panel
compares the three month-end decisions from `qis.compute_fx_optimal_hedge`; the lower panel
shows NAVs from `qis.compute_performance_of_local_ccy_asset_in_reference_ccy`, rebased to one
at the report start. Beta hedging responds to local/FX co-movement; the carry hedge ignores it;
the optimal rule combines both before clipping. A month-end decision is not applied to the
return that was just observed. NAVs use simple total payoffs with the local/FX cross-product,
not a linear sum of log returns. No additional trading costs are included.

![Geometric annual returns, monthly-log-return volatility and compounded-return Sharpe for four synthetic assets under six currency hedge strategies](images/handbook_fx_hedge_performance.png)

[Open Figure 2 at full resolution](images/handbook_fx_hedge_performance.png).

*Figure 2.* Does one currency rule perform best for every asset? The tables use
`qis.compute_multi_asset_fx_hedging` on the same inputs and sample as Figure 1. Annual returns
are geometric; volatility is the sample standard deviation of monthly log returns times
$\sqrt{12}$; Sharpe is geometric p.a. return divided by that volatility, with **rf = 0**.
The synthetic rates price CIP forwards only: no cash return is deducted from these statistics.
These are realised teaching-sample outcomes, not proof that a mean-variance rule will maximise
future returns or Sharpe. The unconstrained formula and its clipping have different effects
across assets.

In this teaching sample, unhedged synthetic US equity returns **9.13% p.a.** with Sharpe
**0.53**, compared with **8.51% / 0.50** for the optimal rule and **7.18% / 0.42** for beta
hedging. The optimal rule's ex-ante objective does not promise the best realised Sharpe.
The Treasury-driven currency construction also makes some bond hedge ratios hit the 100%
cap, explaining why their dynamic and fully hedged outcomes can coincide.

The [canonical figure producer](https://github.com/ArturSepp/QuantInvestStrats/blob/main/tools/docs_analytics/handbook.py)
contains both the public-QIS calculation and independent checks of the hedge formulas,
lagged terminal-forward wealth, geometric returns and volatility. The
[analytics manifest](https://github.com/ArturSepp/QuantInvestStrats/blob/main/tools/docs_analytics/manifest.json)
records the fixed inputs. From a prepared repository source checkout, the numerical comparison
is reproducible without optional packages or network access:

```python
from tools.docs_analytics.handbook import fx_hedging_results
from tools.docs_analytics.run import load_manifest

parameters = load_manifest()['producers']['handbook']['parameters']
comparison = fx_hedging_results(parameters)
assert all(comparison['checks'].values())
assert comparison['hedges'].dropna().ge(0.0).all().all()
assert comparison['hedges'].dropna().le(1.0).all().all()
equity_comparison = comparison['performance'].loc[
    comparison['performance']['asset'].eq('SEQ_US')]
equity_comparison = equity_comparison.set_index('strategy')
assert round(100 * equity_comparison.loc['Unhedged', 'pa_return'], 2) == 9.13
assert round(100 * equity_comparison.loc['Optimal', 'pa_return'], 2) == 8.51
assert round(100 * equity_comparison.loc['Beta hedge', 'pa_return'], 2) == 7.18
assert [round(equity_comparison.loc[name, 'sharpe_pa_rf0'], 2)
        for name in ['Unhedged', 'Optimal', 'Beta hedge']] == [0.53, 0.50, 0.42]
print(equity_comparison[['pa_return', 'log_vol', 'sharpe_pa_rf0']])
```

Generate the complete preview bundle with `python -m tools.docs_analytics.run --all
--output-dir <new-C-local-directory>`; follow the
[analytics generation and review instructions](https://github.com/ArturSepp/QuantInvestStrats/blob/main/tools/docs_analytics/README.md)
before publishing. The supporting hedge/NAV and 24-row performance CSVs stay in that bundle.
The two figures can be opened at full resolution from their image links.

## Implementation in qis

| Quantity | Formula | qis entry point |
|---|---|---|
| FX and domestic-rate panel | $S_t$, $y^L_{t-1}$, $y^R_{t-1}$ | `qis.FxRatesData`, `qis.load_fx_rates_data` |
| Cross rates aligned to assets | $S_t$ per asset currency | `qis.get_aligned_fx_spots` |
| Local and FX legs | $r^{L}_t$, $r^{FX}_{c,t}$ or their logs | `qis.compute_local_and_fx_return` |
| Hedged reference return and optional index | $r^R_t$ at hedge ratio $h$ | `compute_fx_returns` with REFERENCE_TOTAL; explicit `.to_index(...)` |
| Cash and futures translation | funded vs P&L-only exposure | `qis.compute_cash_fx_adjusted_returns`, `qis.compute_futures_fx_adjusted_returns` |
| FX volatility and beta | $\sigma_{FX}$, $\beta$ | `qis.compute_fx_vol_beta` |
| Optimal, beta and carry hedges | $h^{*}$, $1+\beta$, $1-c/(2\lambda\sigma^2_{FX})$ | `qis.compute_fx_optimal_hedge` |
| Panel of assets and its report | hedged NAVs and statistics | `qis.compute_multi_asset_fx_hedging`, `qis.run_asset_fx_hedging_report`, `qis.plot_multi_asset_fx_hedging_report` |

### Causal spot alignment

`get_aligned_fx_spots` defaults to `bfill_fx=False`: each asset receives the latest available
quote at or before its price date, including quotes observed between price dates. Leading
unknown spots remain missing, domestic spots are one, and missing asset prices stay masked.
Cash and futures translation require observable spots at both interval endpoints.

Explicit `bfill_fx=True` reproduces descriptive historical backfill using a later aligned
quote. It introduces look-ahead and must not establish historical trading eligibility.
The helper preserves row and column order; it cannot identify values backfilled upstream.
A consuming strategy must enforce its own FX coverage and eligibility policy.

```python
import pandas as pd
import qis

alignment_dates = pd.date_range('2024-01-01', periods=4, freq='D')
alignment_prices = pd.DataFrame({'EUR asset': [100., 101., 102., 103.]}, index=alignment_dates)
alignment_quotes = pd.DataFrame({'EUR': [1.1, 1.2]}, index=alignment_dates[[1, 3]])
causal_spots = qis.get_aligned_fx_spots(
    alignment_prices, {'EUR asset': 'EUR'}, alignment_quotes,
)
assert pd.isna(causal_spots.iloc[0, 0])
assert causal_spots.iloc[1:, 0].tolist() == [1.1, 1.1, 1.2]
translated = qis.compute_futures_fx_adjusted_returns(
    alignment_prices, causal_spots, is_log_returns=False,
)
assert translated.iloc[:2, 0].isna().all()
assert translated.iloc[2:, 0].notna().all()
```

### Minimal offline example

A longer deterministic example uses fixed 2023–2024 business-day panels. It needs no API key,
network or optional data package. These levels are a teaching path, not observed exchange rates.

```python
import pandas as pd
import qis

dates = pd.bdate_range('2023-01-02', '2024-12-31')
step = pd.Series(range(len(dates)), index=dates, dtype=float)
spots = pd.DataFrame(
    {'USD': 1.0, 'EUR': 1.05 * (1.0 + 0.0001 * step)}, index=dates,
)
annualised_rates = pd.DataFrame({'USD': 0.04, 'EUR': 0.03}, index=dates)
fx = qis.FxRatesData(fx_spots=spots, domestic_rates=annualised_rates)

eur_asset = pd.Series(100.0 * (1.0 + 0.0002) ** step, name='EUR asset')
eur_in_usd = fx.get_local_to_reference_fx_rate('EUR', 'USD')
monthly_forward = fx.get_forward_rate_for_local_ccy(
    local_ccy='EUR', reference_ccy='USD', freq='ME', is_log_returns=False,
)
unhedged_history = qis.compute_fx_returns(
    fx, qis.FxAssetReturnsRequest(
        prices=(eur_asset).to_frame(), local_ccys='EUR',
        return_type=qis.FxReturnType.REFERENCE_TOTAL,
        coordinate=qis.FxReturnCoordinate.SIMPLE,
        reference_ccy='USD', hedge_ratios=0.0,
        frequency='ME', cash_policy=qis.FxCashPolicy(quote_lag=1),
    ))['ME']
unhedged_returns = unhedged_history.values.iloc[:, 0]
unhedged_nav = unhedged_history.to_index(qis.FxIndexNormalization.compounded(
    settlement_frequency='ME')).iloc[:, 0]
hedged_history = qis.compute_fx_returns(
    fx, qis.FxAssetReturnsRequest(
        prices=(eur_asset).to_frame(), local_ccys='EUR',
        return_type=qis.FxReturnType.REFERENCE_TOTAL,
        coordinate=qis.FxReturnCoordinate.SIMPLE,
        reference_ccy='USD', hedge_ratios=1.0,
        frequency='ME', cash_policy=qis.FxCashPolicy(quote_lag=1),
    ))['ME']
hedged_returns = hedged_history.values.iloc[:, 0]
hedged_nav = hedged_history.to_index(qis.FxIndexNormalization.compounded(
    settlement_frequency='ME')).iloc[:, 0]
```

The cross, premium and each NAV/return output are Series. EUR rates below USD rates make
`monthly_forward` negative under the getter's local/reference cash-growth convention.

FX hedging reports use the requested `freq` for log-return volatility, zero-rate Sharpe
(`SHARPE_RF0`) and simple-return benchmark regressions. The single-asset performance table
and its companion panels share `PerfParams(freq=freq)`; daily drawdowns, monthly table skewness
and native-endpoint p.a. returns are retained. Sharpe uses compound p.a. return on the volatility
boundaries divided by log-return volatility, without subtracting cash. Report titles identify asset
hedge/reset and estimation cadence and statistics cadence; the separate FX forward index
still resets daily. At a fixed requested cadence, this reporting policy changes statistics,
while leaving the NAVs, rates and hedge schedules unchanged.

For panels, `compute_fx_returns` returns a mapping from cadence to `FxReturnsData`.
`FxAssetReturnsRequest.frequency` groups assets by their declared cadence; `.values` provides return
DataFrames. Asset requests require an explicit `FxReturnCoordinate`; use LOG for declared log-excess
estimation and SIMPLE for funded P&L. The typed API retains genuine zero returns by default
(`zero_return_to_nan=False`). Explicit zero filtering is separate from missing quotes and
`FxCashPolicy.quote_lag`. Unlike the retired container methods, the typed result does not
construct a NAV automatically. The standalone low-level hedge kernel remains supported;
see the [direct migration guide](return_conventions_and_fx_adjustments.md#immediate-deprecation-and-direct-migration).

`compute_fx_optimal_hedge` estimates carry-tilted and beta-aware ratios using EWMA risk estimates,
the same exact forward cost, and clipping bounds. Supply enough history and distinguish any
full-sample normalization from a historical decision rule. Applying a ratio is separate from
estimating or executing it.

The implementation owners are the [FX container](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/fx/fx_rates_data.py)
and [hedge/payoff functions](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/fx/fx_hedging.py).
The [CIP and payoff tests](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/fx/tests/fx_cip_identity_test.py)
check cash-flow identities; [alignment tests](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/fx/tests/fx_spot_alignment_causality_test.py)
check that later quotes do not leak into earlier calculations.

### Existing real-data hedging examples

The offline exhibits complement, rather than replace, the existing runnable examples:

| Canonical example | Inputs and cases | Requirements and limits |
|---|---|---|
| [Yahoo hedging example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/fx/fx_hedging_yahoo_example.py) | SPY, TLT, LQD, HYG and GLD in USD viewed in CHF; `HEDGE_RATIOS`, `HEDGED_NAVS`, `FX_VOL_BETA`, `ASSET_HEDGE_REPORT`, `MULTI_ASSET_METRICS`, `MULTI_ASSET_REPORT` | `qis[data]` and network access; real asset prices and spots, but non-USD rate differentials are explicitly illustrative |
| [CSV-backed hedging example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/fx/fx_hedging_example.py) | Supplied USD benchmark assets and FX/rate CSVs; `CHECK_HEDGED_RETURN`, `PLOT_HEDGE_REPORT`, `MULTI_ASSET_HEDGE`, `MULTI_ASSET_HEDGE_REPORT` | Local resource configuration and supplied `fx_hedging_data` CSVs, including `usd_assets`; no data acquisition by the runner |

Each script exposes `Locals` and `run_local(local=...)`. Choose `Locals.HEDGE_RATIOS` in the
Yahoo example for the three hedge decisions, or `Locals.MULTI_ASSET_REPORT` for its performance
comparison. In the CSV-backed example, the corresponding report case is
`Locals.MULTI_ASSET_HEDGE_REPORT`. These longer examples can generate single-asset tearsheets
and multi-asset tables, whereas the chapter embeds the focused, offline teaching previews.
Live-provider histories and supplied local data are not frozen by these scripts.

### Data acquisition boundary

Free-data [Yahoo examples](https://github.com/ArturSepp/QuantInvestStrats/tree/main/examples/fx)
use the optional `data` extra (`qis[data]`) and require network access. They are separate from the
offline illustrations. Vendor-specific acquisition belongs in the data layer, including
`bbg-fetch` for Bloomberg. A Bloomberg account is not required to construct or use `FxRatesData`.
Local CSV loading reads supplied files; it does not itself update market observations.

<a id="constraints-and-failure-modes"></a>

## Interpretation and limitations

- Reversing a spot quote changes return and carry signs. Confirm reference-per-local units first.
- Nonpositive local/reference cash gross factors or simple forward gross factors raise an error.
  Log performance rejects a combined payoff with nonpositive terminal wealth. Losses are not
  clipped; remaining NaNs after the declared alignment policy stay missing.
- CIP omits basis, bid/ask spreads, collateral terms and trading costs unless provided elsewhere.
- A full opening-principal hedge retains local asset risk and its FX cross-product.
- Forward-filled prices, rates and spots may be stale. Calendar alignment does not certify
  tradability or freshness.
- Excess-return convention, hedge cadence, quote basis and one-period timing all affect results.
  Optimized hedge ratios are model outputs, not guaranteed cost savings.
- Translation changes the unit of account, not legal denomination, liquidity or underlying cash flows.

## See also

- [Unhedged index replication](unhedged_index_replication.md): supplied spots versus held-out index-implied FX
- [Hedged index replication](hedged_index_replication.md): empirical fit, tracking error and carry drift
- [Incomplete and mixed-frequency data](incomplete_and_mixed_frequency_data.md)
- [Performance analytics](performance_analytics_and_sharpe.md)
- [Reporting-frequency convention](_included/reporting_frequencies.md) and
  [packaged source](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/docs/reporting_frequencies.md)
- {doc}`FxRatesData API <api/generated/qis.FxRatesData>` and
  [source](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/fx/fx_rates_data.py)
- {doc}`FX hedge API <api/generated/qis.compute_performance_of_local_ccy_asset_in_reference_ccy>` and
  [source](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/fx/fx_hedging.py)

## References

1. Borio, C., McCauley, R., McGuire, P., and Sushko, V. (2016). Covered interest parity lost: understanding the cross-currency basis. *BIS Quarterly Review*, September. [Publisher page](https://www.bis.org/publications/qr-201609/covered-interest-parity-lost-understanding-cross-currency-basis). No-arbitrage cash/forward relation and limits of frictionless CIP.
2. Sepp, A. qis: Performance analytics, portfolio backtesting, risk analysis, and factsheet reporting in Python. [Software citation metadata](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).
3. Elkamhi, R., and Lee, J. S. H. (2027). Foreign Exchange (FX) Hedging. In *Total Portfolio Management*, Chapter 12, 681–702. Springer. [DOI: 10.1007/978-3-032-36706-8_12](https://doi.org/10.1007/978-3-032-36706-8_12).

See [typed FX conventions](return_conventions_and_fx_adjustments.md) for current requests,
optional index normalization and the legacy-method removal and namespace migration.
