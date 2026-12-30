---
myst:
  html_meta:
    description: >-
      Factsheet inputs, report selection, return conventions, reporting grids, and
      reproducible offline examples for qis portfolio and multi-asset analytics.
---

# Factsheets and reporting

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-15](https://github.com/ArturSepp/QuantInvestStrats/commit/b04f87a11327bf814cc38ea46934c5b993ad4ef8)*

Implemented in [qis — Quantitative Investment Strategies](https://github.com/ArturSepp/QuantInvestStrats).
Software citation: [CITATION.cff](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).

A factsheet combines performance, risk and portfolio diagnostics into a set of related panels.
Its interpretation depends on the input history, benchmark, return convention and observation
grid. A common page layout alone does not make two analyses comparable.

## Overview

`qis.factsheet` selects a report from its input and applies a reporting-frequency preset.
The four forms answer different questions:

- **Multi-asset:** how do instruments compare with a reference series?
- **Single strategy:** how do a portfolio's returns relate to its holdings, turnover and costs?
- **Strategy versus benchmark:** how do two portfolio books differ?
- **Multi-strategy:** how do several portfolio variants compare on shared tables and axes?

The [reference](factsheets.md) lists the API choices. The [gallery](gallery.md) illustrates
the page forms and links to scripts for regenerating their analytics.

## Inputs, notation, and assumptions

| Convention | This article |
|---|---|
| Return basis | Simple returns build levels; table volatility uses log returns |
| Sampling grid | The reporting preset grid; running drawdowns use the native path |
| Annualisation | $\mathrm{af}$ of the base grid: 252, 52, 12 or 4 |
| Mean adjustment | Sample moments, demeaned, as in the performance statistics |
| Timing | Units are held between rebalancings; weights at $t$ apply over $(t,t+1]$ |
| Output units | Decimal returns, dimensionless ratios and two-sided turnover |
| qis default | `factsheet(reporting_frequency='monthly')`; the long preset for spans over five years |

### Inputs and the four report archetypes

| Input | Selected report | Benchmark information |
|---|---|---|
| Price or return `Series` or `DataFrame` | Multi-asset universe | A reference column via `benchmark`, or a separate series/panel via `benchmark_prices`. With neither supplied, the first input column is used. |
| `PortfolioData` | Single strategy | Supply `benchmark_prices`. |
| `MultiPortfolioData` | Multiple strategies | Store the reference price panel on the object for regime and beta panels. |
| `MultiPortfolioData` with `kind='strategy_benchmark'` | Strategy versus benchmark portfolio | The first two portfolios are the default pair; the object's reference price panel supplies market regimes/betas. |

`qis.factsheet` dispatches each archetype to a generator that can also be called directly:
`qis.generate_multi_asset_factsheet` for a price universe, `qis.generate_strategy_factsheet`
for one `PortfolioData`, `qis.generate_multi_portfolio_factsheet` for several strategies, and
`qis.generate_strategy_benchmark_factsheet_plt` for a strategy against a benchmark portfolio,
whose exposure panel uses `qis.plot_exposures_strategy_vs_benchmark_stack`. Direct calls take
their windows and grids from a preset such as `qis.FACTSHEET_CONFIG_DAILY_DATA_SHORT_PERIOD`
or from `qis.fetch_default_report_kwargs`.

Use a sorted `DatetimeIndex` and meaningful, unique string column names. Prices and NAVs
are positive levels by default. On the **multi-asset path only**,
`data_is_returns=True` treats both the pandas input and any separately supplied
`benchmark_prices` as simple fractional returns: 0.01 means 1%. Do not combine return
input with an unconverted benchmark price panel under that switch. Portfolio objects already
contain their calculated NAVs and accounting records; the switch does not rebuild them.

Let $P_t$ denote a price/NAV level at observation $t$, and $r_t$ its simple return from the
previous observation. State whether the supplied history includes trading costs, fees and
cash flows. Raw price inputs do not imply any portfolio rebalancing or cost model.

## Methodology

### From returns to levels

For a complete positive history with an explicit starting level,

$$
r_t = \frac{P_t}{P_{t-1}} - 1,
\qquad
P_t = P_0 \prod_{j=1}^{t}(1+r_j).
$$

The multi-asset return switch compounds with `qis.returns_to_nav` and its simple-return
defaults, from $P_0 = 1$. When a column's first return $r_1$ is observed and non-zero, the
facade places $P_0$ one period of the inferred native frequency earlier (a business day for
exchange trading days), so $r_1$ enters every statistic. A missing or zero first return, as
from `pct_change()` or `pct_change().fillna(0)`, already marks the date of $P_0$. Called
directly, `qis.returns_to_nav` keeps the returns index, so its first level is $1 + r_1$ unless
the input has such a row. Inspect missing observations before conversion: the helper has its
own initialisation and forward-fill behaviour, and the switch is not a general missing-data
policy. See [incomplete and mixed-frequency data](incomplete_and_mixed_frequency_data.md).

### Frequency, annualisation, and missing values

Three time scales matter: the native observation path, the base grid for sampled statistics,
and the regime/heatmap bins. The reporting preset coordinates their settings; it does not
resample every visible curve to one common grid.

| Reporting choice | Base grid | Window periods per year | Annualisation factor |
|---|---|---:|---:|
| Daily | Business day (`B`) | 260 | 252 |
| Weekly | Wednesday week-end (`W-WED`) | 52 | 52 |
| Monthly | Month-end (`ME`) | 12 | 12 |
| Quarterly | Quarter-end (`QE`) | 4 | 4 |

Window lengths and EWM spans are sized from the window column. Volatility and Sharpe ratios
are annualised with `qis.get_annualization_factor`, which gives 252 for business days.

The facade infers the full available reporting span when `time_period` is omitted.
A span **greater than** `long_threshold_years` (default 5.0) selects the long preset;
otherwise it selects the short preset. In a monthly long report, volatility/variance spans,
rolling Sharpe windows and beta spans are 36 observations. Turnover and cost totals roll over
12 observations, regimes use quarterly bins, and the annual-return heatmap uses yearly bins.
In a monthly short report, those risk windows/spans are 12 observations and regimes use
monthly bins. EWM spans are decay parameters; they are not fixed-length rolling windows.

The [reporting-frequency convention](_included/reporting_frequencies.md) records every preset.
Running drawdown and time-under-water panels use the native price path; risk-table drawdowns
use the configured sampling grid, extended by each asset's final observation so that a loss in
the current, unfinished period is included. Earlier intramonth losses can still appear in the
native drawdown panel without appearing in month-end risk statistics. A reporting grid finer than
the inferred input frequency is rejected. This guard cannot detect information hidden by
forward-filled monthly observations in a daily index.

### Performance, costs and turnover

Default performance tables use log returns for volatility, compound annual return as the
headline return, and zero-rate Sharpe statistics. These are separate conventions, described
in [performance analytics and Sharpe ratios](performance_analytics_and_sharpe.md).
`add_rates_data=False` is the offline default. Enabling rate downloads does not change
the input price/return convention; inspect the resulting rate data before interpreting an
excess-return statistic.

The default benchmark risk-adjusted performance tables show **Ex-post TRE** before Alpha. It is
the annualised sample volatility of portfolio-minus-benchmark returns over the table's full or
recent window. The benchmark column and paired dates are the ones used to estimate Alpha and
Beta. `perf_params.freq_reg` sets the sampling and annualisation, while `freq_vol` governs the
standalone volatility column. See [the benchmark-relative methodology](benchmark_relative_performance.md#active-return-tracking-error-and-information-ratio)
for the split into beta mismatch and residual variance, and [tracking error and risk](tracking_error_and_risk.md)
for the separate EWMA and ex-ante estimates.

Portfolio reports inherit their NAV, costs and turnover from `PortfolioData`. A reporting
frequency changes how those records are summarised, not the underlying rebalancing schedule.
Between rebalancings, qis holds units and weights drift with prices.

For investor-capital turnover, use two-sided executed notional divided by NAV. Managed
futures require full contract notionals through `turnover_unit_notional`. Gross-normalised
book churn and volatility-normalised signal turnover answer different questions; neither
should silently replace realised investor turnover. The [turnover methodology](
turnover_conventions.md) specifies these conventions and their inputs.

### Four views of return attribution

Start with the investor's NAV and the comparison portfolio, if any. The four views
explain returns from different angles. **Never add totals across views.** Each view
has its own target. For example, holdings can show a loss on a bond while Brinson
shows a benefit from holding less of its sector than the benchmark.

Use decimal simple returns in one currency and retain the opening NAV. Row $t$ covers
the interval from the previous valuation to $t$. Book instrument P&L on closing dates
and weights on opening dates. A rebalance within a reporting month can change P&L
even when month-end weights look identical. Calculate on the native grid first.

For an absolute explanation, multiply each contribution by prior portfolio wealth
rebased to one. For an active explanation, subtract benchmark effects period by period
and apply [Frongello linking](brinson_attribution.md#multiple-periods-frongello-linking).
The active target is the **difference of two rebased wealth paths**, in percentage
points. Compounding the period spreads answers a different question. Holdings, regression
and holdings-based factors use net NAV. Brinson uses the gross instrument ledger.
The linked gap measures the target less the sum of linked entries at each endpoint.
All cumulative returns are holding-period values.

#### Holdings and costs

Use actual instrument P&L divided by opening NAV. For a funded position held throughout
an interval this equals opening weight times simple total return. An opening weight of
40% in an asset returning 2% earns 80 bp. A 5 bp fee leaves 75 bp if all other positions
break even. Feed costs once as positive debits and signed financing or FX entries
separately. Use contract P&L for derivatives. See [held units and drift](portfolio_backtesting.md#held-unit-accounting-and-drift).

The page ranks instruments by absolute linked effect and retains the remaining signed
total in **Other**. Asset classes summarise those same instruments. Mean weights are
arithmetic averages over openings, including flat intervals. Identical fee rates on
both legs can give a zero dated active fee entry while reducing the compounded active
return through both wealth paths. Inspect the individual leg tables for fee drag.

#### Brinson allocation and selection

[Brinson, Hood and Beebower attribution](brinson_attribution.md#single-period-bhb-effects)
values allocation at benchmark group returns and selection at benchmark group weights.
Interaction captures the joint change. For example, holding 60% against a 40% benchmark
weight in a sector returning 3% in both portfolios gives 60 bp of allocation in that
sector and zero selection and interaction. The other sectors may offset this effect.

The combined appendix shows interaction separately by default. Use
`separate_interaction=False` to fold it into selection. A zero-net group has a
defined return of zero. Its P&L remains in the active total, but the split may have
little economic meaning. The report counts these observations. An index level alone
cannot identify allocation decisions.

#### Time-series factor regression

Fit the entire selected history jointly, using observed changes in declared units.
The response is the simple net portfolio return, the return less supplied cash, or
the simple portfolio return less the benchmark return. The model is

$$
y_t = \alpha + \sum_k \beta_k f_{k,t} + \epsilon_t .
$$

A slope of 0.4 on a 2% factor return contributes 80 bp on that date. The intercept is
per interval. The residual excludes the intercept. An excess fit adds cash back before
linking. With an active response, both NAV paths enter the link. A slope on a yield
change in basis points has different units from one on a decimal return.

By default the [joint fit](factor_and_backtest_significance.md#means-and-regression-alphas)
uses a 36-observation EWMA span, three Bartlett HAC lags and pointwise 95% intervals.
The span is 36 months on monthly observations. Equal weights are available with
`span=None`. The reported sample size, effective sample size and weighted fit refer to the
same complete grid. The fit describes the full sample using one coefficient vector.
Its historical contributions are unsuitable for testing a trading rule. The separate
[holdings-weighted alpha test](#holdings-weighted-alpha-inference) uses lagged exposures.

#### Holdings-based factor attribution

Use the latest [loadings available at each opening](factor_risk_models.md#point-in-time-use-of-loadings).
For each asset multiply opening weight by its loading and the subsequent factor move.
A 20% holding with loading 0.6 earns 24 bp from a 2% factor move. Specific return is
the asset return on the fitted basis less all model effects. It includes any intercept.
For log excess models, restore cash and the log-to-simple conversion before comparing
with the simple ledger. Recorded P&L outside model coverage, trading and timing,
costs and the NAV gap each have a separate interpretation.

The four pages show the return breakdown, opening exposures, linked paths and asset
detail. A single interval uses tables in place of history. Gross coverage uses absolute
weights without rescaling covered assets. Factor prices, covariance matrices or
a portfolio return regression cannot substitute for dated asset loadings and moves.
A change to the regression span leaves these externally supplied vintages unchanged.

### Return Explain

Return Explain answers a monthly question. How much did the fund gain or lose relative to
its benchmark, and which positions or exposures account for the difference? Each view
reconciles independently to **the same net active return**. Adding the views would count
the return four times. The earlier [four views](#four-views-of-return-attribution)
describe the separate historical report with one full-sample regression.

| Edition | Pages | What the reader can check |
|---|---|---|
| Executive | 1–2 | The latest return and whether the same sources contributed over the selected history |
| Research | 1–6 | The same two pages plus holdings, Brinson, prior estimates and a holdings-based model |
| With instrument matrix | 1–7 | Individual asset-by-factor contributions underlying the last model page |

**Input contract.** Supply two funded books in one currency with one opening net asset
value (NAV) and a common monthly valuation grid. At each close retain the preceding
opening weights, actual gross instrument profit or loss (P&L) per opening NAV, cost
debits, signed other entries and any valuation flags. Use simple returns in decimal
units. Aggregate trades and valuations into the monthly ledger before the comparison.
All effects below are unannualised.

| View | Additional inputs | What the method explains |
|---|---|---|
| Holdings | Stable identifiers and optional display names | Booked gross P&L, fees and signed entries |
| Brinson | Common group classification or fractional membership | Gross group effects plus a separate bridge to net |
| Time-series regression | Joint factor moves with units and optional joint release dates | Prior intercept, prior betas times subsequent moves and residual |
| Holdings-based factors | Asset returns, dated asset loadings, releases, moves, model return convention and cash for excess models | Effects of the opening portfolio, specific returns and the bridge to NAV |

<a id="return-explain-month"></a>

#### Monthly snapshot

For book $j$, let $V^j_s$ denote the opening NAV and $V^j_t$ the closing NAV.
The active return in basis points (bp) is

$$
10{,}000\left(\frac{V^P_t}{V^P_s}-\frac{V^B_t}{V^B_s}\right).
$$

Fund means portfolio $P$ and Base means benchmark $B$. A positive sign favours the fund.
The summary shows the two books in percent and their differences in bp. Gross active
plus signed costs and other entries gives net active. Compare each panel's total with
that target. A gap is target minus accounted contributions before rounding. QIS rejects
absolute discrepancies above $10^{-12}$ in decimal returns. A valuation flag can coexist
with a zero gap.

The default rows cover one month, three months, year to date and twelve months.
Month to date and quarter to date are selectable. Coincident baselines appear once.
Year to date requires the prior year-end mark. Supply actual closing dates for a
non-calendar schedule. A missing baseline leaves a reason in the period result.
Partial months require explicit selection and use to-date or custom windows.

<a id="return-explain-history"></a>

#### Linked history

The black line shows the difference in wealth from two independently rebased NAVs,
in percentage points (pp). Both start at one. The preceding formula uses a multiplier
of 100 for this chart. **Last bp** is the final month's contribution. **Total pp** is
the cumulative contribution since the baseline. Each 1 pp equals 100 bp.

Apply [Frongello linking](brinson_attribution.md#multiple-periods-frongello-linking)
to the native active effects beginning just after the selected opening. A linked
increment is the change in its cumulative path. It includes growth of earlier effects.
Restart the calculation at each baseline. Subtracting two points on an inception
curve would retain the earlier wealth scale.

The default view spans 36 months. Short completed histories fall back to inception
when available. A single interval gets a history notice. **Up / n** counts native
effects greater than $10^{-12}$ divided by available months, excluding unavailable
estimates. This describes frequency. It supplies no test of skill.

<a id="return-explain-holdings"></a>

#### Holdings and booked returns

Use the [booked ledger](#four-views-of-return-attribution) with actual opening positions, including
weight drift. The research table ranks the five largest positive and five largest
negative monthly active contributions, then adds the signed remainder. The executive
default is three per side. Class and instrument rows partition the same gross result.
A fee debit reduces its own book's return. A smaller fund fee helps active performance.
Cash, funding and other signed items follow their source entries. Linked holdings
use the **net** path, including the intervening effect of expenses on wealth.

<a id="return-explain-brinson"></a>

#### Allocation, selection and interaction

Compute [single-period Brinson effects](brinson_attribution.md#single-period-bhb-effects)
on gross contributions. Divide each group's contribution by opening weight. At zero
weight use zero for its return and flag nonzero booked P&L. Interaction retains the
balance after allocation and selection. The monthly group table shows returns and
weights. The history table links all three effects on **gross** wealth.

For each book separately, link signed costs and other entries with its net path as
strategy and its gross path as base. Subtract the benchmark bridge from the fund
bridge by entry. Their total equals net active less gross active. Even identical
monthly fee rates can produce a nonzero bridge over time because each fee applies to
a different wealth path. This also explains why a linked fee on the holdings page
can differ from its contribution to the Brinson bridge.

<a id="return-explain-regression"></a>

#### Prior estimates and subsequent returns

The [prior monthly regression](factor_and_backtest_significance.md#prior-monthly-regression)
uses only rows released by the opening. Read the intercept in monthly bp, each slope
in decimal return per move unit and each contribution in bp. The small charts show
prior coefficients on separate scales. The pointwise 95% intervals quantify uncertainty
in those estimates. The residual is the subsequent return left after applying the
fit. If no fit or move is available, the known return is labelled **Unattributed**.

<a id="return-explain-matf"></a>

#### Opening exposures and model returns

For a supplied model such as MATF, use the latest
[loading matrix available at the opening](factor_risk_models.md#point-in-time-use-of-loadings).
For book $j$ multiply asset weights by the corresponding loading $b_{ik,s}$ and sum
over covered assets $C_t$. The active contribution from factor $k$ is

$$
f_{k,t}\sum_{i\in C_t}(w^P_{i,s}-w^B_{i,s})b_{ik,s}.
$$

Use the same moves and units as the loading fit. The model can disagree with prior
return-regression betas because it uses positions and externally supplied loadings.
Report absolute covered opening weight divided by total absolute opening weight in
each book. A flat book has no ratio. Leave weights at their actual size.
[Specific return and model adjustments](#four-views-of-return-attribution)
bring model effects to the ledger basis. Specific return, regression residual and
the NAV gap answer different questions.

<a id="return-explain-instruments"></a>

#### Instrument contributions by factor

Each matrix cell is one instrument's term in the active factor contribution above,
in monthly bp. Read across to reconcile gross booked P&L and down for class subtotals.
The appendix includes instruments with opening exposure or booked P&L in either book.
Fractional memberships appear under Multiple classes in this display. The class
calculations use the complete membership matrix. Portfolio-level entries appear
once below gross. Missing estimates display as n/a. A carried valuation can have
zero booked P&L while its factor and specific returns remain unknown.

## Worked example

### Compounding is not addition

A 10% gain followed by a 10% loss leaves 99% of the initial capital:

$$
\frac{P_2}{P_0} = 1.10 \times 0.90 = 0.99.
$$

This complete monthly example includes a zero-return baseline and performs no filling.

```python
import numpy as np
import pandas as pd

import qis

returns = pd.Series(
    [0.0, 0.10, -0.10],
    index=pd.to_datetime(['2025-01-31', '2025-02-28', '2025-03-31']),
    name='Illustration',
)
nav = qis.returns_to_nav(
    returns, is_log_returns=False, ffill_between_nans=False
)
np.testing.assert_allclose(nav.to_numpy(), [1.0, 1.10, 0.99])
assert np.isclose(nav.iloc[-1] / nav.iloc[0] - 1.0, -0.01)
```

### Minimal offline example

This report uses a clean subset of the frozen synthetic fixture. It is a demonstration of
report construction, not historical market performance. The 2018–2025 sample and seed are fixed.

```python
import matplotlib.pyplot as plt

import qis
from qis.datasets import generate_synthetic_universe

universe = generate_synthetic_universe(
    start='2018-01-02', end='2025-12-31', seed=20260725, apply_quirks=False
)
prices = universe.prices[['SEQ_US', 'SBD_TSY', 'SCM_GLD']]
figures = qis.factsheet(
    prices,
    benchmark='SEQ_US',
    reporting_frequency='monthly',
    add_rates_data=False,
    factsheet_name='Synthetic assets | monthly reporting',
)
assert figures and all(isinstance(figure, plt.Figure) for figure in figures)
for figure in figures:
    figure.canvas.draw()
    plt.close(figure)
```

The result is a multi-asset report. Selecting an input column as a reference does not create
a strategy backtest. The [gallery workflow](gallery.md#build-the-four-report-types) constructs
portfolio objects for the other three forms.

### One funded pair, four explanations

This example rebalances two assets to fixed weights at each opening. The first
month earns 140 bp gross for the fund and 80 bp for the base. A 5 bp fund fee
reduces the active result from 60 to 55 bp. The supplied factor explains the
first asset's return. The second asset contributes specific return.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qis.perfstats.config import ReturnTypes
from qis.portfolio.attribution.holdings_factor import (
    AttributionBook, compute_holdings_factor_attribution,
)
from qis.portfolio.attribution.return_attribution import compute_return_attribution
from qis.portfolio.reports.attribution_factsheet import (
    attribution_tables, generate_attribution_factsheet,
)

dates = pd.date_range("2024-01-31", periods=7, freq="ME")
assets = pd.DataFrame({
    "A": [.02, -.01, .03, .01, -.02, .04],
    "B": [0, .01, .01, -.01, .02, .01],
}, index=dates[1:])
moves = assets[["A"]].rename(columns={"A": "Market"})
units = {"Market": "simple return"}

def book(name, w, fee):
    opening = pd.DataFrame([w] * len(assets), index=dates[:-1], columns=assets.columns)
    pnl = assets.mul(w, axis=1)
    costs = pd.DataFrame({"Fee": fee}, index=assets.index)
    levels = np.r_[1., (1 + pnl.sum(axis=1) - fee).cumprod()]
    nav = pd.Series(levels, index=dates, name=name)
    return AttributionBook(nav, opening, instrument_pnl=pnl, costs=costs)

fund = book("Fund", [.7, .3], .0005)
base = book("Base", [.4, .6], 0.)
first = dates[0]
loadings = pd.DataFrame({"Market": [1., 0.]}, index=assets.columns)
model = compute_holdings_factor_attribution(
    fund, benchmark=base, asset_returns=assets, factor_returns=moves,
    loadings={first: loadings}, available_at={first: first}, factor_units=units,
    model_return_type=ReturnTypes.RELATIVE, currency="USD",
)
result = compute_return_attribution(
    fund, benchmark=base, currency="USD", groups=pd.Series({"A": "Risk", "B": "Reserve"}),
    methods=["holdings", "brinson", "regression", "factors"],
    factors=moves, factor_units=units, holdings_factor=model,
)
tables = attribution_tables(result)
for method in ("Holdings", "Brinson", "Regression", "Factors"):
    paths = tables[method + " returns"]
    np.testing.assert_allclose(paths["Linked gap"], 0., atol=1e-12)
    first_effect = .006 if method == "Brinson" else .0055
    np.testing.assert_allclose(paths["Target"].iloc[0], first_effect)

pages = generate_attribution_factsheet(result)
assert len(pages) == 7
for page in pages:
    page.canvas.draw()
    plt.close(page)
```

### Two monthly returns checked by hand

The [offline example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/factsheets/return_explain.py)
uses a synthetic monthly history ending in December 2024. It sets the final two
returns explicitly. Each opening restores 70% equity in the fund and 40% in the
base, with the balance in bonds. The fund pays 5 bp each month. The base pays zero.
A single supplied equity factor has loadings of one for equity and zero for bonds.

| Month | Equity | Bonds | Fund net | Base net | Net active |
|---|---:|---:|---:|---:|---:|
| November | +2% | 0% | +1.35% | +0.80% | +55 bp |
| December | −1% | +1% | −0.45% | +0.20% | −65 bp |

November earns $0.7 \times 2\% - 0.05\% = 1.35\%$ for the fund. Across both months,
$1.0135 \times 0.9955 - 1.008 \times 1.002 = -0.00107675$, or **−10.7675 bp**.
Adding the monthly spreads gives −10 bp and misses the change in invested wealth.

```python
from examples.factsheets.return_explain import run_example

aligned, figures, exported = run_example()
assert len(figures) == 7
assert aligned.regression.diagnostics.iloc[-1]["Status"] == "Fitted"
np.testing.assert_allclose(exported["Summary"]["Net active bp"].iloc[0], -65.)
for path in aligned.linked["2M"].values():
    np.testing.assert_allclose(path.sum(axis=1) * 10000, [55., -10.7675], atol=1e-8)
for figure in figures:
    plt.close(figure)
```

## Implementation in qis

Without `file_name`, the facade returns a list of Matplotlib figures and writes no report
file. With a filename, it saves the generated pages to PDF and returns the path string.
Pass an explicit, existing `local_path`; the default otherwise uses the package's configured
output directory. The PDF helper appends the current date by default. A PDF generation date
does not change the analytics sample cutoff.

Page count depends on the report type, selected appendices and available history.
Strategy factsheets include a separate **Performance confidence and stability** page by
default. The order is summary, full-history monthly-return
appendix when needed, inference, other requested appendices, then **Drawdown analysis**.
Use `add_performance_inference_sheet` and `add_drawdown_analysis_sheet` to select the
two default pages independently. The [drawdown example](drawdowns.md#strategy-returns-during-benchmark-drawdowns)
explains the dates, return bars and missing observations. The inference page has two columns:

| Panel | Sharpe diagnosis | Holdings-weighted alpha diagnosis |
|---|---|---|
| Summary | Full history, recent five years and recent three years: arithmetic Sharpe, IID-normal and HAC intervals | The same named windows: annualised mean residual return, HAC interval and two-sided p-value |
| Expanding history | Arithmetic Sharpe and HAC band | Mean residual alpha and HAC band |
| Rolling window | Arithmetic Sharpe and HAC band | Mean residual alpha and HAC band |

The left column uses `perf_params.freq_vol`; its intervals do not apply to the compound
per-annum Sharpe shown elsewhere in the report. The right column uses `freq_beta` and
`factor_beta_span` from the report. Each column labels its frequency and annualisation,
and tables disclose actual dates and observation counts. Alpha eligibility does not shorten
the standalone Sharpe sample. The appendix selects **only the first supplied benchmark**,
before fitting a single-factor model; it does not select a benchmark by its result or take
one coefficient from a multi-factor regression. Other pages retain their existing benchmarks.

<a id="return-explain-exports"></a>

### Saving Return Explain and its tables

1. Call [`compute_return_explain_periods`](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/attribution/return_explain.py)
   with two `AttributionBook` objects, `currency` and `groups`. Choose `as_of`,
   `horizons`, `month_ends` and `custom_baselines` here.
2. Use [`compute_holdings_factor_attribution`](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/attribution/holdings_factor.py)
   for the same books and dates through that close. Its `available_at` maps model
   cutoffs to releases. Pass that result as `holdings_factor` to
   [`compute_return_explain`](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/attribution/return_explain_alignment.py).
   The latter's `available_at` is a different input, the joint release series for
   historical regression rows.
3. Call [`generate_return_explain_factsheet`](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/reports/return_explain_factsheet.py)
   with the aligned result. Select `research=True` for six figures or
   `instrument_matrix=True` for seven. Use `history` to select a computed period.
   Pass names keyed by ID and `use_instrument_names=True` for labels. Missing names
   fall back to identifiers. Duplicate names retain their identifiers.
4. Save with `qis.save_figs_to_pdf`. Each page links to its own Return Explain section
   in the stable handbook and in a self-contained HTML guide. Move the PDF and the
   versioned HTML file together. For another PDF writer call
   `install_return_explain_guide(directory)` beside the PDF. The strategy–benchmark
   facade accepts `return_explain_report=aligned` and `return_explain_options`.
   Select one attribution appendix per report.

Use [`return_explain_tables`](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/reports/return_explain_exports.py)
with the same result, period, horizons and names. Pass the returned mapping to
`save_return_explain_csv(tables, path)` for a UTF-8 ZIP or
`save_return_explain_workbook(tables, path)` for Excel with `openpyxl`. Both use
computed values. Excel formatting leaves stored numbers unrounded to display precision.

| Tables | Keys and units |
|---|---|
| Summary, Periods, Monthly returns | Horizon or close and opening. Summary active effects use bp. Other returns are decimals. |
| Positions, Matrix, Membership | Join on original ID. These tables retain the full universe, including flat names. |
| Holdings, Asset effects, Classes, Ledger | Close and ID, class or ledger entry. Weights are fractions. Costs enter with their contribution sign. |
| Estimates, Fit diagnostics, Fit samples, Regression | Close and parameter, prior close or status. Slopes and bounds use declared move units. |
| Exposures, Coverage, Factor effects | Close and factor or book. Coverage retains the cutoff and release. |
| Linked tables, Native gaps | Contributions from the selected baseline or signed discrepancies in decimal returns. Linked ledger requires booked entries. |
| Settings, Fields | Source, units, timing, availability and blank-value rules. |

### Adding attribution to a factsheet

The [calculation module](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/attribution/return_attribution.py)
prepares the result once. The [report module](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/reports/attribution_factsheet.py)
renders the selected methods in the order above. Pass `attribution_report=result` to
`qis.factsheet` or include that key in the `override` dictionary of
`fetch_default_report_kwargs` for a portfolio generator. Omitting it preserves the
original pages. The selected legs, interval dates and rebased NAVs must match.

| Caller | How to select the appendix |
|---|---|
| Prices or returns via the facade | Supply named NAVs for the chosen columns. For a return-only fit use `methods=["regression"]`, factor moves and their units. Include the facade's opening baseline. The direct price generator still returns one figure. |
| Single strategy | Use an absolute result. The strategy summary also requires benchmark prices. A market reference on the summary does not turn the result into active attribution. |
| Strategy and benchmark | Use `kind="strategy_benchmark"` and the same `strategy_idx` and `benchmark_idx` as the books. Selecting Brinson in the appendix replaces the usual merged page. Use either the combined result or the dedicated `holdings_factor_report`. |
| Multi-strategy | Supply one named pair with the chosen `base_portfolio_id` as benchmark. The existing comparison and inference family stays intact. |

Each method exports `contributions` on closing dates, linked `increments` and
`returns` with target and gaps. For example, `tables["Holdings increments"].cumsum()`
gives linked paths and `tables["Regression coefficients"]` includes units and confidence
limits. `tables["Factors Active asset increments"]` retains the full active matrix.
The data remain in decimal units before rounding. Missing or misaligned inputs fail
before rendering. An unexplained NAV difference stays visible.

#### Displaying instrument names

Tickers are the default. Pass `use_instrument_names=True` with `attribution_report`
to show names on the ranked holdings page and in the holdings-based factor detail.
The paired generator also accepts this flag with `holdings_factor_report`. QIS first
checks an explicit `instrument_names` mapping, then each selected portfolio's
`instrument_names` and `tickers_to_names_map`, starting with the strategy.
Blank or missing names fall back to the ticker. When names coincide, each row keeps
its ticker in parentheses. The setting leaves the calculations, rankings and
ticker-indexed exports unchanged.

For standalone figures supply a dictionary or a Series indexed by ticker. Using the
funded pair above, the following call labels A and B without changing their identifiers.

```python
pages = generate_attribution_factsheet(
    result, use_instrument_names=True,
    instrument_names={"A": "Equity fund", "B": "Bond fund"},
)
for page in pages:
    plt.close(page)
```

Use `offline_directory` for standalone figures or `attribution_directory` with a
portfolio generator. The facade supplies the PDF directory automatically when writing
a file. Keep the generated HTML companions beside the PDF. The frequency preset
controls the surrounding report. It does not aggregate, refit or shorten the appendix.

### Holdings-weighted alpha inference

For strategy simple return $r_{p,t}$, benchmark simple return $r_{b,t}$ and period cash return
$r_{f,t}$, the raw exposure-adjusted return is

$$
a_t = (r_{p,t}-r_{f,t})
      - \widehat{\beta}^{\mathrm{holdings}}_{t-1}(r_{b,t}-r_{f,t}).
$$

The portfolio beta is the sum of instrument betas times actual signed holdings exposures as
fractions of NAV, without renormalisation. Instrument betas use EWMA-demeaned log returns,
point-in-time `X0` initialisation and a warm-up of `factor_beta_span` paired observations.
Available pre-report history can warm the estimates; the realised alpha sample starts only
inside the performance measurement period and never includes padded starting zeros. The beta
and holdings known at the opening of each return interval are applied one period later.
Using log-return betas for this simple-return attribution is a second-order approximation;
the residual accounting identity itself is exact on the supplied simple-return basis.

This definition recognises changes in allocations, leverage and position direction at the
selected beta-grid dates, using the holdings observed at those dates. Exposure changes within
an interval, omitted systematic factors and costs remain in the realised residual; it is not
a pure measure of manager skill. It is **not** the intercept of a constant-beta regression of portfolio
NAV returns, which averages realised exposures over its estimation sample. See
[holdings exposure versus model-layer NAV regression](model_layer_attribution.md#holdings-exposure-versus-model-layer-nav-regression).
For a long-only strategy, separating the specified market exposure can reveal why a positive
Sharpe does not by itself establish positive residual alpha. One benchmark does not remove
every possible systematic exposure.

Default inference uses the existing internal `qis.utils.regression.estimate_hac_mean` on **unsmoothed**
$a_t$, with Bartlett HAC covariance, its one-parameter finite-sample correction and a normal
reference distribution. The null is zero mean exposure-adjusted return. The mean, standard
error and confidence limits are annualised linearly by $\mathrm{af}$; the p-value is unchanged.
The displayed expanding and rolling curves repeat that mean test on their stated samples,
not on an already EWMA-smoothed alpha curve. Both return legs use the same supplied cash
rates, or explicitly assume zero cash. Costs already present in NAV are not deducted again.

By default, all non-zero held instruments need finite, warmed-up betas and known holdings at
the opening date. Missing coverage makes that period's alpha unavailable; the appendix neither sums a
partial set of betas nor substitutes beta one or a NAV-regression estimate. Missing holdings
or a missing reference therefore produce a warning and unavailable alpha diagnostics, not
fabricated inference. The Sharpe side remains independently available where eligible.

### Optional holdings-alpha coverage

All three factsheet entry points accept
`alpha_coverage=None`, which retains strict coverage and the existing page set. Passing
`qis.HoldingsAlphaCoverage` explicitly enables report-only coverage assistance and adds
paginated coverage audit pages after the inference pages. It does not modify portfolio NAV,
actual holdings, page one, Sharpe calculations, the beta estimator or its warm-up.

The policy uses this order at each opening beta-grid date:

1. Use the instrument's own eligible beta whenever available, including tiny positions.
2. Otherwise, use a proxy **only** if the instrument appears in `proxy_map` and the named
   column in the supplied `proxy_prices` has an eligible beta to the same first benchmark.
   Proxy betas use the same EWMA mean adjustment, initialisation, span-length eligibility
   and one-period application lag. Their prehistory is fitted separately; it does not change
   the own-instrument fit. Own beta automatically takes precedence once eligible.
3. Remaining missing-beta exposures may be omitted only within **both** configured limits:
   `weight_tolerance` per instrument and `total_weight_tolerance` on the sum of absolute
   omitted weights. Defaults in the opt-in object are 1e-6 and 1e-5 NAV units, respectively
   (0.01 and 0.1 basis points of NAV). Long and short positions cannot cancel this cap.
   If the gross cap is exceeded, no dust positions are selected for omission on that date.
4. Any unresolved material exposure or unknown weight leaves alpha unavailable. Covered
   weights are never renormalised. Set both tolerances to zero for proxy-only assistance.

Proxy mappings are an explicit modelling assumption, not a discovered substitute. Select them
before examining significance results. Supply histories on the same reference-currency and
hedging basis as the instruments, available as of each estimation date. QIS checks identifiers,
dates and price validity; it cannot certify risk similarity, currency metadata or vintage
availability from a price DataFrame. A mapping applies over the supplied history: it must be
defensible over that entire period, not selected retrospectively from future correlations.
No mappings are inferred from asset groups, no proxy chains are followed, and no missing
returns or warmed-up betas are backfilled. An unavailable proxy remains unavailable.

The following configuration fragment illustrates the API; `proxy_prices` is supplied by the
caller and `Young fund` must be an actual holdings column. It is not a recommended real-asset
mapping. Pass `coverage` as `alpha_coverage=coverage` to `generate_strategy_factsheet`,
`generate_strategy_benchmark_factsheet_plt` or `generate_multi_portfolio_factsheet`.

<!-- docs-test: skip -->
```python
coverage = qis.HoldingsAlphaCoverage(
    weight_tolerance=1e-6,
    total_weight_tolerance=1e-5,
    proxy_map={"Young fund": "Approved risk-matched index"},
    proxy_prices=proxy_prices,
)
```

A complete offline example renders both strict and assisted quarterly factsheets:

```console
python -m examples.factsheets.holdings_alpha_coverage
```

The [runnable source](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/factsheets/holdings_alpha_coverage.py)
uses the frozen synthetic universe, an explicitly declared proxy and a tiny missing-beta
holding. It removes instrument history **only from the reporting copy after backtesting**;
NAV, units and weights remain identical. This isolates reporting coverage from investment
performance. The quarterly preset uses six-year (24-return) rolling inference windows.
The fixed recent five- and three-year inference rows remain unavailable at quarterly
frequency because they contain fewer than 24 returns; this is an expected eligibility
check, not a failed calculation. The coverage audit shows proxy/dust usage, exclusions and the strict comparator. A different
real-asset proxy requires its own economic justification and point-in-time data validation.

```python
from examples.factsheets.holdings_alpha_coverage import run_example as run_coverage_example

coverage_workflow = run_coverage_example()
assert any("coverage audit" in figure.get_suptitle()
           for figure in coverage_workflow["reports"]["assisted"])
```

The same instrument mapping is used for both sides of a paired comparison; multi-strategy
reports validate the union universe and restrict mappings to each pair/embedded portfolio.
Marginal alpha still subtracts the two realised adjusted return series on paired dates.
The declared multiple-testing family is unchanged; no unavailable tests are dropped. Raw Sharpe
tests do not change, but their Holm-adjusted values can change when alpha p-values or whole-family
availability change, because the adjustment covers both metrics together.

Audit pages show lagged direct, proxy, omitted and unresolved **gross** exposures, their
mean/max levels and affected-date counts, every explicit mapping and every excluded return-date
interval. Unknown weights are shown as unknown, not zero. Paired pages also show joint
exclusions; single-strategy pages disclose any earlier valid dates discarded by the existing
latest-continuous-sample rule. Multi-strategy reports show the base coverage audit once.
Internal report data retain `strict_beta`, `strict_alpha`, `strict_complete_coverage`,
`direct_gross`, `proxy_gross`, `omitted_gross`, `uncovered_gross`, `total_gross` and
`unknown_weights` alongside the assisted series. `complete_coverage` means eligible under
the declared policy, not necessarily direct coverage of every holding.

> **Pitfall.** Proxy-assisted/dust-adjusted holdings alpha is an approximation, not a
> claim that unknown market exposure is manager skill. Small weights do not guarantee a
> small beta error. HAC confidence intervals describe the specified adjusted return process;
> they do not include proxy misspecification or omitted-exposure uncertainty. The strict
> comparator remains available, and the policy must not be tuned to improve a p-value.

### Inference sample safeguards and interpretation

Completed sampling boundaries are used; missing interior observations are not filled or
dropped. Minimum eligibility is 24 returns and two observation-equivalent years, with an
additional HAC requirement of at least five observations per lag term. Automatic lag counts
use the existing Newey–West rule. These are display safeguards, not finite-sample coverage
guarantees. Quarterly inference uses a complete six-year rolling window (24 returns), with
no shorter-window fallback below that minimum. Other sampling grids retain the five-year
window, falling back to three or two complete calendar years with a warning. The policy is
applied separately to the Sharpe and alpha grids, including paired and multi-strategy detail
pages. The fixed recent five- and three-year summary rows are not extended: at quarterly
frequency they remain unavailable with only 20 and 12 returns. Unavailable or undefined
estimates remain labelled as such rather than being
replaced by IID inference. The expanding chart normally warms up for three observation-equivalent
years, falling back to the eligible minimum with a warning. The two columns can therefore
have different actual sample dates, warm-ups and fallback windows.

Bands are pointwise, not simultaneous; overlapping windows are dependent and neither p-values
nor intervals adjust for strategy selection or repeated inspection. HAC inference remains
asymptotic and exploratory: it is not a calibrated certificate of skill, and it does not
propagate uncertainty about an unobserved true beta or a selected exposure model. The target
is the mean of the specified, realised holdings-beta-adjusted return process. The existing
[finite-sample qualification limits](factor_and_backtest_significance.md) remain in force:
Stage 5 is incomplete, and this reporting addition does not change legacy estimator defaults
or acceptance gates.

Clickable page footnotes link to [Sharpe inference](performance_analytics_and_sharpe.md#single-strategy-confidence-intervals),
the holdings/model-layer distinction and the significance guide. The canonical
[`VOLPARITY_PORTFOLIO` example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/factsheets/strategy.py)
generates this appendix with SPY, the first benchmark, while retaining the other report
benchmarks. It uses the optional free-data download and the existing `run_local` convention;
generated report previews and supporting outputs remain outside the source checkout.

### Paired strategy-benchmark inference

`generate_strategy_benchmark_factsheet_plt` adds a
default-on **Incremental performance** page **before Brinson**, leaving page one unchanged.
Set `add_performance_inference_sheet=False` to omit inference both here and in any standalone
strategy factsheets appended by this call. The flag retains its previous forwarding behaviour.

The comparison portfolio is `portfolio_datas[benchmark_idx]`, subtracted from
`portfolio_datas[strategy_idx]`. This is distinct from the **market reference**: the first
column of `multi_portfolio_data.benchmark_prices`, used for both holdings-beta fits.
For example, compare TAA with SAA while using SPY to remove the same market exposure.
No benchmark is selected by its p-value or outcome.

| Row | Paired Sharpe difference | Marginal holdings alpha |
|---|---|---|
| Summary table | Full, recent five and recent three years: arithmetic Sharpe difference, paired HAC 95% CI and two-sided p-value | The same named windows: annualised mean alpha difference, HAC 95% CI and two-sided p-value |
| Expanding history | Expanding paired Sharpe difference and pointwise HAC band | Expanding mean alpha difference and pointwise HAC band |
| Rolling window | Six-year at quarterly, otherwise five-year paired Sharpe difference and pointwise HAC band | Six-year at quarterly, otherwise five-year mean alpha difference and pointwise HAC band |

Positive values favour the strategy. The nulls are equal arithmetic Sharpes and zero mean
incremental exposure-adjusted return, respectively. Let $s$ denote strategy, $c$ comparison,
and $m$ the common market reference. The raw marginal payoff is

$$
\Delta a_t = a_{s,t}-a_{c,t}
 = r_{s,t}-r_{c,t}
 - (\widehat{\beta}^{\mathrm{holdings}}_{s,t-1}
    -\widehat{\beta}^{\mathrm{holdings}}_{c,t-1})(r_{m,t}-r_{f,t}).
$$

The same cash return cancels between the two portfolio legs but remains in the market excess
return. The [holdings-alpha definition](#holdings-weighted-alpha-inference), lagged exposure
timing, EWMA demeaning and per-instrument warm-up apply separately to each portfolio.
Both portfolios must have complete holdings-beta coverage on a date for marginal alpha to
be available. NAV costs are retained without further deductions; comparable fee, cash and
currency bases remain the caller's responsibility. Intraperiod exposure changes and omitted
factors can remain in this residual: it is not pure manager skill or a NAV-regression alpha.

The left column delegates to public `qis.sharpe_difference_test` on the two aligned return
series. Its paired influence series preserves cross-portfolio covariance; subtracting two
standalone CI bounds or adding their variances would be wrong. The right column tests the
**unsmoothed difference** directly through the canonical internal mean-only
`qis.utils.regression.estimate_hac_regression(x=None, span=None)`, using Bartlett HAC and the
one-parameter finite-sample correction. Alpha mean/SE/bounds scale by $\mathrm{af}$;
Sharpe differences/SE/bounds by $\sqrt{\mathrm{af}}$. Identical non-degenerate portfolios
give difference zero, zero SE and p-value one, not independent-sample uncertainty.

Sharpe uses `perf_params.freq_vol`; alpha uses the report's `freq_beta` and
`factor_beta_span` (direct-call defaults `B` and 260; reporting presets supply their own).
Each test uses paired dates within its column; alpha warm-up does not shorten the Sharpe
sample. All [sample safeguards](#inference-sample-safeguards-and-interpretation) apply,
including no condensation of interior gaps, minimum 24 returns and two observation-equivalent
years, six-year quarterly rolling windows and the warned 5/3/2-year fallback on other grids.
Quarterly three- and five-year summary tests remain unavailable under the 24-observation
minimum; this rolling-chart change does not alter the declared multi-strategy test family.
CIs remain exploratory, pointwise and
asymptotic; repeated windows and the two diagnostics are not a multiplicity-adjusted family.
No further calibration is performed, Stage 5 remains incomplete, and legacy defaults and
acceptance gates are unchanged.

Run `Locals.PAIRED_INFERENCE` through `run_local` in the
[strategy-benchmark example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/factsheets/strategy_benchmark.py).
It compares VolParity with EqualWeight on free Yahoo ETF prices, uses SPY as the market
reference, monthly reporting, zero cash and the same stated trading-cost setting. Output goes
through YAML-configured `qis.local_path`, or the explicit `output_path` override. The three-page
result is summary, paired inference, then Brinson. Footnotes link to this guide, holdings-beta
methodology and HAC limitations. The report-only adapter is
[`_paired_performance_inference.py`](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/reports/_paired_performance_inference.py);
the estimators remain in their canonical modules.

### Multi-strategy inference against a base

`generate_multi_portfolio_factsheet` adds a default-on
**Incremental performance vs base** overview immediately after its unchanged first page,
before group reports and standalone strategy appendices. `base_portfolio_id=0` selects the
first portfolio by position, not by its observed performance. All other portfolios are
compared with this base in their original order; the base has no self-comparison row.

| Row | Paired Sharpe difference | Marginal holdings alpha |
|---|---|---|
| Full eligible history | Each portfolio minus base: estimate, HAC 95% CI, raw and Holm p-values | Same comparisons, after subtracting the difference in lagged holdings-market exposure |
| Recent five years | Same statistics over the recent paired sample | Same statistics over the recent paired alpha sample |
| Recent three years | Same statistics over the recent paired sample | Same statistics over the recent paired alpha sample |

Each panel is a compact forest plot with numerical results, actual dates, observation count
and HAC lag. At most six non-base portfolios appear on a page; additional portfolios continue
on subsequent overview pages, without selecting winners or omitting poor results. Axis scales
are shared across windows and pages within each metric, but Sharpe and alpha have different
units. Portfolio positions identify rows even if display names coincide or are shortened.

The [paired estimators and marginal-payoff identity](#paired-strategy-benchmark-inference)
are unchanged. The first **market benchmark** in `benchmark_prices` supplies instrument betas
for both legs; the **base portfolio** is the comparison, not a replacement regression factor.
Actual signed holdings, EWMA demeaning, span-length warm-up, prior exposures and complete
coverage remain required. No NAV-regression or beta-one fallback is introduced. Sharpe uses
`perf_params.freq_vol`; alpha uses `freq_beta` and `factor_beta_span`. Supply comparable cash,
currency, costs and mandate conventions. Positive differences favour the non-base portfolio.

Each portfolio/base pair uses its own eligible sample within the requested window; a late
strategy does not truncate earlier pairs. Leading/trailing missing data are trimmed, not
interior gaps. Alpha eligibility does not shorten the paired Sharpe sample. The same minimum
24 returns, two observation-equivalent years and HAC requirement `N >= 5*(L+1)` apply. An
unavailable test remains **N/A** with a warning, not zero or an invented non-rejection. Since
pairs can have different dates, the overview is not a matched-universe ranking.

The overview predeclares **one Holm family** before computing any results: all non-base
portfolios × two metrics × three windows, including every page. With $K$ comparisons there
are $6K$ tests. The canonical `adjust_pvalues` applies Holm once to their two-sided raw
p-values, allowing dependence among comparisons and overlapping windows. If **any** declared
p-value is unavailable, all Holm values are N/A; valid raw results are still displayed. The
family is never reduced, split by page or completed with fabricated p-values. The 95% CIs are
**pointwise**, not simultaneous or Holm-adjusted. Holm's familywise error-control justification
requires valid input p-values: it does not repair finite-sample HAC miscalibration, account
for a hidden strategy search, or turn these diagnostics into a certificate of skill.

Set `add_performance_inference_sheet=False` to suppress the overview and inference in
appended standalone factsheets. Independently, `add_pairwise_inference_sheets=True`
(default False) adds the existing expanding/rolling paired page for each non-base portfolio,
after the overview and before other appendices. Detail-page p-values remain raw; repeated
curve endpoints are not extra members of the overview's declared family. A single-portfolio
input warns and skips comparison pages. Other page-one settings are not changed by the base.

Run `Locals.PERFORMANCE_INFERENCE` through `run_local` in the
[multi-strategy VolParity example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/factsheets/multi_strategy.py).
It compares spans 10/20/40/60/120 with span 5 on free Yahoo ETF prices, using SPY as market
reference, monthly reporting, explicit zero cash and equal trading-cost settings. It produces
the summary plus one overview page; output follows YAML-configured `qis.local_path` or the
explicit `output_path` argument. Footnotes link to this section, holdings-alpha methodology
and the significance guide. The private report adapter
[`_multi_performance_inference.py`](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/reports/_multi_performance_inference.py)
only assembles canonical paired estimators and the established Holm correction. No further
calibration is performed; Stage 5 remains incomplete, and legacy estimator defaults and
acceptance gates are unchanged.

### Configurable alpha inference and same-sample sensitivity

All three inference-enabled report generators accept the keyword-only `alpha_inference`:
`generate_strategy_factsheet`, `generate_strategy_benchmark_factsheet_plt`, and
`generate_multi_portfolio_factsheet`. It is also forwarded through `factsheet` and to any
embedded standalone or pair-detail pages. The option belongs to the alpha column only;
the arithmetic Sharpe estimand, IID option, paired covariance and Bartlett HAC calculations
are unchanged, as is page one.

<!-- docs-test: skip -->
```python
from qis.perfstats.significance import InterceptInference

figures = qis.generate_strategy_factsheet(
    portfolio_data=portfolio,
    benchmark_prices=benchmarks,  # Only the first market reference supplies holdings betas.
    alpha_inference=InterceptInference.PREWHITENED_AR1,
)
# Omit alpha_inference (or pass BARTLETT_HAC) to retain the existing default.
```

| Alpha method | What changes | What does not change |
|---|---|---|
| `BARTLETT_HAC` (default; **B**) | Bartlett covariance of the centred raw alpha returns | The holdings-adjusted payoff, arithmetic sample mean, eligible dates, annualisation and Sharpe |
| `PREWHITENED_AR1` (opt-in; **PW**) | AR(1) filter on the intercept influence, Bartlett covariance of its innovations, then recolouring | The same payoff and mean; it does not re-estimate holdings betas or regress portfolio NAV on a factor |

The report always compares both methods on **one validated sample** per window/endpoint,
using the same original observation count, dates and automatic Newey–West lag count.
Prewhitening produces one fewer innovation; it does not remove another return from the
reported sample. Both methods retain the original-sample finite-sample normalisation and a
normal reference. The selected method supplies the primary CI and p-value. The other is
labelled sensitivity: a second CI/p-value in the alpha table, dashed bounds in the time-series
panels, and dashed intervals plus raw p-values in the multi-strategy overview. Annual alpha
means, SEs and bounds are in return units per year, not Sharpe units. Internal report tables
retain the SEs and fitted AR coefficient for reproducibility.

The multi-strategy Holm family remains **6K primary tests**: K portfolio/base pairs, two
metrics, three windows. Only the selected alpha method enters that family; alternate-method
p-values are **unadjusted sensitivity diagnostics outside Holm**, not a second inferential
claim or a reason to select the smaller p-value. Choose the primary method before inspecting
results. Missing primary results disable all family adjustments as before; failure of an
alternate fit does not invalidate otherwise available primary tests.
Raw Sharpe estimates, CIs and p-values are identical across alpha settings. Their **Holm-adjusted**
p-values can change when primary alpha p-values change, because Holm operates on the joint
predeclared family; this is not a change to the Sharpe estimator.

Prewhitening can help when the **alpha return process** has persistent serial dependence.
Slow-moving weights or betas alone do not establish that. An AR(1) filter adds estimation
noise, can be unstable and need not capture all dependence; it is not uniformly preferable,
particularly in short samples. The existing minimum-sample rules apply to both methods.
Degenerate influence, unstable AR coefficient or invalid variance yield N/A and a warning,
without clipping, method substitution or a manufactured p-value. An exactly identical paired
portfolio retains Bartlett's neutral zero difference/SE and p=1; its degenerate AR fit stays
unavailable. Neither method propagates uncertainty in an unknown true beta. See the
[prewhitening derivation and limitations](factor_and_backtest_significance.md#ar1-prewhitening-of-the-intercept-score).

Do not assume every call produces one page. Close figures after saving or inspection in
batch processes.

For direct generator calls, use `qis.fetch_default_report_kwargs` to build the preset.
Caller overrides take precedence, so overrides to one frequency/window should be reviewed
alongside the related fields. See the [full-control example](factsheets.md#full-control).

The [facade source](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/reports/factsheet_facade.py)
defines dispatch and output handling; the
[configuration source](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/reports/config.py)
defines presets. The [batch analytics scripts](https://github.com/ArturSepp/QuantInvestStrats/tree/main/tools/docs_analytics)
generate figures, supporting tables and provenance together.

## Interpretation and limitations

<a id="how-to-interpret-and-choose-a-report"></a>
<a id="constraints-and-common-failure-modes"></a>

- A single-strategy `PortfolioData` report without `benchmark_prices` raises
  `ValueError`. A `kind` override must match the supplied object; it does not construct
  portfolios from raw prices.
- In multi-portfolio reports, the comparison portfolio and the market reference series are
  separate inputs. Supply the reference panel on `MultiPortfolioData`; the facade's
  standalone `benchmark_prices` argument is used on the raw-pandas and single-strategy paths.
- Missing observations, stale values and ragged histories can give panels different effective
  samples. Neither the facade nor its frequency guard certifies tradability or data quality.
- `add_rates_data=True` attempts a download through the optional `data` extra.
  Missing yfinance or an empty result can leave `rates_data=None`. Verify coverage and
  conventions; do not infer successful excess-return calculation from that flag alone.
- Dense tables and legends require visual review at the intended display size. Layout tests
  check geometry, not readability. Reduce the series count or adjust documented display settings.
- Synthetic reports demonstrate behaviour under specified inputs. Their returns, Sharpe ratios
  and drawdowns are not estimates of an investable strategy's expected performance.

## See also

- [Factsheet API and configuration reference](factsheets.md)
- [Factsheet gallery and regeneration](gallery.md)
- [Frequency and annualisation](frequency_convention_note.md)
- [Portfolio backtesting](portfolio_backtesting.md)
- [Brinson attribution and the single-period reconciliation](brinson_attribution.md#why-the-factsheet-shows-positive-selection)
- [One-year tail-risk Appendix for the weights and tracking-error report](gaussian_var.md#one-year-tail-risk-for-the-strategy-and-benchmark)
- [Documentation and figure standard](documentation_standard.md)

## References

1. Bacon, C. R. (2008). *Practical Portfolio Performance Measurement and Attribution*, 2nd edition. Wiley. The performance-measurement conventions behind factsheet statistics.
2. Sepp, A. qis: Performance analytics, portfolio backtesting, risk analysis, and factsheet reporting in Python. [Software citation metadata](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).
