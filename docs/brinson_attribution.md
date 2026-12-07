---
myst:
  html_meta:
    description: >-
      Calculate allocation, selection and interaction effects from portfolio and benchmark
      weights and returns. Link the effects across periods using the Frongello method.
---

<a id="brinson-attribution-contributions-sector-returns-and-linking"></a>

# How to calculate Brinson attribution in Python

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-09-13](https://github.com/ArturSepp/QuantInvestStrats/commit/29fb6ce856e4480d9643508842a7ef5beff56cf9)*

Implemented in [qis — Quantitative Investment Strategies](https://github.com/ArturSepp/QuantInvestStrats).
Software citation: [CITATION.cff](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).

Brinson attribution decomposes a portfolio's return relative to a benchmark into
allocation, selection and interaction effects. This article describes the BHB
convention and multi-period linking implemented in
[qis](https://github.com/ArturSepp/QuantInvestStrats).

## Overview

This file, `docs/brinson_attribution.md`, is the authoritative methodology and
calculation contract for QIS Brinson attribution. Update it when changing the
calculation or its conventions. The numerical implementation is
[`src/qis/portfolio/attribution/brinson.py`](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/attribution/brinson.py);
the packaged note points here and does not maintain a second methodology.

QIS decomposes the difference between a strategy and its benchmark into asset
allocation, instrument selection and interaction. The canonical entry point is
`qis.compute_brinson_attribution_table`; `MultiPortfolioData` prepares stored
portfolio histories for the same function. The reporting module re-exports this
function and contains only presentation code.

## Inputs, notation, and assumptions

| Convention | This article |
|---|---|
| Return basis | Arithmetic (simple) return contributions |
| Sampling grid | Native return dates; `freq` aggregates the linked increments for display |
| Annualisation | None |
| Mean adjustment | Not applicable |
| Timing | Realised weight held before each return, $w_{i,t-1}$ |
| Output units | Decimal return contributions; linked totals reconcile compounded returns |
| qis default | Frongello-linked (`is_linked=True`); interaction merged into selection; gross of costs |

| Symbol | Meaning and units |
|---|---|
| $p$, $b$ | Strategy portfolio and benchmark, respectively. |
| $i$, $g$, $t$ | Instrument, classification group and native return date. |
| $r_{i,t}$ | Instrument simple return over the period ending at $t$, in decimal units. |
| $w_{i,t-1}$ | Realised portfolio weight immediately before that return. |
| $c_{i,t}$ | Instrument arithmetic contribution to portfolio return, in decimal units. |
| $A_{g,t}$, $S_{g,t}$, $I_{g,t}$ | Group allocation, selection and interaction effects. |
| $P_t$, $B_t$ | Strategy and benchmark wealth starting from one at the report baseline. |
| $a_{g,t}$, $F_{g,t}$ | A raw effect and its cumulative linked value; superscript $e$ identifies allocation, selection or interaction. |

Effects are return contributions, with no annualisation. Multiplying a decimal effect
by 100 expresses it in percentage points. Use the same currency, valuation dates and
group classification for both portfolios.

### Input convention and timing

Use **arithmetic return contributions**, not log returns, unweighted instrument
returns or currency P&L. For instrument i and return date t:

$$
c_{i,t}=w_{i,t-1}r_{i,t}.
$$

The weight is the realised weight held before the return, including drift from
earlier dates. It is not the target or end-of-period weight. If starting from
currency P&L, divide by the preceding portfolio NAV. All four low-level input
frames need identical, ordered, unique return dates. Instruments may differ
between portfolios; their union is retained using canonical identifiers.

For group g, sum its instrument contributions and weights:

$$
c_{p,g,t}=\sum_{i\in g}c_{p,i,t},\qquad
w_{p,g,t}=\sum_{i\in g}w_{p,i,t-1},\qquad
r_{p,g,t}=c_{p,g,t}/w_{p,g,t}.
$$

Apply the same definitions to the benchmark b. Division by group weight is
essential: the grouped contribution already contains that weight.

A missing instrument column or NaN cell is treated as zero, following stored
portfolio history conventions. This is appropriate only for inactive/missing
holdings: supply complete P&L and weights for live positions. Every instrument
requires a classification; infinite inputs and duplicate identifiers are rejected.
Preferred group order is preserved, with additional observed groups appended.

### Fractional look-through and reporting windows

Keep `group_data` as an instrument-indexed Series of ordinary classifications and
pass a static instrument-by-sleeve DataFrame separately as `lookthrough_matrix`.
Each supplied row must contain finite nonnegative fractions summing to one
(absolute tolerance 1e-10). Rows omitted from the matrix retain their ordinary
Series label. No exposures are inferred and no row is normalised. A matrix may
cover the union of instruments used by several portfolios. Conflicting ordinary
labels for a shared instrument require explicit labels or an explicit matrix row.

The same resolved partition splits beginning-of-period weights and arithmetic
instrument contributions before group returns and BHB effects are calculated.
A 52% private-equity, 16% private-debt, 22% hedge-fund and 10% insurance-linked
split attributes those fractions of a mixed fund's observed return. It does not
identify the four sleeves' separate underlying returns.

The auxiliary inputs flow through `PortfolioData`, `MultiPortfolioData`, the
strategy, multi-strategy and strategy/benchmark factsheets, and `qis.factsheet`.
`PortfolioData.group_data` remains a Series; no backtest or saved portfolio is
modified. Without `lookthrough_matrix`, the existing categorical calculations,
portfolio NAV, trading-cost and turnover totals are unchanged. Passing a
DataFrame through `group_data` is rejected with guidance to use the separate
parameter. The low-level `asset_class_data` keyword remains an alias for Series
labels; the exposure helper's `group_loadings` remains an alias for a complete
matrix. Do not supply both an alias and its replacement.

Exposure, P&L, attributed instrument turnover, and attributed instrument costs
use the same fractions. These trading panels describe the fund's trading, not
unobserved trading inside the fund. Group NAV statistics compound the split
contributions before computing performance. Standalone sleeve VaR and tracking
error use fractional positions with the original covariance and are not additive.
Euler risk contributions are split additively and reconcile to total risk.
`RiskModel.compute_tre_by_group_loadings_at_date` remains a separate general
interface: its loadings may be signed or overlapping and need not sum to one.

`generate_strategy_benchmark_factsheet_plt` accepts `brinson_time_period` independently
of its overall reporting period. The first shared NAV in the selected window is
the baseline, not an attributed return. For a 31 December 2020 baseline, the first
included return is the next native observation. All Brinson panels use this
window. The legacy `brinson_group_data` Series keyword is an alias for report-wide
`group_data`; use `lookthrough_matrix` for fractional overrides.

`generate_lookthrough_exposures_factsheet` uses the same labels and optional matrix.
Grouped horizontal bars compare the native-observation mean of beginning weights
with realised end-date holdings, including drift. The tracking-error report has
three independent grids: `lookthrough_matrix` for asset classes,
`sub_ac_lookthrough_matrix` for sub-asset classes, and `turnover_lookthrough_matrix`
for instrument-turnover attribution. Pass each explicitly when all three grids
require fractional reporting.

Static fractions are a descriptive accounting assumption. Supplying today's
fractions over a historical window does not establish point-in-time underlying
holdings. Dated partitions and constituent-level realised returns are outside
this interface.

## Methodology

### Single-period BHB effects

For each group:

$$
\begin{aligned}
A_{g,t} &= (w_{p,g,t}-w_{b,g,t})r_{b,g,t}, \\
S_{g,t} &= w_{b,g,t}(r_{p,g,t}-r_{b,g,t}), \\
I_{g,t} &= (w_{p,g,t}-w_{b,g,t})(r_{p,g,t}-r_{b,g,t}).
\end{aligned}
$$

Their sum is the group active contribution, and the sum over groups equals
strategy return minus benchmark return for that period. QIS uses the BHB
allocation definition above, without subtracting the benchmark total return from
each sector return. Do not mix it with the Brinson-Fachler allocation convention.
The BHB terminology follows [Brinson, Hood and Beebower (1986)](https://doi.org/10.2469/faj.v42.n4.39).

By default, `is_exclude_interaction_term=True` adds interaction to selection.
Set it to False to return interaction separately.

For zero group weight, the corresponding group return is defined as zero.
Interaction is implemented as the residual of group active contribution less
allocation and selection. This preserves P&L from off-benchmark holdings,
cost-only entries and zero-net-weight groups; for such groups the split is a
convention rather than an identifiable within-group return. In particular,
an absent benchmark group has zero allocation and its active contribution goes
to interaction, or selection when interaction is merged.

### Multiple periods: Frongello linking

Let $a_{g,t}$ be any raw allocation, selection or interaction effect. Define strategy
wealth $P_t = \prod_{s=1}^{t}(1+r_{p,s})$, with $P_0 = 1$, and initialise
$F_{g,0} = 0$. QIS computes the cumulative linked effect by

$$
F_{g,t}=(1+r_{b,t})F_{g,t-1}+P_{t-1}a_{g,t}.
$$

The returned adjusted increment is $F_{g,t} - F_{g,t-1}$. Consequently, ordinary
`cumsum()` of those adjusted increments yields cumulative attribution. Summing over
all groups and effect types $e\in\{A,S,I\}$ gives

$$
\sum_g\sum_{e\in\{A,S,I\}} F^{(e)}_{g,t}
=\prod_{s=1}^{t}(1+r_{p,s})-\prod_{s=1}^{t}(1+r_{b,s}).
$$

This is the difference of two compounded total returns, **not** the relative
wealth ratio $P_t/B_t - 1$. The calculation uses no later observations: extending
the input history does not revise earlier linked effects. Returns at or below
-100% are rejected in linked mode.

The linking method is described by
[Frongello (2002)](https://frongello.com/support/Works/JPMSpring2002.pdf).
The [PortfolioAttribution reference implementation](https://github.com/R-Finance/PortfolioAttribution/blob/master/R/Frongello.R)
provides the recurrence used here.
QIS implements the recurrence through vectorised cumulative products and sums;
tests verify it against a separate recursive implementation.

Linking defaults to `is_linked=True`. Set `is_linked=False` for corrected,
unadjusted arithmetic effects. Their sum answers a different question from
compounded outperformance. For example, +10% in two periods against a flat
benchmark is a 20-point arithmetic sum but a 21-point compounded difference.
Do not compound individual attribution effects with product(1 + effect).

## Worked example

A sector returns 10% in both portfolios, with strategy weight 60% and benchmark
weight 40%; the remainder is zero-return cash. Allocation is
$(0.60 - 0.40) \times 0.10 = 0.02$, or **2 percentage points**, with zero selection
and interaction. Using the benchmark's weighted contribution (4%) as its sector
return incorrectly produces 0.8 points of allocation. A residual interaction
calculation can still force the total to 2 points, so total reconciliation alone
cannot detect that bug.

The complete offline example below checks both the native-period calculation and
its aggregation to monthly and quarterly reports.

### Why the factsheet shows positive selection

In Elkamhi and Lee’s one-period example, the strategy earned **13.00%** and its
benchmark **11.60%**. Extra weight in equities helped the strategy. Within-class
selection at benchmark weights cost 35 basis points (bp), driven by the bond
portfolio earning 6% against its benchmark’s 8%. The strategy held only 25%
in bonds against the benchmark’s 45%. That underweight reduced the effect of the
bond shortfall and contributed **+40 bp** of interaction. [Chapter 11, Table 11.3](https://doi.org/10.1007/978-3-032-36706-8_11).

| Asset class | Allocation (bp) | Selection (bp) | Interaction (bp) | Factsheet selection incl. interaction (bp) | Active return (bp) |
|---|---:|---:|---:|---:|---:|
| Equities | +225 | +50 | +15 | +65 | +290 |
| Bonds | −160 | −90 | +40 | −50 | −210 |
| Commodities | +50 | +5 | +5 | +10 | +60 |
| **Total** | **+115** | **−35** | **+60** | **+25** | **+140** |

The strategy–benchmark factsheet assigns all interaction to selection. Its two
effects therefore read **+115 bp allocation and +25 bp selection**, which add
to the same 140 bp active return. To reproduce the book’s three columns, supply
each portfolio’s weighted simple-return contributions and opening weights.

```python
import numpy as np
import pandas as pd
import qis

groups = ['Equities', 'Bonds', 'Commodities']
date = [pd.Timestamp('2024-12-31')]  # illustrative period-end label
strategy_w = pd.DataFrame([[0.65, 0.25, 0.10]], index=date, columns=groups)
benchmark_w = pd.DataFrame([[0.50, 0.45, 0.05]], index=date, columns=groups)
strategy_pnl = strategy_w * [0.16, 0.06, 0.11]
benchmark_pnl = benchmark_w * [0.15, 0.08, 0.10]
np.testing.assert_allclose([strategy_pnl.sum(axis=1).iat[0],
                            benchmark_pnl.sum(axis=1).iat[0]], [0.13, 0.116])

inputs = dict(strategy_pnl=strategy_pnl, benchmark_pnl=benchmark_pnl,
              strategy_weights=strategy_w, benchmark_weights=benchmark_w,
              group_data=pd.Series(groups, index=groups))
split, *_ = qis.compute_brinson_attribution_table(
    **inputs, is_linked=False, is_exclude_interaction_term=False)
merged, *_ = qis.compute_brinson_attribution_table(**inputs)
rows = groups + ['Total Sum']
cols = ['Asset\nAllocation', 'Instrument\nSelection', 'Interaction', 'Total\nActive']
np.testing.assert_allclose(10_000 * split.loc[rows, cols], [
    [225, 50, 15, 290], [-160, -90, 40, -210],
    [50, 5, 5, 60], [115, -35, 60, 140],
])
np.testing.assert_allclose(10_000 * merged.loc[rows, 'Instrument\nSelection'],
                           [65, -50, 10, 25])
np.testing.assert_allclose(merged.loc[rows, 'Total\nActive'], split.loc[rows, 'Total\nActive'])
```

In `qis.factsheet(kind='strategy_benchmark', ...)`, `brinson_time_period`
sets the NAV baseline and end date for this page. Pass `var_format='{:.2%}'`
to display each basis point. With one return, the point markers show the
period-end effects. The bars show opening strategy weight minus opening benchmark weight.
A class held by the strategy alone has a positive bar, and one held by the benchmark
alone has a negative bar for the long-only portfolios in this example. Regime shading
is omitted for a single interval. The gross trading-cost basis matches the zero-cost illustration. For longer windows the report links the
native-period effects before displaying them. For a separate example of the
risk of holding different securities from the benchmark, see
[large caps against a small-cap benchmark](tracking_error_and_risk.md#large-caps-against-a-small-cap-benchmark).

## Implementation in qis

### Portfolio wrapper, reporting periods and costs

`MultiPortfolioData.compute_brinson_attribution` uses the following workflow:

1. Select shared NAV observations inside `time_period`. The first observation is
   the NAV baseline. Attribute returns strictly after it through the last shared NAV.
2. Read full-history stored instrument P&L and matching prior realised weights.
   Clip after constructing the lag, preserving the first return after the baseline.
   Interior native return dates must match across the two portfolios.
3. Calculate and link at the native observation frequency.
4. Aggregate adjusted increments to `freq` for display; None retains native dates.

A monthly report of a daily backtest therefore includes every within-month trade.
Changing display frequency to quarterly does not change total attribution or
average weights. Reset the report window and recompute to establish a new zero
baseline; slicing an already linked curve does not restart its accrual.

The wrapper retains **gross instrument P&L by default**. With `is_net=True`,
it deducts each realised instrument trading cost divided by preceding NAV once,
before decomposition and linking. Costs then enter the group returns and
selection/interaction; they are not duplicated as another allocation effect.

Management fees, funding and other cash flows absent from `instrument_pnl` are
not assigned to asset classes. Therefore NAV reconciliation requires those
separate flows to be zero or already included in the supplied instrument P&L.
Do not label gross results as net or promise all-fee NAV reconciliation merely
because `is_net=True`; that option concerns realised trading costs only.
Opening costs already reflected in the first NAV are part of the baseline.

`PortfolioData.get_brinson_inputs(freq=...)` can also aggregate a single portfolio's
contributions geometrically within each bin. Its corresponding averaged weights
are effective exposures, not a claim that weights were constant throughout that bin.
For exact native-date BHB allocation use the standard wrapper, or obtain
`freq=None` inputs, decompose/link, then aggregate the returned increments.

### Returned tables and charts

The five returned DataFrames keep the established tuple order:

| Position | Contents |
| --- | --- |
| 0 | Group summary, followed by Total Sum |
| 1 | Aggregate allocation/selection increments; interaction if requested |
| 2 | Group allocation increments and Total Sum column |
| 3 | Group selection increments and Total Sum column |
| 4 | Group interaction increments and Total Sum column; zeros when merged |

Summary weights are arithmetic means of prior weights over native observations.
In linked mode, each portfolio's `Return Total` column contains instrument/group
contributions multiplied by that portfolio's own preceding cumulative wealth.
These columns sum to each portfolio's compounded return. Their per-group
difference need not equal the Frongello-linked group active effect: portfolio
contribution accumulation and benchmark-relative linking use different factors.
Their **overall totals** do reconcile.

Arithmetic mode labels those columns `Return Sum`. The effect columns always
sum to `Total\nActive`. Existing QIS Brinson plotters apply `cumsum()` to the
returned increments; they must not run linking a second time.

### Migration in 5.30.0

- The existing `qis.compute_brinson_attribution_table` now contains the corrected
  BHB calculation and defaults to linked results. Allocation/selection values
  change because the earlier implementation applied weights to contributions again.
- Default summary headers change from Return Sum to Return Total. For explicitly
  arithmetic reports, pass `is_linked=False`; this retains the sum headers but
  still uses corrected sector formulas.
- The old import through `qis.portfolio.reports.brinson_attribution` remains valid
  and references the same canonical function.
- The temporary local 5.29 entry point
  `qis.portfolio.attribution.brinson.compute_brinson_attribution` is removed.
  Replace it with `qis.compute_brinson_attribution_table`. There is one formula body.
- The wrapper now uses prior weights, stored P&L and native dates. Its historical
  results can change beyond the low-level formula/linking corrections because
  month-end holdings no longer approximate within-month trades.

For a complete executable example, run
`python -m examples.portfolios.brinson_attribution` from a source checkout.
It uses `qis.datasets.synthetic`, has no data/network dependency, prints and
checks the reconciliation, and exports PDF/PNG/CSV files with
`run_local(local=Locals.REPORT)`. Output uses YAML `OUTPUT_PATH` or an explicit
`output_path` argument; see the [example path configuration](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/README.md#input-and-output-directories).

### Complete offline example

The [runnable offline example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/portfolios/brinson_attribution.py)
constructs synthetic strategy and benchmark histories and checks attribution
against their compounded NAV difference at native, monthly and quarterly
frequencies.

```{literalinclude} ../examples/portfolios/brinson_attribution.py
:language: python
```

The [calculation tests](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/attribution/tests/brinson_test.py)
are the numerical contract; the example is the reader-facing reproduction path.

## Interpretation and limitations

- Attribution describes realised performance relative to the chosen benchmark and
  grouping. Changing either changes the interpretation of the effects.
- Zero group exposures require the residual convention described above. Their
  allocation/selection split cannot identify an otherwise undefined sector return.
- Gross and trading-cost-adjusted results reconcile only to NAVs with the same
  cash-flow coverage. `is_net=True` does not add missing management or funding fees.
- Multi-period effects depend on the linking method and report baseline. State
  linked versus arithmetic mode when comparing reports.
- A correct aggregate active return is necessary but insufficient: sector returns,
  lagged weights and the effect split also need independent checks.

## See also

- [Portfolio backtesting](portfolio_backtesting.md) for realised holdings and timing.
- [Turnover conventions](turnover_conventions.md) for traded volume and cost conventions.
- [Model-layer attribution](model_layer_attribution.md) for strategy-layer comparisons.
- [Factsheets and reporting](factsheets_and_reporting.md) for report entry points.

## References

1. Brinson, G. P., Hood, L. R., and Beebower, G. L. (1986). Determinants of Portfolio Performance. *Financial Analysts Journal*, 42(4), 39–44. [DOI: 10.2469/faj.v42.n4.39](https://doi.org/10.2469/faj.v42.n4.39).
2. Frongello, A. S. B. (2002). Linking Single Period Attribution Results. *Journal of Performance Measurement*, 6(3), 10–22. [PDF](https://frongello.com/support/Works/JPMSpring2002.pdf).
3. R-Finance contributors. PortfolioAttribution. Software. [Frongello linking implementation](https://github.com/R-Finance/PortfolioAttribution/blob/master/R/Frongello.R). Supplemental implementation reference.
4. Sepp, A. qis: Performance analytics, portfolio backtesting, risk analysis, and factsheet reporting in Python. [Software citation metadata](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).
5. Elkamhi, R., and Lee, J. S. H. (2027). Active Risk Management. In *Total Portfolio Management*, Chapter 11. Springer. [DOI: 10.1007/978-3-032-36706-8_11](https://doi.org/10.1007/978-3-032-36706-8_11).
