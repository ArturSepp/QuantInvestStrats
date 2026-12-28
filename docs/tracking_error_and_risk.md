---
myst:
  html_meta:
    description: >-
      Define ex-ante and realised tracking error, information ratio, and additive Euler risk
      contributions, with explicit units, timing, and offline qis examples.
---

# Tracking error and benchmark-relative risk

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-15](https://github.com/ArturSepp/QuantInvestStrats/commit/b04f87a11327bf814cc38ea46934c5b993ad4ef8)*

Implemented in [qis — Quantitative Investment Strategies](https://github.com/ArturSepp/QuantInvestStrats).
Software citation: [CITATION.cff](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).

Tracking error is the variability of portfolio returns relative to a benchmark. Ex-ante tracking
error evaluates current active weights under a covariance estimate; ex-post tracking error
measures realised return differences. Both may be annualised percentages, but they describe
different objects and need not agree.

<a id="choose-the-object-that-matches-the-question"></a>

## Overview

| Question | qis entry point | Required input | Output |
|---|---|---|---|
| What active risk do these weights carry? | `RiskModel` | Dated covariance matrices and portfolio/benchmark weights | Risk in the covariance's square-root units |
| How has realised active-return risk evolved? | `compute_ewma_realised_tracking_error` | Portfolio and benchmark NAVs | Annualised EWMA tracking-error Series |
| What were whole-sample tracking error and information ratio? | `compute_te_ir_errors` | Periodic return-difference DataFrame | TE and IR Series |
| What was tracking error on the benchmark regression sample? | `compute_ra_perf_table_with_benchmark` | Asset and benchmark price levels | `PerfStat.EX_POST_TRE` in the benchmark RA table |
| How do several sets of strategies compare? | `compute_info_ratio_table` | Mapping of labels to return-difference DataFrames | TE and IR DataFrames |

Active-risk analysis follows the benchmark-relative mean/variance setting discussed by
[Roll (1992)](https://www.anderson.ucla.edu/documents/areas/fac/finance/1992-2.pdf).
A low tracking error means that relative returns vary little; it does not establish a high
absolute return or low total portfolio volatility.

## Inputs, notation, and assumptions

| Convention | This article |
|---|---|
| Return basis | Simple or log returns via `is_log_returns`; the difference is formed before estimation |
| Sampling grid | `freq` of the ex-post estimators, default `ME`; covariance dates for ex-ante risk |
| Annualisation | Ex post: $\sqrt{\mathrm{af}}$ from explicit pandas `freq` aliases for EWMA, otherwise from the return index; ex ante: the covariance scale |
| Mean adjustment | Whole-sample TE is demeaned; the EWMA TE is a second moment about zero |
| Timing | Ex-ante weights as of each covariance date; ex-post estimates are descriptive |
| Output units | Decimal TE in the units of the covariance or annualised; dimensionless IR |
| qis default | `compute_ewma_realised_tracking_error(freq='ME', ewma_span=36)` on simple returns |

| Symbol or input | Meaning | Units and alignment |
|---|---|---|
| $w_p,w_b$ | Portfolio and benchmark weights | Decimal capital fractions; asset labels must match the covariance universe |
| $d=w_p-w_b$ | Active weights | May be positive or negative |
| $\Sigma$ | Asset-return covariance | Periodic or annualised fractional covariance; state which |
| $x_t=r_{p,t}-r_{b,t}$ | Realised active return | Difference of returns using the same convention and grid |
| $s(x)$ | Sample standard deviation | `ddof=1`; NaNs omitted per column |
| $\mathrm{af}$ | Periods per year | Native factor for EWMA pandas `freq` aliases; index inference for `freq=None`, QIS-only schedules and whole-sample TE/IR |
| `ewma_span` | EWMA span | Count of sampled return periods, not calendar days |

Supply positive NAVs over an explicitly aligned sample. Choose simple or log returns with
`is_log_returns`; the difference of simple returns and the log of a relative NAV are different
quantities.

A covariance used as a risk forecast must be estimated from information available on that
date. `RiskModel` validates finite, square, symmetric, identically labelled matrices; the caller
remains responsible for the estimate's economic meaning and suitability as a covariance.

## Methodology

### Ex-ante covariance risk

For the active weights and covariance at the same risk date:

$$
\mathrm{TE}_{\mathrm{ex\ ante}}
=\sqrt{d^{\top}\Sigma d}.
$$

`RiskModel` applies no annualisation. An annualised covariance produces annualised tracking
error; a monthly covariance produces monthly tracking error. The canonical estimator
`estimate_rolling_ewma_covar(..., apply_an_factor=True)` supplies annualised covariance.
Its matrices are NaN in the row and column of an asset before that asset's first return.
`RiskModel` accepts such rows and treats the asset as unavailable on that date: when its active
weight is zero it is ignored, when it is nonzero the tracking error is NaN, and its own
benchmark-beta loading is NaN. Any other non-finite entry is rejected.

Covariance labels define the asset universe. Missing in-universe weights become zero.
Material weights outside that universe are rejected in strict mode. Methods accepting dated
weight histories use the last observation at or before each covariance date, with zero weights
before the first observation. They do not interpolate or supply a backtest execution lag.
Single-date methods require an exact covariance-grid date.

### Standalone group risk and additive contributions

`compute_tre_at_date` returns a scalar, or standalone sleeve risks when given `group_data`.
A sleeve's active weights are set to zero outside the group before evaluating the quadratic form.
The resulting group risks do not add to portfolio tracking error because cross-group covariance
is omitted from each standalone calculation.

For positive total tracking error, the Euler contribution of asset $i$ is:

$$
c_i=\frac{d_i(\Sigma d)_i}{\mathrm{TE}},
\qquad
\sum_i c_i=\mathrm{TE}.
$$

`compute_marginal_tre_at_date` returns these contributions in `mcte`. They include the
active-weight multiplier; they are not merely the derivative of TE with respect to a weight.
A negative contribution can represent a reduction in total active risk. At zero TE, qis defines
all contributions as zero. For one covariance matrix outside a `RiskModel`,
`compute_benchmark_portfolio_risk_contributions` returns the same contributions, with both weight
vectors aligned to the covariance labels; see
[Portfolio risk and Euler contributions](risk_contributions.md).

Group rows aggregate asset contributions additively. If the returned table also contains
`Total`, do not add that row to its constituent groups. Optional systematic and residual
contributions reconcile when the supplied factor covariance decomposition is consistent;
qis does not silently repair inconsistent model views.

### Ex-post realised tracking error

For a regularly sampled active-return series, the whole-sample estimators are:

$$
\widehat{\mathrm{TE}}=\sqrt{\mathrm{af}}\,s(x),
\qquad
\widehat{\mathrm{IR}}=\frac{\sqrt{\mathrm{af}}\,\overline{x}}{s(x)}.
$$

TE is in annualised return units; IR is dimensionless. The difference must be formed before
estimating its standard deviation. Subtracting the two standalone volatilities does not recover
tracking error.

`compute_te_ir_errors` omits NaNs column by column. A zero-variance difference has TE zero and
IR missing; an insufficient sample can make both missing. An irregular input index may trigger
the annualisation helper's fallback, so construct the intended regular return grid explicitly.

The **Ex-post TRE** column in benchmark risk-adjusted performance tables reports the whole-sample
measure on the paired regression returns. The table specifies `PerfParams.freq_reg`, which fixes
the annualisation factor even when observations are missing. Each full-history or recent-history
table uses its own window. See the [benchmark regression and variance split](benchmark_relative_performance.md#active-return-tracking-error-and-information-ratio).

`compute_ewma_realised_tracking_error` concatenates the NAVs, removes jointly missing rows,
forward-fills, samples to `freq`, forms the chosen returns, and passes their difference to qis's
EWMA volatility estimator. Annualisation uses `get_annualization_factor(freq)` for an explicit
pandas frequency alias (252 for `B`, 12 for `ME`, 4 for `QE`), so a short sample or newly arriving
dates do not change its risk units. With `freq=None`, the input grid is retained. None and QIS-only
schedules such as `D_8H`, the monthly/quarterly Friday schedules and `SE` retain annualisation
inferred from the surviving return index, including its warning and fallback when inference fails.
The first `ewma_span` estimates are masked for warm-up. Clip both
ends to the intended common sample before calling it: forward-filling a terminated NAV would
otherwise imply a stale investment value.

The EWMA series describes evolving realised variability. It is not the same estimator as
whole-sample sample-standard-deviation TE or covariance-based ex-ante risk.

<a id="independent-identity-checks"></a>

## Worked example

Consider two assets with annualised volatilities 20% and 10%, correlation 0.10, and active
weights $(0.10,-0.10)$. Their covariance matrix is

$$
\Sigma=\begin{pmatrix}0.04&0.002\\0.002&0.01\end{pmatrix}.
$$

Active variance is $0.00046$, so ex-ante TE is approximately **2.1448%**.

Separately, four monthly simple active returns of 1%, −1%, 2%, and 0% have mean 0.5% and
sample variance $1/6000$. Their annualised TE is $\sqrt{0.002}$, approximately **4.4721%**,
and IR is $0.06/\sqrt{0.002}$, approximately **1.3416**. These are fixed arithmetic illustrations,
not forecasts or a comparison of predicted and realised risk for the same portfolio.

```python
from math import isclose, sqrt

import pandas as pd
import qis

assets = ['Asset A', 'Asset B']
date = pd.Timestamp('2024-12-31')
covariance = pd.DataFrame(
    [[0.04, 0.002], [0.002, 0.01]], index=assets, columns=assets
)
risk = qis.RiskModel(covar={date: covariance})
benchmark_weights = pd.Series([0.5, 0.5], index=assets)
portfolio_weights = pd.Series([0.6, 0.4], index=assets)
ex_ante = risk.compute_tre_at_date(
    benchmark_weights=benchmark_weights, portfolio_weights=portfolio_weights, date=date
)
contributions = risk.compute_marginal_tre_at_date(
    benchmark_weights=benchmark_weights, portfolio_weights=portfolio_weights, date=date
)
assert isclose(ex_ante, sqrt(0.00046), abs_tol=1e-12)
assert isclose(contributions['mcte'].sum(), ex_ante, abs_tol=1e-12)
single_matrix = qis.compute_benchmark_portfolio_risk_contributions(
    w_portfolio=portfolio_weights, w_benchmark=benchmark_weights, covar=covariance
)
assert isclose(single_matrix.sum(), ex_ante, abs_tol=1e-12)

return_diffs = pd.DataFrame(
    {'Active return': [0.01, -0.01, 0.02, 0.00]},
    index=pd.date_range('2024-01-31', periods=4, freq='ME'),
)
te, ir = qis.compute_te_ir_errors(return_diffs=return_diffs)
assert isclose(te.iloc[0], sqrt(0.002), abs_tol=1e-12)
assert isclose(ir.iloc[0], 0.06 / sqrt(0.002), abs_tol=1e-12)
```

The Euler sum checks attribution arithmetic. It does not test covariance forecasting accuracy.

### Comparing covariance forecasts on fixed portfolios

Fix portfolio weights at each forecast origin and use the same subsequent return for every
model. Pass a dictionary of opening weight histories to
`qis.forecast_portfolio_variances(model, weights, origins, variance_scale=1/12)` for each
annual covariance model when evaluating monthly returns. The series `origins` maps each
realisation date to its opening date. Projection uses the latest covariance available by
that opening date. Use active weights for a portfolio-minus-benchmark return.

```python
import pandas as pd
import qis

dates = pd.date_range('2020-01-31', periods=4, freq='ME')
returns = pd.DataFrame({'portfolio': [-0.01, 0.01, -0.01, 0.01]}, index=dates)
variances = {name: returns * 0 + vol**2
             for name, vol in [('reference', 0.01), ('half', 0.005), ('double', 0.02)]}
scores = qis.compare_covariance_forecasts(returns, variances, reference_model='reference')
assert round(scores.summary.loc['half', 'delta_qlike'], 2) == 1.61
assert round(scores.summary.loc['double', 'delta_qlike'], 2) == 0.64
```

For realised return $r$ and positive holding-period variance $h$, Barra bias is the
sample standard deviation of $r/\sqrt h$ through time. A bias above one indicates
underforecast volatility. Menchero and Li define $Q=u-\log u$ with $u=r^2/h$.
QLIKE is $\log h+u$. Their paired differences are identical for nonzero returns.
A zero return gives infinite literal $Q$ and finite QLIKE. The example reproduces the
paper's asymmetric penalties for forecasting half and twice the correct volatility.
[Barra USE4, Appendix A](https://dmmn26wgpgtie.cloudfront.net/wp-content/uploads/2011/09/23120404/USE4_Methodology_Notes_August_2011.pdf#page=36)
and [Menchero and Li (2020)](https://joim.com/issue/2020q3/).

The returned `CovarianceForecastComparison.by_portfolio` table reports each portfolio's
bias, native coverage and matched coverage.
`summary` averages paired losses across matched portfolios first and then across dates.
A negative difference favours the candidate. The confidence interval uses Bartlett HAC
on the dated paired differences. Choose lags for the return horizon and dependence.
Absolute QLIKE depends on return units. Paired differences are invariant to a common
rescaling. With a nonzero conditional mean, use innovations around the same ex-ante mean
forecast for every model so that squared returns target conditional variance.
Keep calibration and later validation periods separate when using the scores to select a model.

### Large caps against a small-cap benchmark

A manager moves the entire equity portfolio into large caps while the mandate
benchmark stays in small caps. Large caps have 15% annual volatility, small
caps have 18%, and their correlation is 0.90. The manager has reduced absolute
volatility by 3 percentage points. The active position, long large caps and short
small caps in equal amounts, still has **7.94% annual tracking error**.
[Chapter 11, Eq. 11.17 and Table 11.4](https://doi.org/10.1007/978-3-032-36706-8_11).

```python
from math import isclose, sqrt

import pandas as pd
import qis

assets = ['Large caps', 'Small caps']
sigma_large, sigma_small, correlation = 0.15, 0.18, 0.90
cross_cov = correlation * sigma_large * sigma_small
annual_cov = pd.DataFrame([[sigma_large**2, cross_cov], [cross_cov, sigma_small**2]],
                          index=assets, columns=assets)
as_of = pd.Timestamp('2024-12-31')  # illustrative covariance date
model = qis.RiskModel(covar={as_of: annual_cov})
tracking_error = model.compute_tre_at_date(
    benchmark_weights=pd.Series([0.0, 1.0], index=assets),
    portfolio_weights=pd.Series([1.0, 0.0], index=assets),
    date=as_of,
)
spread_vol = sqrt(sigma_large**2 + sigma_small**2 - 2 * correlation * sigma_large * sigma_small)
assert isclose(tracking_error, spread_vol, rel_tol=0.0, abs_tol=1e-12)
assert f'{tracking_error:.2%}' == '7.94%'
```

This is prospective risk from an annual covariance matrix. The [Brinson factsheet
example](brinson_attribution.md#why-the-factsheet-shows-positive-selection)
explains one realised active return for a separate three-asset-class portfolio.

## Implementation in qis

[RiskModel](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/risk/risk_model.py)
owns ex-ante tracking error, benchmark beta, factor exposures, and marginal risk.
The adjacent [ex-post module](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/portfolio/risk/ex_post_tracking_error.py)
owns realised TE and IR. Use these implementations when extending analytics in qis.

Two complete examples use the frozen synthetic universe offline:

- [Ex-ante example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/portfolios/ex_anti_tracking_error_and_risk.py):
  monthly log-return EWMA covariance, quarterly risk dates, a 36-month span, benchmark beta,
  and standalone/Euler group risk.
- [Ex-post example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/portfolios/ex_post_tracking_error_and_risk.py):
  quarterly rebalanced synthetic portfolios, simple monthly active returns, 36-month EWMA TE,
  whole-sample TE/IR, and EWMA benchmark beta/alpha.

From the repository, run:

```bash
python -m examples.portfolios.ex_anti_tracking_error_and_risk
python -m examples.portfolios.ex_post_tracking_error_and_risk
```

Both examples keep 2014-01-02–2025-12-31 inputs fixed and disable the fixture's reporting quirks
to isolate the calculations. The spelling `ex_anti` in the existing filename is retained for
compatibility. On the maintainer's Windows host, use the external interpreter and C-local
execution setup in [AGENTS.md](https://github.com/ArturSepp/QuantInvestStrats/blob/main/AGENTS.md).

<a id="constraints-and-common-failure-modes"></a>

## Interpretation and limitations

- Ex-ante and ex-post TE can differ because their weights, return basis, covariance estimate,
  sampling period, and estimation method differ. Equal annualisation labels do not make them
  interchangeable.
- A low TE does not imply low absolute portfolio risk or a positive mean active return.
- Covariance and weights must be available at the stated risk date. As-of selection does not
  remove look-ahead already embedded in an input estimate.
- Standalone group TE is non-additive. Use `mcte` for additive attribution and exclude a
  precomputed `Total` row when summing groups.
- Specify the common NAV sample and investigate warm-up or missing values before interpreting
  the last EWMA point or a whole-sample IR.
- The conventional square-root annualisation does not correct for serial dependence or make
  a short sample precise.

## See also

- [Performance and Sharpe conventions](performance_analytics_and_sharpe.md)
- [Exponentially weighted variance and the choice of mean](ewm_variance_convention.md)
- [Frequency convention](frequency_convention_note.md)
- [Portfolio backtesting](portfolio_backtesting.md)
- {doc}`RiskModel API <api/generated/qis.RiskModel>`
- {doc}`EWMA realised-TE API <api/generated/qis.compute_ewma_realised_tracking_error>`
- {doc}`Whole-sample TE/IR API <api/generated/qis.compute_te_ir_errors>`

Ordinary source links for these APIs are provided in [Implementation in qis](#implementation-in-qis)
for readers using a Markdown viewer without Sphinx roles.

## References

1. Roll, R. (1992). A Mean/Variance Analysis of Tracking Error. *The Journal of Portfolio Management*, 18(4), 13–22. [DOI: 10.3905/jpm.1992.701922](https://doi.org/10.3905/jpm.1992.701922). [Author's copy](https://www.anderson.ucla.edu/documents/areas/fac/finance/1992-2.pdf).
2. Sepp, A. qis: Performance analytics, portfolio backtesting, risk analysis, and factsheet reporting in Python. [Software citation metadata](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).
3. Elkamhi, R., and Lee, J. S. H. (2027). Active Risk Management. In *Total Portfolio Management*, Chapter 11. Springer. [DOI: 10.1007/978-3-032-36706-8_11](https://doi.org/10.1007/978-3-032-36706-8_11).
4. MSCI Barra. (2011). *USE4 Methodology Notes*, Appendix A. [Methodology PDF](https://dmmn26wgpgtie.cloudfront.net/wp-content/uploads/2011/09/23120404/USE4_Methodology_Notes_August_2011.pdf#page=36).
5. Menchero, J., and Li, P. (2020). Correlation Shrinkage: Implications for Risk Forecasting. *Journal of Investment Management*, 18(3), 92–108. [Publisher issue page](https://joim.com/issue/2020q3/).
