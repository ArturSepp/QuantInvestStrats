---
myst:
  html_meta:
    description: >-
      How centring and observed weights change exponentially weighted risk estimates,
      with proofs and numerical comparisons for short histories, late starters and regressions.
---

# Exponentially weighted variance and the choice of mean

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [qis — Quantitative Investment Strategies](https://github.com/ArturSepp/QuantInvestStrats).
Software citation: [CITATION.cff](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).

After twelve weekly returns, the same asset in the synthetic universe has annualised
volatility of **11.49%** under the former rolling estimator and **19.05%** under the
current one. Both use a span of 52 weeks. The difference comes from how much weight
the estimator gives to a history that has only just begun.

## Overview

From qis 6.6.0 the demeaned exponentially weighted (EW) variance centres every observation
on the mean **at the reporting date**. It counts only the weight that the series has
accumulated, then deducts the weight consumed by estimating the mean. This gives the
default unbiased variance of `pandas.Series.ewm(span=N).var()` even when rows are missing.

| Estimator | Deviation used | Long-run variance level | At the start |
|---|---|---|---|
| Contemporaneous mean | $x_s-m_s$ | $(N-1)^2/[N(N+1)]$ | Depends on the seeds |
| Scaled forecast error | $(x_s-m_{s-1})\sqrt{N/(N+1)}$ | 1 | About $1-\lambda^K$ after $K$ returns |
| Reporting-date mean | $x_s-m_t$ for all $s\le t$ | 1 | Expected level one from the second return |

Levels are relative to the population variance for independent, zero-mean observations.
The first convention was used by the rolling estimator before 5.31.0 and by the
demeaned scalar volatility path through 6.5.0. The rolling estimator used the second
from 5.31.0 through 6.5.0. The third applies to reported EW risk, including covariance,
volatility and residual variance. A fitted beta, a correlation or a centred return
series keeps its original definition.

## Inputs, notation, and assumptions

| Convention | This article |
|---|---|
| Return basis | Weekly log returns in decimals, with no cash deduction or trading costs |
| Sampling grid | Wednesday observations, sampled at quarter ends for portfolio risk |
| Annualisation | Multiply weekly covariance by $\mathrm{af}=52$ and weekly volatility by $\sqrt{\mathrm{af}}$ |
| Mean adjustment | One weighted mean per column at the estimation date |
| Timing | Only rows through $t$ enter the estimate at $t$. It is available for the next holding period. |
| Output units | Squared returns for variance and covariance, annual percentages for volatility, ratios for comparisons |
| qis default | `estimate_rolling_ewma_covar` uses `demean=True` and span 52. The covariance kernels and `compute_ewm_vol` default to `MeanAdjType.NONE`. |

| Symbol | Meaning |
|---|---|
| $x_{js}$, $O_j$ | Observation of asset $j$ on row $s$ and the set of its observed rows through $t$ |
| $N$, $\lambda$ | Span in rows and decay $\lambda=1-2/(N+1)$ for $N>1$ |
| $w_s$ | Estimation weight $\lambda^{t-s}$ |
| $W_j$, $Q_j$ | $\sum_{s\in O_j}w_s$ and $\sum_{s\in O_j}w_s^2$ |
| $n_j$ | Kish effective sample size $W_j^2/Q_j$ in observations |
| $m_j$ | Reporting-date mean $\sum_{s\in O_j}w_s x_{js}/W_j$ |
| $h$ | Weight consumed by a fitted mean or regression |

We condition on the observation calendar. The variance proof assumes that on this
calendar the rows are uncorrelated with a common mean and covariance. Time passes
through a missing row, so earlier weights decay even when the row adds no observation.
With an uninterrupted history, $W_t$ tends to $1/(1-\lambda)$, $Q_t$ to
$1/(1-\lambda^2)$ and the effective sample size to $N$.

## Methodology

### Centring at the reporting date

**Definition.** On the rows where both columns are available form the cross-product

$$
G_{ij}=\sum_{s\in O_i\cap O_j} w_s (x_{is}-m_i)(x_{js}-m_j).
$$

Write $b_j=W_j-Q_j/W_j$. The covariance estimate is

$$
\hat\Sigma_{ij}=\frac{G_{ij}}{\sqrt{b_i b_j}},\qquad
\hat\sigma_j^2=\frac{G_{jj}}{W_j}\frac{n_j}{n_j-1}.
$$

A column needs two observations. On a long complete history the multiplier in the
variance tends to $N/(N-1)$, the usual Bessel correction with the span as sample size.

**Proposition.** The variance is unbiased at every estimable date, including the first
date with two observations. Two columns observed on the same rows also have unbiased
covariance.

**Proof.** Suppress the column index. Expanding around the population mean gives

$$
\sum_s w_s(x_s-m)^2=\sum_s w_s(x_s-\mu)^2-W(m-\mu)^2.
$$

The first term has expectation $W\sigma^2$. Uncorrelated rows imply
$\mathbb{E}(m-\mu)^2=\sigma^2 Q/W^2$. Subtraction gives
$\mathbb{E}G_{jj}=\sigma^2(W-Q/W)$. Apply the same expansion to a cross-product
on a shared calendar to obtain $\Sigma_{ij}(W-Q/W)$. $\square$

### Updating the estimate

On a common complete grid, let $S_t$ be the weighted central second moment before
the divisor correction. Start with $W_0=Q_0=0$ and zero placeholders for $m_0,S_0$.
There is no observation at time zero. With $d_t=x_t-m_{t-1}$, the updates are

$$
W_t=\lambda W_{t-1}+1,\qquad Q_t=\lambda^2 Q_{t-1}+1,\qquad
m_t=m_{t-1}+d_t/W_t,
$$

$$
S_t=\left(1-\frac{1}{W_t}\right)
\left(S_{t-1}+\frac{d_t d_t^{\top}}{W_t}\right),\qquad
\hat\Sigma_t=\frac{S_t}{1-Q_t/W_t^2}.
$$

On a ragged grid the equivalent pair sums over the intersection are
$A_{ij}=\sum w_s x_{is}x_{js}$, $B_{ij}=\sum w_s x_{is}$ and $C_{ij}=\sum w_s$.
Then $G_{ij}=A_{ij}-m_jB_{ij}-m_iB_{ji}+m_im_jC_{ij}$.
The means still use each column's full observed history.

### Why the contemporaneous estimate stays low

For the seeded recursion $m_t=\lambda m_{t-1}+(1-\lambda)x_t$,
the [EW estimators chapter](ewm_estimators.md) derives
$x_t-m_t=\lambda(x_t-m_{t-1})$. The new observation has already pulled the
mean towards itself before the deviation is squared.

**Identity.** On a complete grid after initial conditions have decayed, the
EW second moment $v_t$ of contemporaneous deviations is a fixed fraction of
the reporting-date estimate on each path. That fraction is

$$
k(N)=\frac{2\lambda^2}{1+\lambda}=\frac{(N-1)^2}{N(N+1)}
\approx 1-\frac{3}{N}.
$$

**Proof.** In the limit $1/W_t=1-\lambda$. The scalar update above becomes
$S_t=\lambda S_{t-1}+\lambda(1-\lambda)d_t^2$. The contemporaneous update is
$v_t=\lambda v_{t-1}+\lambda^2(1-\lambda)d_t^2$. Thus $v_t=\lambda S_t$ in the
limit. Since $\hat\sigma_t^2=S_t N/(N-1)$, the ratio is
$\lambda(N-1)/N=k(N)$. $\square$

> **Insight.** The leading shortfall is about three observations in units of the span.
> Dividing by $k(N)$ repairs the long-run level. At inception the actual weight
> sums still matter.

### Why the forecast error starts low

The earlier rolling calculation used zero initial mean and covariance. It updated
covariance with the outer product of $d_t$ times $N/(N+1)$. Since
$\lambda N/(N-1)=N/(N+1)$, the recursion agrees with the corrected update
in the long run on a complete grid.

**Proposition.** For independent returns with mean zero and variance $\sigma^2$,
the expected forecast-error variance after $K$ observations is

$$
\mathbb E\,v_K^{\mathrm{forecast}}
=\sigma^2(1-\lambda^K)\left(1-\frac{1-\lambda}{2}\lambda^{K-1}\right).
$$

**Proof.** The mean through row $s-1$ has variance
$\sigma^2(1-\lambda)(1-\lambda^{2(s-1)})/(1+\lambda)$.
Add $\sigma^2$ to obtain $\mathbb E d_s^2$. Summing
$(1-\lambda)(1+\lambda)\lambda^{K-s}\mathbb E d_s^2/2$ over $s=1,\ldots,K$
gives the expression by the geometric series formula. $\square$

At span 52 the expected fraction is 0.39 after 13 returns, 0.63 after 26 returns
and 0.86 after 52 returns. Each late starter has its own period of low measured risk.

### Missing observations and ragged panels

On a common calendar the covariance equals `DataFrame.ewm(span=N).cov()` in pandas.
With different calendars pandas instead estimates each pair on its own intersection.
This preserves pairwise unbiasedness under the assumptions above, but the entries
can be incompatible as a covariance matrix.

**Proposition.** The reporting-date covariance on the set of estimable columns
is positive semidefinite for every observation pattern.

**Proof.** Set $Z_{js}=x_{js}-m_j$ on $O_j$ and zero elsewhere.
Then $G=Z\operatorname{diag}(w)Z^{\top}$ is a Gram matrix. With
$D=\operatorname{diag}(b_j^{-1/2})$, the estimate is $DGD$. Every portfolio
quadratic form is a weighted sum of squares. $\square$

A late starter with weight $W_j$ shares fewer rows with a mature series of weight
$W_i$. For nested histories the covariance is roughly $\sqrt{W_j/W_i}$ times the
pairwise estimate when the divisor corrections are small. Correlation is pulled
towards zero while the marginal variance retains its level. The earlier zero-start
calculation also depressed the marginal variance.

### Regression residual variance

For weighted least squares let $X$ be the full-rank design on observed rows, including
the intercept when fitted. Write $\mathbf W=\operatorname{diag}(w)$, $W=\sum_s w_s$,
and let $e$ be the vector of fitted residuals. The weighted hat trace and estimator are

$$
h=\operatorname{tr}\left[(X^{\top}\mathbf W X)^{-1}
X^{\top}\mathbf W^2 X\right],\qquad
\hat\sigma_\varepsilon^2=\frac{\sum_s w_s e_s^2}{W-h}.
$$

**Proposition.** For conditionally mean-zero, uncorrelated errors with common
conditional variance $\sigma^2$, the expected weighted residual sum of squares
given $X$ is $\sigma^2(W-h)$.

**Proof.** Let $P=X(X^{\top}\mathbf W X)^{-1}X^{\top}\mathbf W$.
Since $e=(I-P)\varepsilon$, the expected sum divided by $\sigma^2$ is

$$
\operatorname{tr}[(I-P)^{\top}\mathbf W(I-P)]
=W-2\operatorname{tr}(\mathbf W P)+\operatorname{tr}(P^{\top}\mathbf W P).
$$

Both traces on the right equal $h$ by cyclic permutation and $P^2=P$,
which gives $W-h$. $\square$

A constant alone gives $h=Q/W$. Equal unit weights with $p$ factors and an
intercept give $h=p+1$. If regressors are unrelated to the weights,
$h\approx(p+1)Q/W$ and the correction is about $n/(n-p-1)$ in effective
observations. The exact trace uses the realised design. A nonpositive residual
divisor leaves the estimate undefined.

To retain supplied slopes, subtract the weighted mean of the raw residuals
$y-X\beta$ when fitting an intercept. Relative to least squares on the same
design, alternative slopes can only increase the weighted sum of squares.
Holding the divisor fixed therefore gives a conservative comparison.

### Use in a factor covariance

In $B F B^\top + D$, use the same centred convention for the factor covariance
$F$ and each residual variance in $D$. For each asset, keep the original rows
where the response and all active factors are observed. For a demeaned fit,
subtract the weighted mean of the fitted errors at the cutoff and divide their
weighted sum of squares by $W-Q/W$, using the weights on those rows. With no
intercept, use the uncentred errors and divide by $W$. Deduct nothing for fitted
slopes because $B F B^\top$ already includes the noise absorbed by the fit.
Reserve the weighted hat trace and effective degrees of freedom for estimating
the error variance used in standard errors and GLS weights.

### What keeps its previous definition

- Betas, correlations, autocorrelations and unsmoothing coefficients retain their
  original second moments. Common scaling cancels in a ratio on a shared grid.
- `compute_roll_mean` supplies a mean and `compute_rolling_mean_adj` supplies
  deviations. Their outputs remain available for reproducing historical scales.
- With `MeanAdjType.NONE`, $h=0$. The zero-seeded covariance of raw inputs
  still carries the initial factor $1-\lambda^K$ after $K$ complete rows.

## Worked example

The four tables are generated by the
[registered table producers](https://github.com/ArturSepp/QuantInvestStrats/blob/main/tools/docs_analytics/ewm_variance.py)
for qis 6.6.0. All simulations use NumPy's default random generator.

### How large is the permanent difference?

**Table 1.** `ewm_variance.long_run` compares the limiting variance levels.
The volatility column is the change from the reference scale to the historical
contemporaneous scale, $\sqrt{k(N)}-1$.

| Span | Contemporaneous $k(N)$ | Volatility effect | Forecast error | Reference |
|---|---|---|---|---|
| 12 | 0.776 | −11.9% | 1 | 1 |
| 36 | 0.920 | −4.1% | 1 | 1 |
| 52 | 0.944 | −2.9% | 1 | 1 |
| 260 | 0.989 | −0.6% | 1 | 1 |

Moving in the other direction multiplies variance by $1/k(N)$ and raises
volatility by $1/\sqrt{k(N)}-1$. The multiplier and percentage increase are
1.289 and 13.5% at span 12, 1.087 and 4.3% at span 36, and 1.060 and 2.9% at span 52.
A common covariance multiplier scales tracking error and absolute risk contributions
in the same way as volatility. Percentage contributions are unchanged.

### How long does the initial shortfall last?

**Table 2.** `ewm_variance.start` averages estimated variance divided by true
variance across 2,000 independent Gaussian series at span 52. Seed 12 generates
400 weekly returns per series with mean zero and standard deviation 0.02.
The contemporaneous mean starts at the first return. The forecast mean starts at zero.

| Weekly returns | Contemporaneous | Forecast error | Reference |
|---|---|---|---|
| 4 | 0.187 | 0.136 | 0.969 |
| 13 | 0.564 | 0.390 | 1.004 |
| 26 | 0.795 | 0.627 | 0.999 |
| 52 | 0.925 | 0.868 | 1.006 |
| 104 | 0.942 | 0.981 | 0.999 |
| 208 | 0.940 | 0.996 | 0.996 |

The forecast-error column closes the gap as observations accumulate. The
contemporaneous column settles below one. These are simulation averages,
so a value just above one is consistent with the expectation in the proof.

### What happens when one asset starts late?

**Table 3.** `ewm_variance.late_starter` compares annualised volatility from
`estimate_rolling_ewma_covar` with its historical forecast-error calculation.
In the frozen synthetic universe, `SEQ_EM` starts on 2010-04-14 and its
full-sample volatility is 22.9%. Each portfolio gives equal weight to all assets
with estimable variance under both rules on that date.

| Rebalance | Returns | Asset, forecast | Asset, reference | Portfolio, forecast | Portfolio, reference |
|---|---|---|---|---|---|
| 2010-06-30 | 12 | 11.49% | 19.05% | 5.89% | 6.32% |
| 2010-10-06 | 26 | 17.48% | 22.20% | 8.04% | 8.41% |
| 2011-04-06 | 52 | 23.29% | 25.12% | 8.67% | 8.83% |
| 2012-04-04 | 104 | 20.90% | 21.10% | 7.21% | 7.22% |
| 2025-12-31 | 821 | 28.65% | 28.65% | 7.55% | 7.55% |

> **Pitfall.** The early portfolio difference is much smaller than the difference
> for the new asset. A portfolio-level check alone can miss a large error in a
> position limit based on that asset's volatility.

### How much risk is absorbed by fitting slopes?

**Table 4.** `ewm_variance.regression` uses 8,000 simulations per design with seed 77,
independent standard Gaussian factors and unit Gaussian error variance. The intercept
is 0.2 and each loading is 0.4. The first estimate fits slopes to deviations from
each row's running EW mean and divides the weighted residual sum by $W$. The second
uses the same slopes on the original observations, refits a weighted intercept and
divides by $W-h$.

| Span | Factors | Rows | Mean square | Adjusted |
|---|---|---|---|---|
| 36 | 2 | 360 | 0.867 | 0.997 |
| 36 | 4 | 360 | 0.819 | 0.998 |
| 12 | 2 | 160 | 0.654 | 1.002 |
| 12 | 4 | 160 | 0.546 | 1.001 |
| 36 | 3 | 24 | 0.709 | 0.999 |
| 12 | 3 | 12 | 0.451 | 0.998 |

The shorter the history and the more factors fitted, the more consequential the
divisor can be. Since the adjusted column is close to unit variance, the
increase factor here is approximately the reciprocal of the mean-square column.

## Implementation in qis

Use the qis 6.6.0 source for the EWMA covariance keyword. The following calls
take raw observations with time down the rows. Specify `span` by name because
the second positional argument of `compute_ewm_covar` is a second data array.

| Output | Entry point | Choice |
|---|---|---|
| Final covariance | `qis.compute_ewm_covar` | `mean_adj_type=qis.MeanAdjType.EWMA` |
| Covariance through each date | `qis.compute_ewm_covar_tensor` | Same keyword, with the original panel |
| Annualised volatility | `qis.compute_ewm_vol` | EWMA with `annualize=True` and `annualization_factor=52` on weekly data |
| Annualised covariance on rebalancing dates | `qis.estimate_rolling_ewma_covar` | Supply prices and `demean=True` |
| Raw second moment | Covariance kernels | `mean_adj_type=qis.MeanAdjType.NONE` |
| Earlier contemporaneous calculation | `qis.compute_rolling_mean_adj` then a raw second moment | Match the original seeds and missing-data policy |

Compare the last weekly covariance matrix with pandas on a complete panel.

```python
import numpy as np
import pandas as pd
import qis

rng = np.random.default_rng(1)
returns = pd.DataFrame(rng.normal(0.001, 0.02, (300, 3)), columns=["A", "B", "C"])
covar = qis.compute_ewm_covar(
    a=returns.to_numpy(), span=52, mean_adj_type=qis.MeanAdjType.EWMA
)
reference = returns.ewm(span=52).cov().loc[returns.index[-1]].to_numpy()
np.testing.assert_allclose(covar, reference, rtol=0, atol=1e-12)
```

## Interpretation and limitations

The [supplementary calculations](https://github.com/ArturSepp/QuantInvestStrats/blob/main/tools/docs_analytics/ewm_variance.py)
in `limitations` quantify four qualifications to the unbiasedness result.

- **Volatility.** The square root is concave. Integrating the Gaussian quadratic
  form gives mean volatility relative to true volatility of 0.980 at span 12,
  0.993 at span 36 and 0.995 at span 52 in the long run.
- **Serial correlation.** For a stationary first-order autoregression with
  coefficient $\rho$, the long-run variance level is
  $1-2\lambda\rho/[(N-1)(1-\lambda\rho)]$ by summing the weighted lag covariances.
  For $\rho=0.3$ the estimate averages 0.94 of unconditional variance at span 12.
- **Sampling uncertainty.** The effective-sample approximation to the Gaussian
  relative standard error is $\sqrt{2/(n-1)}$, about 24% at span 36 and
  43% at span 12. Two observations suffice for an estimate but give little precision.
- **Ragged histories.** Pairwise deletion produced a negative eigenvalue in
  26 of 1,000 panels of eight Gaussian series with correlation 0.6 at span 52.
  The simulation used seed 12 and 400 observations, with the last two series
  restricted to the final 52 and 26 observations. The congruence construction
  avoids this failure, at the cost of weaker early correlations.

For a lasso fit, the number of active slopes estimates the degrees of freedom
under the conditions of Zou, Hastie and Tibshirani (2007). An active-set least-squares
trace is a reference for penalised fits. Sign constraints or priors can reduce the
effective freedom further. The fixed-design proof does not establish exact
unbiasedness after selection. The convention removes a known downward bias in
variance and adds no separate safety margin.

## See also

- [Exponentially weighted estimators](ewm_estimators.md) derives the mean updates and seed policies.
- [Covariance, correlation and PCA](covariance_correlation_pca.md) applies the rolling estimator.
- [Centred EW variance in a factor covariance](https://github.com/ArturSepp/factorlasso/blob/main/docs/centred_ew_variance_in_factor_covariance.md) shows how fitted loadings affect the split between systematic and residual variance.
- [Tracking error and risk](tracking_error_and_risk.md) connects covariance to portfolio risk.
- [Bibliography](bibliography.md)

## References

1. Kish, L. (1965). *Survey Sampling*. Wiley.
2. The pandas development team. *Windowing operations*. [Exponentially weighted window](https://pandas.pydata.org/docs/user_guide/window.html#exponentially-weighted-window).
3. Zou, H., Hastie, T., and Tibshirani, R. (2007). On the “degrees of freedom” of the lasso. *The Annals of Statistics*, 35(5), 2173–2192.
4. Sepp, A. qis: Performance analytics, portfolio backtesting, risk analysis, and factsheet reporting in Python. [Software citation metadata](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).
