---
myst:
  html_meta:
    description: How to read the statistics, units, confidence intervals and coverage in signal validation and predictability reports.
---

# Signal report statistics

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [qis — Quantitative Investment Strategies](https://github.com/ArturSepp/QuantInvestStrats).
Software citation: [CITATION.cff](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).

An information coefficient (IC) measures the correlation of a score with a future outcome.
A **cross-sectional IC** compares assets on one
formation date. A **time-series IC** compares dates for one asset. A pooled slope uses individual
asset-date pairs. A rolling class history contributes one class median per realisation date.
These four summaries can have different signs on the same observations.

## Dated signal payoff

The qis interface uses the name payoff for the [signal portfolio return](#signal-portfolio-return) of the
next section: the option `payoffs=True`, the `payoff*` columns and `plot_dated_payoff_table`. Reports written
by qis 6.3.0 to 6.3.2 print the name on their pages and link to this section.

## Signal portfolio return

The signal portfolio return on a date is the return of the portfolio that holds each matched
asset in proportion to its formation score. Each asset's weight is its score divided by the
number of matched assets. The return is therefore the equal-weight mean of formation score
times forward target across those assets. The timing leg is the mean score times the mean
target. Subtract the timing leg from the signal portfolio return to obtain the selection leg,
the cross-sectional covariance with divisor equal to the matched asset count.
Both legs retain the target units for a unit score.
Decimal-return exhibits can express them in basis points. Risk-scaled targets use risk units.

Standardise each asset's score by its own expanding mean and population standard deviation
through formation. The minimum counts finite scores in that asset, horizon and scope.
Flat histories and histories below the minimum give missing scores. For a comparison,
subtract the two standardised scores at formation and compute the signal portfolio return on
common names. A constant cross-section can have a defined signal portfolio return even when
ranks carry no information. With positions fixed at formation, the expected signal portfolio
return is zero if the target has conditional mean zero given formation information and the
sampling mask preserves that null. A raw return premium can contribute to the timing leg.

Average the dated differences with the declared date weights. The selected date count and
Kish effective count use the dates with a finite signal portfolio return, including dates
with undefined rank IC. Read the two-sided Bartlett HAC interval, p-value and the specified
Holm family alongside coverage. In the zero-skill
simulation of exogenous versus 12-month momentum on staggered raw monthly panels, the
test of the signal portfolio return using standardised scores rejected in 5.0% of 500 panels
two-sided and 6.0% one-sided.
These finite-sample rejection rates depend on the simulation design. The worked example
is in the [signal diagnostics handbook](signal_diagnostics.md).

## Cross-sectional rank IC

At each formation date, rank the eligible scores and the subsequent returns across assets.
Spearman IC is the Pearson correlation of those ranks, with average ranks for ties. A positive
value means higher scores tended to precede higher returns. A heatmap cell is a weighted
mean of defined date-level ICs at one horizon. A within-class cell ranks the names again
inside the class. Total ranks the entire eligible population. A constant rank or a cross-section
below the breadth requirement gives an unavailable IC.

Full-history, rolling and exponentially weighted estimates use the policies described in
[Weighting and stability](#weighting-and-stability). An interval or significance marker on
the mean refers to uncertainty across dates. A blank interval can accompany a defined mean.
For the slope and top-minus-bottom quintile return shown beside the equity IC, see
[Cross-sectional slopes and bucket returns](#cross-sectional-slopes-and-bucket-returns).

## Matched return adjustments

The common-sample panel compares targets on the same eligible names and forward window.
Raw can mean log total return in an ETF report or reference-currency log return above cash
in a mandate report. A benchmark-adjusted target subtracts the realised benchmark payoff
times the asset's signed loading fixed at formation. A multifactor residual subtracts the sum
of those payoffs across factors. The ETF example uses SPY and TLT. A strategic asset allocation
(SAA) comparison uses the gross strategic benchmark.

“Change from raw” first subtracts raw IC from adjusted IC **on each matched date**, then
summarises the differences and estimates their pointwise interval. Positive change means
the score ranked the adjusted returns better. On a fund overview, the horizon bars summarise
these dated estimates and the history panel shows the individual realised ICs. For the table
of valid dates, effective dates, breadth, IC-IR and hit rate, see [Weighting and stability](#weighting-and-stability).

## Cross-sectional slopes and bucket returns

Fit the outcome against the score with an intercept across assets on each date.
The single-score slope uses one predictor. A joint slope holds the other included
scores fixed. A bucket return averages outcomes within a score quantile on one
date. The spread subtracts the lowest bucket from the highest. Average these
dated statistics under the displayed weighting policy. Multiplication by 10,000
expresses returns in basis points and slopes in basis points per score point.

## Net rank sleeve

The equity pilot forms an equal-weight portfolio of top-quintile stocks at each decision.
It starts with 100 in cash and holds units between trades. An unquoted holding keeps its
units and reserves capital. A dated cash settlement releases that capital without a fee.
The holdings column counts stocks with nonzero units after trading.

Traded / NAV is the sum of absolute purchase and sale values, excluding cash settlements,
divided by pre-trade NAV at the decision close. Each traded dollar costs 10 basis points,
including the opening purchases. Cost (bp) divides the fees since the previous decision
by the previous closing NAV and multiplies by 10,000. Net return is the change in closing
NAV divided by the previous closing NAV, using 100 as the opening reference. Cash earns
zero and the final mark carries no liquidation charge. The benchmark curve rebases the
gross total-return index to 100 and its return uses the same decision closes.

## Coverage and dated history

One point in the history is the IC for one completed window, plotted at realisation.
Formation membership and scores must have been available before the forward return. A missing
score, incomplete outcome or ineligible instrument reduces the usable sample. A per-asset
coverage table counts matched windows. A class breadth table instead counts matched **assets
per formation** and reports their mean and range. Breadth can include formations below the
minimum cross-section. “Valid dates” counts only dates on which the IC could be computed.
Consequently a small class can have a per-asset time-series fit even if every dated class IC is blank.
In the class table, each target's IC averages dates after re-ranking within that pool.
An asterisk marks a pointwise 95% HAC interval excluding zero and a dagger marks an
unavailable interval. See [Matched return adjustments](#matched-return-adjustments) for the
raw, strategic-benchmark and multifactor columns.

## Weighting and stability

- Full history weights each valid date equally. Rolling uses the last specified number of valid
  dates after the window fills. EWMA weights decay with age. For span S, the decay per step is
  (S − 1)/(S + 1). Check whether a step is a valid horizon observation or a calendar period.
  The lookback sweep changes the inputs to the score. Changing the weighting changes how the
  resulting dated ICs are averaged.
- **Effective dates** is 1 divided by the sum of squared normalised date weights. **IC-IR** is
  mean IC divided by its sample standard deviation, with the weighted sample-variance correction
  when applicable. **Hit rate** is the fraction of positive dated ICs under the stated weights.
  The native stability table also shows the annualised ratio (IC-IR times the square root of IC
  periods per year) and the conventional mean t-statistic (IC-IR times the square root of the
  valid date count for its equal-weight series).
- The matched reports use two-sided, pointwise HAC intervals for a dated mean or a paired
  target change. The heteroskedasticity and autocorrelation consistent (HAC) estimate
  allows serial dependence using Bartlett lag weights. A displayed
  12-effective-date guard withholds an interval during warm-up or when variance cannot be
  estimated. Where indicated in the legend, a star means the pointwise interval excludes zero.

## Beta reuse

When a fitted market beta determines both a low-beta score and the hedge subtracted from the
forward return, estimation error can enter twice. Split the historical estimation dates into
disjoint folds. Hold one fold's score fixed, compare hedging with its own fit and the other
fold's fit, then swap folds. Average the two comparisons for the window. The “same − disjoint”
column is the mean paired IC difference with a pointwise HAC interval. The single-factor
switch changes only the indicated hedge loading. The joint switch changes both.

## Rank attribution

Standardise score ranks and return ranks within each date. Split their average cross-product
into the alignment of persistent asset ranks and the contribution of deviations around each
asset's average ranks, using the report's date and membership weights. Their sum recovers the
reported mean Spearman IC before rounding. The within-asset contribution is in IC units. It
uses full reporting-period rank averages for descriptive attribution.

## Native regressions and buckets

For each native horizon, pool the lagged scores and subsequent returns. The conditional-return
boxes show the distribution of forward outcomes in pooled score buckets. Read the return coordinate
from the axis. The native QIS example demeans returns by date and divides by their cross-sectional
standard deviation. Its score is also standardised across names by the caller. The native
through-origin slope is the sum of score times outcome divided by the sum of squared scores.
The title gives the pooled slope, its conventional regression t-statistic, the pooled Pearson
IC and the number of asset-date pairs. Stars on these native regression titles correspond to
absolute t-statistics of 1.65, 1.96 and 2.58. Within-group boxes can show one fitted slope per
asset alongside a separately calculated pooled group t-statistic.

## Per-asset beta distributions

Fit one predictive regression per eligible asset and horizon using that asset's observations.
The box spans the middle half of defined slopes and its centre line marks the median. The hue
or axis label identifies the group or native sampling frequency. Each asset contributes one
slope. The fit and units follow the regression printed on the page. A through-origin
native slope and an intercept-fitted slope can differ for the same score. A minimum such as
12 observations applies to each asset before drawing the distribution.

## Per-asset IC and beta

These are descriptive fits. Full-history centring can create a negative own-asset IC
for a score made from past returns even with independent future returns.
For 12-month trailing-mean momentum the simulated level is approximately −5/T at the
tested monthly history lengths, where T counts matched dates. The test of the signal portfolio
return uses a position scaled with information available through formation.

Pair the score at formation with the next completed outcome, then correlate the two series
within each asset. Pearson uses their values. Spearman uses their within-asset ranks. Each
matched date receives equal weight on these pages. With an intercept, the predictive slope
is the covariance of score and outcome divided by score variance, in outcome units per original
score point. A constant score leaves both fits undefined. A constant outcome leaves IC
undefined but gives a zero slope when the score varies.

The calendar futures report takes the last score of a month, quarter or year and the next
completed period's risk-scaled outcome. It sums daily simple returns scaled by prior
volatility and divides by the square root of the number of finite daily terms. Mandate pages
use the labelled forward log-return target and the fund decision calendar. Total uses each
asset's eligible realised history. A changing class is fitted using dates belonging to that
class at formation. Boxes show quartiles and the median. Whiskers reach the most extreme
observations inside the 1.5-interquartile-range fences. The displayed n counts defined asset
fits for that metric. Sparse groups can display the individual observations.

## Pooled futures predictability

Pool all eligible instrument-date pairs separately for monthly, quarterly and annual windows,
using the calendar risk-scaled outcome described in [Per-asset IC and beta](#per-asset-ic-and-beta).
The intercept-fitted slope measures the change in forward risk units per score point.
Directional accuracy is the fraction of pairs whose score times forward return is strictly
positive. Zero products remain in the denominator. For the slope interval, draw whole
realisation dates with replacement, keeping the date's instruments together, and refit.
The interval uses the 2.5th and 97.5th percentiles of finite bootstrap slopes. The standalone
example uses 500 draws. Each plotted frequency has its own last completed window.

## Futures return quintiles

At each realisation date and frequency, assign the corresponding formation scores to up to
five ordered buckets across instruments. The chart pools the realised risk-scaled returns
by bucket and plots their arithmetic mean. Each pair has equal weight, so dates with more
members can contribute more. The lowest bucket is on the left. Ties can leave buckets empty.
The lines connect ordered bucket means.

## Historical rolling statistic

For lag h input rows, pair the score at t − h with the sum of scaled daily log returns ending
at t. The historical statistic divides the exponentially weighted product of score and outcome
by the square root of the product of their exponentially weighted second moments. The product
is **uncentred**. Persistent score and return levels can make it positive even when deviations
from their means move in opposite directions. The historical reconstruction uses static
membership, zero-filled inputs, same-row horizon-span volatility, a zero cross-moment seed
and mean-square marginal seeds through the stated cutoff.

Take the median across defined instruments within each group **on each date**. A line plots
these dated medians. A lag box takes their distribution over dates, so its count is dates.
The lag labels refer to input rows, including 91 rows for the historical quarterly label.

## Centred rolling Pearson IC

The overlapping-window null can be far below zero. In the seeded independent-return
simulation with a 252-row trailing mean, the average of the instrument median ICs was
−0.530, −0.529 and −0.524 for spans and forward windows of 21, 63 and 91 rows.
This design-specific level describes a locally centred monitor.

Use the same score lag and forward sum, with daily returns divided by prior-row volatility
(EW decay 0.94 in the futures monitor) and membership observed at formation. Keep finite pairs
with a complete forward window. Subtract each series' weighted mean before computing
covariance and divide by its weighted standard deviations. EW moment decay is
(h − 1)/(h + 1) per grid row. The estimate requires at least h valid pairs and a valid
current pair. Lines and boxes aggregate instrument estimates by group and date as in
[Historical rolling statistic](#historical-rolling-statistic). Both rolling modes use overlapping forward windows.

## Non-overlapping starting offsets

For an h-row forward sum, form h histories, starting at offsets 0 through h − 1 and stepping
h rows within each. Windows are disjoint within an offset and share returns across offsets.
Both forecasts use the same eligible formation dates, instruments and complete forward sums
of daily log returns divided by prior volatility. Fit a centred Pearson IC and an intercept
slope within each asset, forecast and offset. A beta per signal SD uses the population
standard deviation of that forecast on the matched offset dates.

Take each forecast's median fit across its offsets first. Then draw the distribution across
qualifying instruments for Total and each class. Each instrument contributes once per
forecast and metric. Eligibility requires a defined fit in every offset for both forecasts
and the stated minimum windows per offset. The plots describe dispersion across instruments.
Inference for a comparison uses [Paired IC and standardised beta](#paired-ic-and-standardised-beta).

## Paired IC and standardised beta

The following inference is a legacy diagnostic. The shared calendar bootstrap can
preserve a difference in the finite-sample null levels of an exogenous and a return-based
score. With 250 zero-skill panels and 999 draws, comparing an exogenous score to
12-month momentum on the raw one-month outcome rejected in 60.0% of panels for IC
and 62.4% for beta at the nominal one-sided 5% level. To compare the returns earned by the
two scores, see [Signal portfolio return](#signal-portfolio-return).

For each asset, fit candidate and reference scores against the same forward outcome on the
same dates. Subtract reference from candidate. For multiple offsets, take each forecast's
median across offsets before subtracting. The reported group difference is the **median of
within-asset differences**. Candidate and reference columns summarise the two distributions
separately. Subtracting those column medians need not recover the paired difference.

- **Δ IC** is a difference of centred Pearson correlations, between −2 and +2.
  **Δ beta** is a difference of slopes with an intercept. Standardise each score by its own
  matched population standard deviation. Equivalently, multiply its original slope by that
  standard deviation (SD). A one-SD increase in the score predicts a change measured in
  log-return units for a log-return target or summed risk units for the daily futures monitor.
- **Blocks** counts contiguous blocks of the realisation calendar. Draw blocks with replacement
  using the same weights for both forecasts, all instruments and all original offsets. Refit
  score scales and asset estimates in each draw. The futures block floor is the larger of
  126 input rows and twice the horizon. The mandate replay uses the larger of six decision
  rows and twice the horizon. At least two blocks are needed for inference.
- **95% CI** is a pointwise basic bootstrap interval. Subtract the upper and lower bootstrap
  quantiles, respectively, from twice the observed effect. **Raw p** tests positive
  improvement using the null-centred draws and a plus-one correction. **Holm p** adjusts
  across planned groups and lags within one study or mandate, target, metric and cutoff.
  Where both columns appear, within-group Holm covers just that group's lags. Untestable
  planned cells enter adjustment at p = 1 and are displayed as unavailable. The one-sided
  test of improvement at *every* lag uses the largest raw p-value when all lags were testable.

For example, take four matched scores (0, 1, 2, 3), their negatives as the reference and
forward returns (0, 0.02, 0.04, 0.06). The ICs are +1 and −1. The slopes are +0.02 and
−0.02 per score point. Multiplying by the score SD of √1.25 gives a paired beta difference
of about +0.04472 return units per SD, alongside a paired IC difference of +2.

## Minimum history sensitivity

Read each row at its stated minimum number of matched dates. The report repeats the paired
fit and Holm family at each cutoff, typically 12, 24, 36 and 50. Where histories are
staggered, each offset must meet the minimum. **Assets** counts fixed qualifying instruments
for the indicated metric. Eligibility can change with the cutoff and between IC and beta.
The four rows reuse the underlying observations.

**Undefined draws** counts group bootstrap medians that cannot be computed on that fixed
population, for example because one refitted score is constant. Such draws count against
improvement. IC interval endpoints allow worst-case draws at the bounds of a correlation
difference. For beta, if the number undefined exceeds the floor of 0.025 × (draws − 1),
the reported two-sided interval is unbounded. An unavailable fit is shown as a dash.
For an estimated row, read its effect, interval and Holm p-value together with the counts.
See [Paired IC and standardised beta](#paired-ic-and-standardised-beta) for the units,
block resampling procedure and family of tests at each cutoff.

## Carry beta and persistence

The carry example scales total carry and total return by EW annualised return volatility.
For predictive beta, average scaled carry over a trailing window, lag it one full window
and regress the next sum of scaled returns on it using uncentred EW moments. For persistence,
compare successive window sums of scaled carry using an uncentred EW correlation. The
example converts the frequency setting to a row count, uses zero moment seeds and optionally
smooths the resulting estimates. Class lines average instruments on each date. The legend
summarises those line values over time. The latest table uses the last available estimate
per instrument. Each histogram summarises an instrument's finite estimates over time. Its
average and standard deviation describe that time series.

## Dynamic carry bias

Risk-adjusted carry is the carry rate divided by annualised return volatility.
The default dynamic bias equals the configured constant plus the configured
multiple of risk-adjusted carry. A caller can also supply the bias series.
Subtract the static bias to obtain the difference. When the caller omits
static bias, the difference equals dynamic bias. Group lines show arithmetic
means across available instruments on each date. The legend gives the time
average and latest value. The snapshot uses the most recent available value
in each column for each instrument.

## Implementation in qis

The [signal diagnostics handbook](signal_diagnostics.md) develops the estimators and worked
examples. The reporting calculations are in the
[matched IC module](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/perfstats/signal_ic.py),
[grouped asset summaries](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/perfstats/grouped_asset_ic.py),
[rolling monitor](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/perfstats/rolling_signal_monitor.py)
and [paired inference module](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/perfstats/paired_signal_inference.py).

The QIS, FuturesStrats and Rosaa signal report writers link each page to the
section that explains its statistics. Choose **Online** for the stable guide on
Read the Docs or **Offline** for the edition saved with the report. The offline
HTML filename includes a digest so different editions can share a directory.
Keep that file beside the PDF when moving or sharing it. If your PDF viewer blocks
local links, open the HTML file and choose the section under **Statistics by topic**.

In a custom report, use `qis.save_figs_to_pdf` with QIS signal
figures or use `SignalPdfPages` from `qis.plots.derived.signal_documentation`
and call `pdf.savefig(fig, topic="per-asset-ic-and-beta")` for an individual page.

To add offline links to an existing PDF, use the
[PDF linking tool](https://github.com/ArturSepp/QuantInvestStrats/blob/main/tools/link_report_documentation.py)
with the original PDF, a distinct output PDF and the rendered HTML guide. Assign one
section ID to each page or inclusive page range with `--pages`. For example, a two-page
pooled futures report uses `--pages 1=pooled-futures-predictability` and
`--pages 2=futures-return-quintiles`. Deliver the guide alongside the linked PDF.
