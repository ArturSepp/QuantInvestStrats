# Instrument portfolio valuation and stress reports

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-09-12](https://github.com/ArturSepp/QuantInvestStrats/commit/d6d991b34aacbadf6a723b5e44c0e07076e6b706)*

Implemented in [qis — Quantitative Investment Strategies](https://github.com/ArturSepp/QuantInvestStrats).
Software citation: [CITATION.cff](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).

Optional beta inference (5.39.0): supply `StressReportConfig.factor_beta_intervals`
as a factor-indexed DataFrame with `estimate`, `lower`, `upper` and optional `status`.
Bounds are in native portfolio-return/factor units, with 95% confidence by default.
QIS adds separate benchmark markers and whiskers to the two exposure charts, a
detail page immediately afterwards, and unrounded workbook/CSV/manifest exports.
Dollar bounds use the reporting denominator (net equity for financed accounts).
Production betas and stress P&L remain unchanged; absent inference keeps the old layout.
From 5.40.0, `beta_interval_target='production'` requires matching production estimates
and puts dots at the bar endpoints. Bounds may be asymmetric and exclude that point.
`beta_interval_kind='stability'` labels bootstrap ranges without claiming nominal
confidence coverage. The caller owns full-estimator refits and coverage validation.
Defaults remain benchmark/confidence for existing callers.
From 5.41.0, `beta_interval_display='table'` keeps clean exposure bars and retains
the full interval table and exports, including open bounds. The default `overlay`
preserves existing whiskers. The manifest records this presentation choice; no
interval is clipped or rescaled.
Open confidence bounds may be `-inf` or `+inf` with a finite point estimate. Tables
and exports retain them; charts draw finite whiskers and identify open bounds in the legend.
The caller owns estimation, joint cross-asset covariance and synthetic-NAV assumptions.
These intervals differ from the conditional market/residual bands on sensitivity pages.
Use `beta_interval_label` and `beta_interval_notes` to identify the benchmark and its
limitations. Missing bounds must be all missing; duplicate or unknown factor IDs fail.
The account example's `--with-beta-intervals` flag demonstrates the interface with
explicitly illustrative supplied bounds. See the full
[confidence-interval contract](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/portfolio_stress.md#optional-factor-beta-confidence-intervals-5390).

Observed-index models can use `RiskModel.factor_return_types` with
`ReturnTypes.DIFFERENCE` and `ShockConvention.MODEL` for native point shocks.
Omission retains LOG behaviour. VIX remains in native index points in every
portfolio reference currency; only the asset response receives FX/funding treatment.
`StressReportConfig.portfolio_r2` accepts a portfolio prediction score rather than
an average instrument R². Run the offline USD/EUR point/log example with
`python -m examples.portfolios.instrument_portfolio_stress --case vix`.

The public interface is `qis.portfolio.stress`. The same objects are exported
from `qis.portfolio` and `qis`. `InstrumentPortfolio` represents a dated
absolute-position snapshot; the existing `PortfolioData` continues to represent
portfolio/backtest history.

An application supplies contract terms, actual quotes and a fitted `qis.RiskModel`.
QIS values those holdings under factor shocks, computes current local exposures,
ranks historical scenarios and renders a result. The application owns data
acquisition, factor estimation, contract interpretation and lending decisions.

## Choose the interface

From qis 5.34.0, optional `PortfolioAccounting` reconciles a complete signed
reference-currency ledger to net equity and declares `ReportingBasis`. Position
roles distinguish borrowing from short and derivative liabilities. The report
adds a funding/accounting page and equity-after-stress tables. Omitting accounting
preserves the existing numerical outputs and page order.

From qis 5.36.0 the account page opens the report. Supply optional `asset_class`
and `currency` ledger columns to show allocations in Liquidity, Borrowing,
Fixed Income, Equity and Alternatives. Currency displays use at most five
groups; detailed exports retain every currency. Scenario pages show percentage P&L,
Total P&L and Equity after, with equity after derived from net account
equity. Maturity distributions and a separate requested-stress table are omitted.

From qis 5.36.0, Credit is displayed as Borrowing, with negative financing
amounts divided by gross invested assets. Invested asset allocations sum to
100%; a 150 investment funded by 100 equity plus 50 debt shows Borrowing
at -33.33%. Scenario charts are ordered percentage P&L, Total P&L, Equity after.

Run the complete offline account example from a checkout:

```bash
python -m examples.portfolios.account_equity_stress
python -m examples.portfolios.instrument_portfolio_stress --case account
```

Add `--output-dir <fresh directory>` to generate the standard PDF, numerical
workbook and audits. Default execution writes no files. The synthetic example
checks a 150m bond investment funded by 100m equity and 50m USD borrowing;
the installed dependency is qis 5.36.0 or later. See the
[complete example source](https://github.com/ArturSepp/QuantInvestStrats/blob/main/examples/portfolios/account_equity_stress.py).

`StressTestConfig.historical_selection` optionally accepts
`HistoricalScenarioSelection(factor='Equity', start_date='2006-01-01', count=10)`.
Supply the longer factor history separately from fitting. Named-factor selection
replays full vectors and rejects missing selected-date coverage. Existing
portfolio-P&L ranking remains the default.

`InstrumentPortfolio.response_provenance` accepts `ResponseProvenance` records
for observed, synthetic and proxy responses, with currency, total/excess/price basis,
construction, assumptions and limitations. Reporting never changes those returns.

Use `InstrumentPortfolio` for absolute holdings whose source IDs, observed marks,
contract quantities and payoff rules must be preserved. `PortfolioData` remains
history/backtest state. The lower-level functions described in
[Factor stress testing](stress_testing.md) remain useful for factor shock construction
and funded exposure matrices; this interface adds instrument valuation and reporting.

The source checkout includes three unattended, synthetic examples:

```console
python -m examples.portfolios.instrument_portfolio_stress
python -m examples.portfolios.composite_payoff_stress
python -m examples.portfolios.account_equity_stress
```

The first compares funded, mixed and financed-account books and demonstrates all four primitive types,
continuing accumulator/decumulator legs, local FX, Credit/Carry families, monthly replay
and conditional grids. The second implements a terminal-knockout wrapper using only
`HoldingPayoff`, `PayoffContext` and public vanilla valuation. The third checks borrowing
allocations, net-equity stress percentages and equity after stress. All verify numerical
identities and write no files by default. Add `--output-dir <fresh directory>` to
produce standard reports; the first also accepts `--case funded|mixed|account|all`.

These examples are repository files, not installed package modules. Their complete
source is included in the site guide `docs/portfolio_stress.md`. The self-contained
example below works with the installed package alone. No production model or client
data is needed by any of these examples.

## Executable public example

This synthetic example uses no estimator or data-provider package.

```python
import numpy as np
import pandas as pd
from qis import (
    RiskModel, FactorGroupSpec, Underlying, ResponseBasis,
    InstrumentLeg, InstrumentType, PortfolioHolding, InstrumentPortfolio,
    StressScenarios, ShockConvention, ScenarioMode, run_portfolio_stress_test,
)

date = pd.Timestamp("2026-08-31")
factors = ["Credit", "Credit EM"]
responses = ["bond_proxy"]
betas = pd.DataFrame([[1.0, 1.0]], index=responses, columns=factors)
factor_cov = pd.DataFrame([[0.01, 0.004], [0.004, 0.01]],
                          index=factors, columns=factors)
residual = pd.Series([0.0025], index=responses)
asset_cov = betas @ factor_cov @ betas.T
asset_cov += pd.DataFrame(np.diag(residual), index=responses, columns=responses)
model = RiskModel(
    covar={date: asset_cov},
    factor_loadings={date: betas},
    factor_covar={date: factor_cov},
    residual_vars={date: residual},
    factor_groups={
        "credit_family": FactorGroupSpec("credit_family", ("Credit", "Credit EM")),
    },
)
quote = Underlying("actual_contract", 100.0, "USD", "bond_proxy",
                   ResponseBasis.REFERENCE)
portfolio = InstrumentPortfolio(
    holdings=(
        PortfolioHolding(
            "source_future_1", "Short future", observed_mtm=0.0,
            legs=(InstrumentLeg(InstrumentType.FUTURE, "actual_contract",
                                quantity=-2.0, multiplier=10.0),)),
    ),
    underlyings={quote.quote_id: quote},
    risk_model=model,
    risk_date=date,
    valuation_date=date,
    reference_currency="USD",
    reporting_denominator=1_000.0,
    denominator_label="Investment capital",
)
scenarios = StressScenarios(
    pd.DataFrame({"credit_family": [-0.10, 0.0, 0.10]},
                 index=["Credit down", "Unchanged", "Credit up"]),
    mode=ScenarioMode.CONDITIONAL,
    convention=ShockConvention.SIMPLE,
)
result = run_portfolio_stress_test(portfolio, scenarios)
assert result.valuations["requested"].portfolio_pnl.loc["Unchanged"] == 0.0
assert np.isclose(result.valuations["requested"].portfolio_pnl.loc["Credit down"], 195.0)
assert np.isclose(result.factor_exposures["Credit"], -2_000.0)
assert np.isclose(result.factor_betas["Credit"], -2.0)
```

The total Credit-family bump of -10% gives each member a -5% simple return.
The beta-one-plus-beta-one underlying moves to `100 * 0.95**2 = 90.25`.
The short future earns `-2 * 10 * (90.25 - 100) = 195`.
Its zero source MTM does not remove its -2,000 dollar exposure to each factor.

To write the result to a **fresh** directory:

```python
from qis import StressReportConfig, generate_portfolio_stress_report

# Supply a new output directory outside the source checkout.
# artifacts = generate_portfolio_stress_report(
#     result, output_dir, StressReportConfig(title="Portfolio stress", model_label="My model"))
```

The renderer takes the completed result and optional plain-data diagnostics. It
does not access the portfolio's payoffs, refit a model or obtain prices.

## Selecting one factor in a funded portfolio

Reuse the two-factor model and quote above. Select Credit while keeping the
Credit EM channel in the covariance. An unspecified anchor lets that second
factor move in the conditional comparison. A zero anchor fixes it.

```python
from dataclasses import replace
import qis

funded = replace(portfolio, holdings=(
    PortfolioHolding("fund", "Bond fund", 1_000.0,
                     (InstrumentLeg(InstrumentType.DELTA_1, "actual_contract", 1.0),)),
))
moves = {"down": -0.10, "up": 0.10}
request = StressScenarios(pd.DataFrame({"Credit": moves}), convention=ShockConvention.SIMPLE)
axis = np.arange(-20, 21) / 100
curve = StressScenarios(pd.DataFrame({"Credit": axis}, index=axis),
                        mode=ScenarioMode.CONDITIONAL, convention=ShockConvention.SIMPLE)
stress = run_portfolio_stress_test(funded, request, factor_grids={"credit_path": curve})
spec = qis.FactorExposureSpec(factor="Credit", grid_key="credit_path", shocks=moves,
                              headline="up", channel_factor="Credit EM")
exposure = qis.compute_factor_exposure(stress, spec)
assert np.isclose(exposure.portfolio.direct, 1.0)
assert np.isclose(exposure.portfolio.total, 1.4)
assert np.isclose(exposure.scenarios.at["down", "conditional"], 0.90**1.4 - 1.0)
config = qis.FactorExposureReportConfig(portfolio_name="Synthetic bond portfolio")
# Use a fresh path to save the PDF, tables and manifest.
# files = qis.generate_factor_exposure_report(exposure, output_dir, config)
```

Each row of the optional `history` frame is indexed by holding ID and contains
`frequency` (ME or QE), `periods`, `last_return`, `observed` and `fitted`.
Compute both slopes on the holding's own matched sample. Without those inputs
the brief displays current exposures. For a partial portfolio, supply `coverage`
indexed by source holding ID with `name`, signed `weight`, `status` (modelled,
fixed_cash or excluded) and an exclusion `reason`. The full denominator stays
unchanged. Use `iter_factor_exposure_pages(exposure, config, start_page=2)` for
embedding. Close each returned figure when finished.

## Application input contract

An adapter should assemble the following before calling the generic engine:

| Input | Required meaning |
|---|---|
| Source holding ID | Stable original-position identity; multiple option legs retain one holding ID. |
| Observed mark | Signed reference-currency amount from the source snapshot, including zero marks. |
| Quantity and multiplier | Signed actual contract units and positive multiplier. Establish whether a remaining quantity already includes leverage before constructing legs. |
| Quote and strike | Positive actual local spot and local strike units, independent of the risk proxy's price level. |
| Response and FX basis | Shared fitted response ID plus explicit LOCAL or REFERENCE return basis; reference-per-local FX for each required currency. |
| Risk snapshot | Exact date keys, labelled response/factor loadings, annual log-return covariance and annual residual variances. |
| Historical panel | One complete factor log-return vector per month; no independently selected worst month for each factor. |
| Reporting denominator | Positive declared capital/asset amount. Changing it changes ratios, not holdings or currency P&L. |
| Contract coverage | Remaining quantities, barriers/state, strike-boundary policy and approximation limits supplied by the adapter. |

The estimator or upstream adapter performs any FX translation and private-asset
unsmoothing before supplying the fit. QIS does not unsmooth a previously fitted
response again, infer a vendor ticker or reinterpret a bank's quantity convention.
Missing live exposures must be resolved upstream; a deterministic response of `None`
is an explicit cash policy, not a fallback for a missing fit.

## Objects and ownership

| Object | Responsibility |
|---|---|
| `RiskModel` | Dated response covariance, factor loadings/covariance, residual variance and optional factor groups. |
| `Underlying` | Actual quote ID, positive baseline price, currency, fitted response ID and response currency basis. |
| `InstrumentLeg` | Primitive type, signed units, positive multiplier and option strike. |
| `PortfolioHolding` | Original position ID/name, observed mark, legs or one custom composite and boundary policy. |
| `InstrumentPortfolio` | Exact model/position dates, registries, currency conversions and reporting denominator. |
| `PayoffContext` | Read-only copies of scenario/baseline quotes, FX, shocks and response maps for composites. |
| `StressScenarios` | Requested anchors, return convention and independent/conditional completion. |
| `PortfolioStressResult` | Computed valuations, exposures, risk, grids, coverage and copied model inputs. |
| `StressReportConfig` | Labels, selected plots, caller-supplied R-squared and fitted clustering diagnostics. |
| `StressReportArtifacts` | PDF, CSV tables, optional numerical workbook, manifest and optional previews. |

Workflow:

```text
Application positions + assigned RiskModel
                   |
          InstrumentPortfolio
                   |
Requested shocks --+-- history + sensitivity grids
                   |
      run_portfolio_stress_test
                   |
       PortfolioStressResult
                   |
          +--------+------------------+
          |                           |
generate_portfolio_stress_report   Application workbook/dashboard
          |
     PDF + Excel + CSV + manifest
```

QIS has no dependency on ROSAA, FS, OptimalPortfolios, FactorLasso or a vendor.
An upstream consumer may use `optimalportfolios.build_risk_model` as an adapter,
but this is not a requirement of the public interface.

## Valuation conventions

All factor shocks are decimal **log returns** at the portfolio evaluator.
`StressScenarios` can accept simple-return instructions and convert them
explicitly. Scenario batches have rows as unique scenario IDs and columns as
factor IDs. Direct evaluation requires a complete finite vector; unknown,
missing or duplicate labels fail. A single vector is a labelled Series:

- `portfolio.get_mtm(delta_f)`: stressed values by original holding.
- `portfolio.get_pnl(delta_f)`: changes from the observed marks.
- `portfolio.evaluate(factor_log_shocks)`: batch values, P&L and baseline audit.

For a funded asset in reference currency, with `g = beta dot delta_f`:

`V(f) = observed_mtm * exp(g)`

`PnL(f) = observed_mtm * expm1(g)`.

A funded holding has exactly one `DELTA_1` leg. Its observed mark is the
authoritative size; supplied units remain contract/audit information and their
sign must agree with the mark. A zero mark is zero funded exposure. Cash can use
an explicitly deterministic response ID of `None`; it is never silently
assigned to an unknown ticker.

Primitive local model values, with signed quantity q and multiplier m:

| Type | Local modeled payoff |
|---|---|
| CALL | q m max(S - K, 0) |
| PUT | q m max(K - S, 0) |
| FUTURE | q m (F - F0) |
| DELTA_1 | Funded response scaled from the observed mark. |

A derivative's stressed value is:

`observed_mtm + model_payoff(f) - model_payoff(0)`.

This preserves observed MTM at zero shock even when it is negative or includes
time value that the intrinsic model omits. The basis offset is constant in
reference currency. It is not an estimate of remaining option premium,
liquidation proceeds, margin cash or lending value.

Quotes must be strictly positive for this initial multiplicative shock policy.
A nonpositive futures quote fails explicitly; additive quote models are outside
this version. Full option pricing, theta, volatility surfaces and barrier path
simulation are also outside the primitive contract.

## FX and actual quotes versus response proxies

`Underlying.response_id` identifies a fitted response row in the RiskModel.
The actual quote ID, spot and strike units remain distinct. Several actual
contracts can share the same continuous-futures or asset proxy response.

- `ResponseBasis.REFERENCE`: the fitted response already includes reference
  currency conversion. Subtract the quote-currency FX response before applying
  the shock to a local strike.
- `ResponseBasis.LOCAL`: the fitted response describes the quote directly.
  Convert its payoff separately at stressed FX.

`fx_rates["EUR"]`, for a USD portfolio, is an `Underlying` quoted in USD per EUR,
for example 1.20. FX entries themselves use `ResponseBasis.REFERENCE` and are
quoted in the portfolio reference currency. Reference/reference FX is one and
is not supplied. An actual currency pair can be represented by its local pair
quote and an explicitly estimated pair-return response; quote direction is a
caller responsibility.

Local payoff conversion happens exactly once. The current derivative includes
both spot sensitivity and the FX sensitivity of the modeled intrinsic payoff,
without stressing the constant mark basis offset.

## Local risk and kink policies

The engine builds a **holding-by-shared-response dollar Jacobian**. It aggregates
these response sensitivities before calling the canonical RiskModel exposure,
volatility and Euler-contribution methods. A stock, option and future referring
to the same fitted response share its residual risk; it is not replicated on
every synthetic leg.

The reporting denominator is a positive amount chosen by the application. It
changes percentage P&L, reported betas and volatility ratios, never holdings or
cash P&L. Label it factually, for example "Gross assets" or "Investment capital";
it is not automatically debt-net NAV.

Current risk fields:

- `annual_total_vol`: local risk from the supplied authoritative response covariance.
- `annual_systematic_vol`: factor-block component.
- `annual_residual_vol`: shared-response residual component.
- `annual_factor_model_vol`: total of the factor and residual variance components.
- `local_vol_horizon`: authoritative total volatility scaled by sqrt(horizon_years).
- `factor_betas`: current factor currency sensitivities divided by the reporting denominator.

The authoritative covariance and factor/residual views are shown separately.
If the upstream model makes them inconsistent, the engine does not replace one
with the other. This is current local risk, not a distribution of a nonlinear
contract's complete tail payoff.

`KinkPolicy.LEFT`, `RIGHT` and `MIDPOINT` specify a common one-sided **quote**
derivative across all vanilla legs of a holding. The policy applies only when the quote
at which the derivative is taken equals a leg's strike exactly (floating-point equality,
no tolerance); a quote any distance from the strike uses the ordinary slope, one or zero
for a call. Current risk takes the derivative at the baseline quote; scenario-local bands
take it at each scenario quote.

- Continuing accumulator proxy: Q calls minus LQ puts; favorable boundary uses RIGHT.
- Continuing decumulator proxy: Q puts minus LQ calls; favorable boundary uses LEFT.

This is equivalence of a remaining-quantity intrinsic payoff proxy, not a claim
to reproduce an accumulator's path state, fixing schedule or physical delivery.

## Composite payoff extension

A custom object implements public `HoldingPayoff`:

- `implementation_id`: stable implementation/version identifier.
- `coverage`: approximation and missing state description.
- `boundary_policy`: derivative convention at strikes, barriers or basket ties.
- `evaluate(context)`: finite reference-currency Series with exactly the scenario index.
- `response_jacobian(context)`: current dollar derivative with exactly the shared response IDs.

The `PayoffContext` properties return defensive copies. They include actual
local quotes, quote currencies, baseline quotes, reference-per-local FX,
baseline FX, complete factor/response log shocks and quote/FX response
Jacobians. A composite can use these public mappings without private QIS
imports. If a composite cannot supply current sensitivities, it can raise
`NotImplementedError`: direct valuation remains usable, while full stress
analysis fails explicitly rather than silently assigning zero risk.

Retain contract parameters and application policy in the holding's plain
metadata or a caller-owned input manifest. QIS records identity, coverage and
boundary declarations; it does not serialize executable private implementations.
Worst-of baskets, terminal barriers and TARF approximations remain consumer
implementations whose path-state and settlement limitations must be declared.

## Factor-family splits and aggregation

Model definitions can supply `FactorGroupSpec` via `RiskModel.factor_groups`.
The group key must differ from any fitted factor name and members must exist at
every model date. Default weights split equally; explicit nonnegative weights
must sum to one and are never silently normalized.

For a family bump x with weights w:

- SIMPLE: each member gets `log1p(w * x)`.
- LOG: each member gets `w * x`.

Thus equal splitting of a -10% simple family bump gives two -5% simple member
bumps, not two -10% bumps and not half of `log(0.9)`.
The expanded factors are fixed **jointly** during conditional completion.
A family instruction conflicting with a supplied member instruction fails.

`RiskModel.compute_factor_group_exposures_at_date` reports both the **sum of
member exposures** and the **weighted local sensitivity to a split family bump**.
For equal Credit weights, `exposure_sum = E_Credit + E_CreditEM`, whereas
`split_bump_exposure = 0.5 * E_Credit + 0.5 * E_CreditEM`. The latter is only the
local sensitivity per unit of the total split bump. Finite scenario P&L still comes
from full payoff evaluation. Carry G10/EM can be declared with the same group contract.
These answer different questions. No factor covariance, residual or historical
vector is collapsed by this display grouping. Economic family definitions and
the choice to split a particular scenario belong to the caller's model spec.

A grid is another `StressScenarios` object, supplied under a descriptive key
in `factor_grids`. Its row index is preserved, including an explicit axis name.
Use numeric row labels equal to the total requested bump when plotting a
sensitivity curve. Scenario and grid requests follow exactly the same expansion
and valuation functions.

A caller can pin a particular row's completion with
`scenario_modes={"level target": ScenarioMode.CONDITIONAL}`. This is useful
when a factor price-target request must keep conditional co-moves on both the
requested and comparison pages. Other rows retain their independent/conditional
comparison policy. Use the existing `price_target_log_shock` helper to convert
a factor level target into an explicit log anchor; no economic policy is
inferred from the row's name.

## Historical replay and attribution

Monthly history must have a unique DatetimeIndex, at most one observation per
month and exactly the model factors. Incomplete vectors and dates after the
position date are excluded with a coverage record. Infinite returns or duplicate
months fail. Every eligible vector is applied to **current holdings and betas**,
then exact portfolio P&L is ranked. The result is not the client's historical
investment return and has no assigned scenario probability.

Funded-asset factor attribution preserves the existing exact QIS exponential
projection. For derivatives, factor contributions use the current Jacobian;
a separate "Nonlinear payoff adjustment" reconciles those contributions to
exact scenario P&L. There is no logarithm or P&L division by derivative MTM.

Conditional grids use scenario-local factor and shared-residual volatility bands for
funded holdings and derivatives. The legacy `ordinary_asset_bands` switch enables
this calculation for all supported holdings; `False` disables it. Independent grids
remain unbanded. Quotes, marks, units and the reporting denominator are not rebased.
The public `portfolio.response_jacobian(delta_f)` evaluates local sensitivities at a
complete labelled factor log-shock vector; omitting the argument preserves current risk.

At each grid point x, aggregate holding dollar derivatives by shared response into
w(x) after division by the fixed reporting denominator N. Condition the original
annual factor covariance on the selected anchors, using the same joint conditioning
as the scenario grid. With e(x) = beta.T w(x):

`v(x) = e(x).T Sigma_cond e(x) + sum_j w_j(x)^2 residual_variance_j`.

All portfolio risk arithmetic uses QIS RiskModel. Displayed bounds are the exact
scenario return plus/minus `k * sqrt(T * v(x))`, for k=1 and k=2. T is in years,
by default 1/12. These are exactly one/two standard deviations, approximately
68%/95% under the local Gaussian approximation. They are not fixed percentage widths.
The existing `confidence` setting continues to control exported `lower_bound`,
`upper_bound` and `band_half_width` quantile columns, and OLS diagnostics; it does
not change the plotted one/two-sigma multipliers.

Conditional factor Euler contributions are signed and sum, together with the residual
Euler term, to conditional volatility. Residual Euler is residual variance divided by
total volatility, not standalone residual volatility. Zero total risk has zero
contributions. Exports use horizon volatility; baseline annual Euler exhibits remain
annual. Family contributions sum members without scenario split weights. Overlapping
families fall back to atomic factors to preserve additivity. Do not subtract an
anchor's original Euler contribution: condition covariance and recompute instead.

Calls/puts use their declared strike-side delta; futures retain their original
settlement reference, including FX exposure on stressed settlement value. Composites
must implement `scenario_response_jacobian(context)` for nonzero response shocks.
The single scenario row contains stressed quotes/FX, while baseline properties retain
original quote/FX references. See the terminal knockout example. A missing method
fails explicitly; no stale current sensitivity is silently used. Existing baseline
composites still work for direct valuation and current risk with bands disabled.

These are local delta risk bands. Intrinsic option curvature, crossing a strike or
knockout, parameter uncertainty and non-normal tails are not included. A zero local
delta can produce a zero band despite nonlinear risk nearby. Payoff boundary rules
remain explicit in the position audit. No Monte Carlo, random sampling or estimation
refit is involved.

## Euler volatility analytics

Let N be the reporting denominator, d_j the aggregated shared-response dollar
sensitivity, e_f the portfolio factor dollar sensitivity divided by N, and Sigma the
annual factor covariance. The factor-model total variance is

`v_model = e.T Sigma e + sum_j (d_j / N)^2 residual_var_j`.

For `sigma_model = sqrt(v_model) > 0`, factor f contributes

`RC_f = e_f (Sigma e)_f / sigma_model`.

Holding h contributes `(E_hf / N) (Sigma e)_f / sigma_model` to factor f. These
holding terms sum to `RC_f`. Factor terms sum to systematic variance divided by
`sigma_model`; adding residual variance divided by `sigma_model` gives total
model volatility. Standalone systematic and residual volatilities do not add.

All terms are signed: a hedge can contribute negatively. Families sum constituent
Euler terms, without scenario split weights. Ranking by absolute Euler contribution
selects the largest risk allocations, which need not be the largest betas or dollar
exposures. The PDF displays a subset of holdings/factors; use the complete exported
Euler tables when checking additivity. Current payoff sensitivities are local, so
these decompositions do not bound losses across option strikes or discontinuous barriers.

## Report subjects and audit exports

Twelve analysis pages cover requested scenarios (page 1), conditional scenarios (2),
worst historical months (3), current exposures/risk (4), holding factor contributors (5),
sensitivity curves (6), fitted cluster dendrograms (7), cluster contributions (8),
response loadings/R-squared (9), correlation and scenario construction (10) and the
conditional-shock tables at 10% and one-sigma anchors (11 and 12). An optional parser
appendix is page 13, and a final page gives the notation and a guide to the analysis:
thirteen pages without the appendix, fourteen with it. The layout preserves the
original stress-report titles and explanatory notes; `model_name="MATF"` gives the MATF
titles without a private model dependency.

With `PortfolioAccounting`, the opening statement of assets adds one page: fourteen
pages without the parser appendix and fifteen with it. Subsequent page numbers shift
by one. The requested, conditional and historical panels show percentage P&L,
Total P&L and Equity after in that order.

Page four contains an annualised factor-model risk table and **family Euler
volatility contributions**. Each family sums its signed constituent contributions;
scenario split weights are not used. Ungrouped factors remain separate. Overlapping
scenario groups have no unique additive partition and display atomic factor terms.
The supplied asset-covariance risk remains a separate exported view if it differs
from the factor-model total. Derivative risk uses current shared-response Jacobians.

Page five ranks the six largest absolute factor Euler volatility contributions,
retaining their signs, then shows each factor's ten largest absolute holding
contributions. A factor Euler term is factor beta times marginal volatility, in
percentage points of annual volatility. All factor terms sum to systematic
variance divided by total model volatility; adding the residual term gives total
model volatility. All holding terms for a factor sum to its factor term, while the
displayed subsets need not add to the full totals.

Page six draws up to six grids, in two rows of three panels: the caller's
`selected_grids`, or else the ranked factors and families of page five that have a grid,
or else the first six custom grids. It calls QIS scatter plots and
`qis.utils.regression.fit_ols` for through-zero quadratic fits for every portfolio,
including derivatives. Fits pass through
zero and use decimal grid returns. The legend displays the equation and uncentered
R-squared: `1 - sum((actual - fitted)^2) / sum(actual^2)`. A zero curve has undefined
R-squared; a grid without enough independent regressors has no fitted line. These
are descriptive curve fits, not new portfolio valuations or fitted-factor R-squared.
Quadratic curves can smooth over strike kinks and knockout jumps. Blue shading
shows scenario-local conditional one/two-sigma risk bands centred on exact valuations.
The quadratic equation and uncentered R-squared remain in the legend.

Pointwise OLS mean confidence intervals remain available in the exported diagnostic
for audit, but are not plotted. Their formula is `fitted_mean +/- t_(n-2) * mean_se`,
using the same zero-intercept fit and configured confidence. They assume independent,
constant-variance regression errors on a deterministic grid; they measure polynomial
approximation, not portfolio risk. A forced zero intercept has zero standard error;
no error degrees of freedom means no interval.
Credit grids retain the caller's total-family split.

Page eight groups holdings by the caller's fitted cluster memberships. Its stress heatmap
shows cluster P&L divided by the denominator for the first 12 scenarios of the
conditional-comparison batch, `valuations["conditional"]`, the batch of page two. The
contributor column names, for each displayed row, the three holdings with the largest
absolute P&L in that row's worst scenario of the same batch. The worst scenario is chosen
over all scenarios of the batch, so it can lie beyond the 12 displayed columns; it is
named beside the row, the Portfolio row uses its own worst scenario, and a blank rank
means fewer than three holdings. Without a conditional batch
(`include_conditional_comparison=False`) neither the heatmap nor the contributor column is
drawn.

Page nine includes signed beta colours, fitted R-squared, annual systematic and
residual volatility, Rest of assets, and Portfolio rows. Rest uses full-denominator
weights, not a renormalised sleeve. Portfolio R-squared is an absolute-response-
exposure-weighted average of available fitted R-squared, not a portfolio regression.

The parser can add page 13, before the final guide, with
`StressReportConfig(appendix_table=..., appendix_title=..., appendix_subtitle=...,
appendix_notes=(...))`. QIS displays the
supplied preformatted DataFrame and footnotes; it invents no source-quality,
collateral or coverage rules. The table supports up to 24 rows and ten data columns.
Use `None` to omit the page. The complete source audit can remain a separate export.

All table exports retain every scenario, holding and grid. PDF limits are 12
scenario rows, ten contributors, six factor panels, six grid panels and 20 unit
response rows plus aggregate rows. All fitted factors appear in model order.
Missing R-squared and fitted trees are labelled unavailable. The caller supplies
names, diagnostics and original topology; the renderer never estimates them.
`PortfolioStressResult.report_diagnostics` retains numerical Euler tables, unit
response risk, loading aggregates and polynomial coefficients before rendering.
Those exhibits, the displayed loading table and optional parser appendix are also
exported to Excel and CSV.

The workbook is a numerical result export, not an editable payoff calculator.
It has a linked contents index, wrapped headers, readable column widths, explicit
number formats and frozen identifier/header panes. Display formatting preserves
stored values; complete source fields remain accessible even when a PDF label is short.
Derivative captions refer to the explicit reporting denominator rather than calling
it NAV. Funded-asset reports retain their original NAV terminology.

For concise labels, the adapter can supply `PortfolioHolding.metadata["short_name"]`
and `StressReportConfig.response_diagnostics["name"]`. Use unique aliases of at most
20 characters when following the standard desk layout. Retain the full source name
in `PortfolioHolding.name`; shortening a display alias must not change an ID, risk
response or holding aggregation.

The principal result fields and exports have distinct interpretations:

| Result or diagnostic table | Meaning / units |
|---|---|
| `valuations[*].mtm`, `.pnl` | Scenario by original holding; reference-currency value and change from the observed mark. |
| `summaries[*].portfolio_return` | Currency P&L divided by N, including for zero/negative derivative marks. |
| `factor_exposures`, `factor_betas` | Current reference-currency sensitivity per unit factor log move, and sensitivity divided by N. |
| `response_jacobian`, `response_exposures` | Holding-by-shared-response sensitivities and their aggregated currency amounts. |
| `factor_group_exposures` | Member exposure sums alongside sensitivities to the declared split bump. |
| `Annualised portfolio risk` | Total/systematic/residual model vol, currency vol, variance shares and additive Euler allocations. |
| `Factor Euler volatility`, `Family Euler volatility` | Signed contributions in annual volatility units. |
| `Holding factor Euler volatility` | Original-holding allocations of each factor's Euler contribution. |
| `Unit response risk`, `Loading aggregates` | Standalone fitted-response risk and full-denominator aggregate rows. |
| `historical_ranking`, `historical_coverage` | Exact P&L ranking and the inclusion/exclusion reason for each supplied month. |
| `attribution[*]` | Factor components plus the nonlinear payoff adjustment, reconciling to currency P&L. |
| `positions`, `leg_terms` | Source marks, intrinsic baselines, constant basis offsets, payoff coverage and vanilla terms. |
| `Grid polynomial regressions` | Linear/quadratic coefficients, order (always 2) and uncentered R-squared. The cubic column is retained as zero for export compatibility. |
| `Grid regression confidence bands` | Grid/anchor-indexed fitted mean, mean standard error, pointwise lower/upper OLS confidence bounds, central confidence probability and residual degrees of freedom. Means, errors and bounds use the reporting-denominator return convention. |
| `Grid conditional factor Euler` | Grid/anchor-indexed signed factor and residual contributions, in horizon volatility units; all contributions sum to Total. |
| `Grid conditional family Euler` | The same risk allocated to nonoverlapping factor families; atomic fallback for overlapping groups. |
| `Grid scenario response exposures` | Aggregate local dollar sensitivities by shared response at each grid point; division by the fixed denominator gives the risk weights. |


Currency amounts are not automatically invested cash, executable proceeds or lending
value. The R-squared in the Portfolio/Rest rows is a weighted fit diagnostic, not a
regression of actual portfolio returns. Underlying response volatilities describe unit
risk; the portfolio rows use signed dollar sensitivities divided by the full denominator.
The CSV-to-table mapping, conventions, snapshot dates and SHA-256 artifact hashes
are recorded in `manifest.json`. Existing output directories are rejected.

## Consumer adoption

1. **Load and validate the snapshot.** Reconcile source IDs, signed marks and exact model
   dates. Retain a separate source manifest for quotes, contract terms and fit provenance.
2. **Build the model and registries.** Supply the assigned `RiskModel`, economic factor
   families, actual local quotes, fitted response IDs and required FX conversions. A
   consumer's `optimalportfolios.build_risk_model` adapter is optional; it is not a QIS
   dependency or an additional estimator invoked by this report.
3. **Map source holdings once.** Funded portfolios use DELTA_1. Futures use actual signed
   quantities/multipliers, while a continuous contract can be their fitted response proxy.
   Cash and collateral remain separate funded holdings. Structured accounts can use vanilla
   call/put decompositions plus explicit composite payoffs for remaining terminal features.
4. **Run common scenarios and retain full results.** Requested shocks, grids and complete
   historical vectors all call the same evaluator. Compare zero-shock marks, source totals,
   current Jacobians and representative nonlinear P&L against the source-specific reference.
5. **Supply the application appendix and export.** Pass preformatted reconciliation rows and
   explanatory notes to `StressReportConfig`. Additional plain DataFrames can be attached to
   a copied `report_diagnostics` mapping using `dataclasses.replace`; the generic exporter
   includes them without learning private contract or source-system types.

A composite's original terms should be exported as an application audit table because
`leg_terms` contains only vanilla legs directly attached to holdings. QIS does not introspect
private composite fields. Keep quantity-basis and barrier-state alternatives as separate
portfolios/results when terms are unresolved. Do not label them probability bounds or silently
apply leverage a second time.

Settlement/delivery, accrued fixing paths, coupons, executable close-out, collateral haircuts
and liquidation/credit staircases remain consumer outputs. They can reuse the generic result
but require their own validated inputs. This boundary lets a private account parser and an
open-source strategy use the same public portfolio and report objects.
