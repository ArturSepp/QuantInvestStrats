"""Point-in-time monthly regression and four alternative explanations of net active return."""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qis.portfolio.attribution.brinson import _link_effects
from qis.portfolio.attribution.holdings_factor import HoldingsFactorAttribution
from qis.portfolio.attribution.return_attribution import _book, _check_model
from qis.portfolio.attribution.return_explain import ReturnExplainPeriods, _check
from qis.utils.regression import _validate_hac_settings, estimate_hac_regression


@dataclass(frozen=True)
class PriorFactorRegression:
    """Opening estimates and subsequent monthly effects indexed by the explained close.

    Attributes:
        span: EWMA span in retained monthly observations.
        minimum_history: Required prior complete observations before estimation.
        hac_lags: Requested Bartlett lags, capped by the estimator for short fits.
        factor_units: Units per move. Betas are in decimal return per unit.
        factor_moves: Observed moves on the common close grid, with gaps left missing.
        diagnostics: Cutoffs, joint releases, retained counts, fit quality and status.
        sample_dates: Eligible prior closes by explained close, even during warm-up.
        missing_months: Calendar months without a valuation mark.
        coefficients: Prior monthly alpha (Intercept) and joint slopes.
        hac_se: Bartlett-HAC standard errors in coefficient units.
        lower: Pointwise lower 95% bounds for the coefficients.
        upper: Corresponding upper bounds.
        covariance: Full coefficient covariance for each successful fit.
        contributions: Decimal intercept, beta times move, fitted residual and a
            separate Unattributed bucket for returns without a usable explanation.
    """

    span: float
    minimum_history: int
    hac_lags: int
    factor_units: dict[str, str]
    factor_moves: pd.DataFrame
    diagnostics: pd.DataFrame
    sample_dates: dict[pd.Timestamp, pd.DatetimeIndex]
    missing_months: pd.PeriodIndex
    coefficients: pd.DataFrame
    hac_se: pd.DataFrame
    lower: pd.DataFrame
    upper: pd.DataFrame
    covariance: dict[pd.Timestamp, pd.DataFrame]
    contributions: pd.DataFrame


@dataclass(frozen=True)
class ReturnExplain:
    """Four separate explanations of a common net active return.

    Attributes:
        periods: Original books, gross effects, ledger bridge, targets and period labels.
        holdings_factor: Supplied model with its opening vintages, exclusions and coverage.
        regression: Estimates on the full monthly history through the selected close.
        native: Close-dated active effects by method, in decimal simple returns.
        linked: Cumulative contributions by period label and method from each baseline.
        native_gaps: Net active less each method's contributions at every close.
        linked_gaps: Corresponding differences in cumulative wealth by period.
    """

    periods: ReturnExplainPeriods
    holdings_factor: HoldingsFactorAttribution
    regression: PriorFactorRegression
    native: dict[str, pd.DataFrame]
    linked: dict[str, dict[str, pd.DataFrame]]
    native_gaps: pd.DataFrame
    linked_gaps: dict[str, pd.DataFrame]


def _monthly_grid(dates, openings, available_at):
    if (not isinstance(dates, pd.DatetimeIndex) or not isinstance(openings, pd.DatetimeIndex)
            or not len(dates) or dates.hasnans or openings.hasnans or not dates.is_unique
            or not dates.is_monotonic_increasing or not openings[1:].equals(dates[:-1])
            or len(openings) != len(dates) or openings[0] >= dates[0]):
        raise ValueError('Require ordered monthly closes with their preceding openings')
    months = dates.insert(0, openings[0]).tz_localize(None).to_period('M')
    if not months.is_unique:
        raise ValueError('Supply monthly books with one valuation per month')
    missing = pd.period_range(months[0], months[-1], freq='M').difference(months)
    if available_at is None:
        releases = dates
    else:
        if not isinstance(available_at, pd.Series) or not available_at.index.equals(dates):
            raise ValueError('Supply a joint release per close, using NaT if unknown')
        releases = pd.DatetimeIndex(available_at)
        if str(releases.tz) != str(dates.tz) or (releases < dates).any():
            raise ValueError('Require same-zone joint releases at or after each close')
    return releases, np.diff(months.asi8) == 1, missing


def _moves(factors, dates, units):
    names = factors.columns
    if (not len(names) or not names.is_unique or names.hasnans or set(names) != set(units)
            or set(names).intersection({'Intercept', 'Residual', 'Unattributed'})
            or any(not isinstance(v, str) or not v.strip() for v in units.values())):
        raise ValueError('Require unique factor names and matching nonempty factor units')
    if (not isinstance(factors.index, pd.DatetimeIndex) or not factors.index.is_unique
            or not factors.index.isin(dates).all()):
        raise ValueError('Factor moves require unique observations on the monthly closing grid')
    moves = factors.reindex(dates).astype(float)
    if np.isinf(moves).any().any():
        raise ValueError('Infinite factor move')
    return moves


def compute_prior_factor_regression(
        active_returns: pd.Series, *, openings: pd.DatetimeIndex, factor_moves: pd.DataFrame,
        factor_units: Mapping[str, str], available_at: pd.Series | None = None,
        span: float = 36, minimum_history: int = 36, hac_lags: int = 3,
        partial_month: bool = False,
) -> PriorFactorRegression:
    """Explain monthly net active returns with an intercept and prior joint exposures.

    Only completed observations released by the opening enter a fit. EWMA decay and
    Bartlett lags count retained rows. The history expands with no display-window cut.
    The intercept is estimated monthly alpha. Its interval measures estimation uncertainty,
    not the range of subsequent outcomes. No effect or estimate is annualised.

    Args:
        active_returns: Known portfolio less benchmark simple returns at monthly closes.
        openings: Previous valuation marks, including the initial baseline.
        factor_moves: Subsequent factor changes in declared units, indexed by close.
        factor_units: Unit label per factor. No scaling or currency conversion is applied.
        available_at: Latest release across each active return and all its moves, indexed
            by close. NaT excludes that row from history. Default assumes release at close.
        span: Finite EWMA span in months, independent of the minimum history.
        minimum_history: Minimum number of jointly available prior monthly rows.
        hac_lags: Requested Bartlett lag count for the pointwise 95% intervals.
        partial_month: Treat the final interval as unfinished and leave it unattributed.

    Returns:
        Dated estimates, fit diagnostics and additive effects. A multi-month interval,
        missing move or unavailable fit keeps the known return solely in Unattributed.

    Raises:
        ValueError: For invalid grids, release timestamps, moves, units, smoothing or
            lag settings, nonfinite active returns or a discrepancy above 1e-12.
    """
    span = _validate_hac_settings(span, hac_lags, .95)
    if span is None:
        raise ValueError('Require a finite EWMA span')
    if (isinstance(minimum_history, bool) or not isinstance(minimum_history, (int, np.integer))
            or minimum_history < 1):
        raise ValueError('minimum_history must be a positive integer')
    if not isinstance(active_returns, pd.Series) or np.iscomplexobj(active_returns):
        raise ValueError('Require a real active return series')
    active_returns = active_returns.astype(float)
    if not np.isfinite(active_returns).all():
        raise ValueError('Require finite net active returns')
    dates = active_returns.index
    releases, monthly, missing = _monthly_grid(dates, openings, available_at)
    moves = _moves(factor_moves, dates, factor_units)
    complete = moves.notna().all(axis=1).to_numpy()
    usable = monthly & complete
    if partial_month:
        usable[-1] = False
    samples, covariances, records = {}, {}, []
    parameters = ['Intercept', *moves.columns]
    coef = pd.DataFrame(np.nan, index=dates, columns=parameters)
    se, lower, upper = coef.copy(), coef.copy(), coef.copy()
    for i, (date, opening) in enumerate(zip(dates, openings, strict=True)):
        keep = usable & (dates < date) & (releases <= opening)
        sample = dates[keep]
        samples[date] = sample
        n = len(sample)
        # The geometric-series form of Kish N also describes ineligible samples.
        decay = (1. - 2. / (span + 1.)) ** n
        row = {'Opening': opening, 'Joint release': releases[i],
               'Last included': sample[-1] if n else pd.NaT,
               'Last release': releases[keep].max() if n else pd.NaT,
               'N': n, 'Effective N': span * (1. - decay) / (1. + decay),
               'Missing move': not complete[i], 'Calendar gap': not monthly[i],
               'HAC lags': np.nan, 'R squared': np.nan}
        records.append(row)
        if not monthly[i]:
            row['Status'] = 'Calendar gap'
        elif partial_month and i == len(dates)-1:
            row['Status'] = 'Partial month'
        elif not complete[i]:
            row['Status'] = 'Missing factor move'
        elif n < minimum_history:
            row['Status'] = 'Insufficient prior history'
        else:
            try:
                fit = estimate_hac_regression(
                    active_returns.loc[sample], moves.loc[sample], span=span, hac_lags=hac_lags)
            except ValueError as error:
                row['Status'] = str(error)
                continue
            row.update({'Status': 'Fitted', 'Effective N': fit.effective_nobs,
                        'HAC lags': fit.hac_lags, 'R squared': fit.r_squared.iloc[0]})
            coef.loc[date] = fit.coefficients.iloc[:, 0]
            se.loc[date] = fit.hac_se.iloc[:, 0]
            lower.loc[date] = fit.confidence_lower.iloc[:, 0]
            upper.loc[date] = fit.confidence_upper.iloc[:, 0]
            covariances[date] = fit.parameter_covariance.droplevel(0).droplevel(0, axis=1)

    effects = coef.copy()
    effects[moves.columns] = coef[moves.columns] * moves
    effects['Residual'] = active_returns - effects.sum(axis=1, skipna=False)
    effects['Unattributed'] = active_returns.where(coef.Intercept.isna(), 0.)
    _check((active_returns - effects.sum(axis=1)).to_frame('Regression'))
    return PriorFactorRegression(
        span, minimum_history, hac_lags, dict(factor_units), moves,
        pd.DataFrame(records, index=dates), samples, missing, coef, se, lower, upper,
        covariances, effects)


def _validate_model(periods, model):
    p, b = periods.portfolio, periods.benchmark
    navs = pd.concat([p.nav, b.nav], axis=1, sort=False)
    _check_model(model, navs, [_book(p, navs.index), _book(b, navs.index)], periods.currency)
    starts, ends = navs.index[:-1], navs.index[1:]
    moves = model.factor_returns
    if model.active is None or not moves.index.equals(ends):
        raise ValueError('Require active factor attribution and moves on the same closing grid')
    cutoffs, releases = model.snapshot_cutoffs, model.snapshot_releases
    if (not cutoffs.index.equals(starts) or not releases.index.equals(starts)
            or not cutoffs.isna().equals(releases.isna())
            or (cutoffs > starts).any() or (releases > starts).any()):
        raise ValueError('Factor model vintages must be available at the opening')
    for leg in (model.portfolio, model.benchmark, model.active):
        if (not leg.exposures.index.equals(starts) or not leg.contributions.index.equals(ends)
                or set(leg.exposures) != set(moves)
                or not moves.columns.isin(leg.contributions).all()
                or not np.isfinite(leg.contributions).all().all()):
            raise ValueError('Factor model dates or columns do not match the supplied moves')
        # An absent move or snapshot removes coverage for the entire interval.
        covered = moves.notna().all(axis=1) & cutoffs.notna().set_axis(ends)
        product = leg.exposures.set_axis(ends) * moves
        expected = product.where(covered, 0.)
        _check(leg.contributions[moves.columns] - expected)
        assets = leg.asset_contributions.T.groupby(level='component', sort=False).sum().T
        _check(leg.contributions[assets.columns] - assets)
        _check((leg.returns - leg.contributions.sum(axis=1)).to_frame('Factor NAV'))
    difference = model.portfolio.contributions.subtract(
        model.benchmark.contributions, fill_value=0.)
    _check(model.active.contributions - difference)


def _gaps(target, methods):
    gaps = pd.DataFrame({name: target - frame.sum(axis=1) for name, frame in methods.items()})
    _check(gaps)
    return gaps


def compute_return_explain(
        periods: ReturnExplainPeriods, *, holdings_factor: HoldingsFactorAttribution,
        available_at: pd.Series | None = None, span: float = 36, minimum_history: int = 36,
        hac_lags: int = 3,
) -> ReturnExplain:
    """Align four explanations to the same monthly net active NAV returns.

    Each view separately reconciles to portfolio less benchmark. Brinson retains its
    gross wealth basis and the two books' linked net-minus-gross ledger bridge. Regression
    and holdings-based factors share observed moves and units, with independent exposures.
    Only contributions are rebased at a horizon boundary. Estimates keep all prior history.

    Args:
        periods: Monthly books and windows from compute_return_explain_periods.
        holdings_factor: Factor attribution for exactly these books through the same close.
            Supplied coverage, opening vintages and specific returns are preserved.
        available_at: Latest joint release per historical regression row, default at close.
        span: EWMA span on retained monthly observations.
        minimum_history: Complete released prior rows required before the first fit.
        hac_lags: Requested Bartlett lags.

    Returns:
        Dated native and cumulative effects and signed differences to net active returns.

    Raises:
        ValueError: For mismatched books, unavailable opening vintages used in the model,
            invalid inputs or a reconciliation error over 1e-12 in decimal return.
    """
    _validate_model(periods, holdings_factor)
    returns = periods.native
    regression = compute_prior_factor_regression(
        returns['Active net'], openings=periods.portfolio.opening_weights.index,
        factor_moves=holdings_factor.factor_returns, factor_units=holdings_factor.factor_units,
        available_at=available_at, span=span, minimum_history=minimum_history, hac_lags=hac_lags,
        partial_month=periods.partial_month)
    ledger = periods.holdings.drop(columns='Instrument', level=0)
    native = {'Holdings': periods.holdings,
              'Brinson': pd.concat([periods.brinson, ledger], axis=1, sort=False),
              'Regression': regression.contributions,
              'Factors': holdings_factor.active.contributions}
    native_gaps = _gaps(returns['Active net'], native)
    linked, linked_gaps = {}, {}
    # Missing estimates remain NaN in the native view. For linking those months only
    # Unattributed accrues a new effect, even when the known return happens to be zero.
    linkable = {'Regression': regression.contributions.fillna(0.), 'Factors': native['Factors']}
    for label, window in periods.periods.items():
        dates = window.cumulative.index
        views = {'Holdings': window.holdings,
                 'Brinson': pd.concat([window.brinson, window.bridge], axis=1, sort=False)}
        for name, effects in linkable.items():
            views[name] = _link_effects(
                effects.loc[dates], returns.loc[dates, 'Portfolio net'],
                returns.loc[dates, 'Benchmark net']).cumsum()
        linked[label] = views
        linked_gaps[label] = _gaps(window.cumulative['Active net'], views)
    return ReturnExplain(periods, holdings_factor, regression, native, linked,
                         native_gaps, linked_gaps)
