"""Compare ex-ante portfolio variances with the subsequent returns on matched observations.

The Barra bias is the sample standard deviation of r/sqrt(h). For positive forecast variance
h in holding-period return units, QLIKE is log(h) + r²/h. Its paired differences equal those
of the Menchero Q statistic. Dated differences retain dependence across portfolios.
"""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qis.portfolio.risk.risk_model import RiskModel
from qis.utils.regression import estimate_hac_mean


@dataclass(frozen=True)
class CovarianceForecastComparison:
    """Matched forecast scores and their coverage.

    Attributes:
        observations: One row per realisation date, portfolio and model, including unavailable
            rows, realised return, forecast variance, availability, common mask and scores.
        by_portfolio: Counts, time-series bias, mean Q and QLIKE by model and portfolio.
        by_date: Equal-portfolio scores per date and model, and the paired QLIKE difference.
        summary: Mean scores across dates, mean portfolio bias, coverage and a pointwise
            Bartlett HAC interval for the mean paired loss difference to the reference.
    """

    observations: pd.DataFrame
    by_portfolio: pd.DataFrame
    by_date: pd.DataFrame
    summary: pd.DataFrame


def _check_panel(frame: pd.DataFrame, name: str) -> None:
    if (not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex)
            or frame.index.has_duplicates or frame.index.hasnans or not frame.columns.is_unique
            or frame.columns.hasnans):
        raise ValueError(f'{name} requires unique, nonmissing dates and portfolio or asset labels')
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError(f'{name} requires real values')


def forecast_portfolio_variances(
        model: RiskModel, weights: Mapping[str, pd.DataFrame], forecast_origins: pd.Series, *,
        variance_scale: float = 1.,
) -> pd.DataFrame:
    """Project a covariance history onto supplied dated holdings, h = scale × w'Σw.

    Args:
        model: Dated covariance snapshots, each available by its labelled cutoff.
        weights: Portfolio name to asset weights at each forecast origin. Supply exact opening
            dates, explicit zeros for unheld assets, and active weights for an active return.
        forecast_origins: Series indexed by realisation date with the earlier formation date
            for that return. Choose the latest covariance available at or before formation.
        variance_scale: Positive conversion from covariance units to the holding period,
            e.g. 1/12 for monthly risk from annual covariances under linear variance scaling.

    Returns:
        Holding-period variance by realisation date and portfolio. Missing snapshots or
        opening holdings, nonfinite weights, and unavailable held risk yield NaN.
    """
    if (not isinstance(forecast_origins, pd.Series)
            or not isinstance(forecast_origins.index, pd.DatetimeIndex)
            or forecast_origins.index.has_duplicates or forecast_origins.index.hasnans):
        raise ValueError('forecast_origins requires unique nonmissing realisation dates')
    origins = pd.to_datetime(forecast_origins, errors='raise')
    if origins.isna().any() or not (origins < origins.index).all():
        raise ValueError('each formation date must precede its realisation date')
    if not np.isfinite(variance_scale) or variance_scale <= 0:
        raise ValueError('variance_scale must be finite and positive')
    if not weights:
        raise ValueError('supply at least one portfolio')
    result = pd.DataFrame(np.nan, index=origins.index, columns=list(weights))
    dates = model.dates
    positions = dates.get_indexer(pd.DatetimeIndex(origins), method='pad')
    zero = pd.Series(dtype=float)
    for portfolio, history in weights.items():
        _check_panel(history, 'weights')
        if history.shape[1] == 0:
            raise ValueError('weights must specify at least one asset')
        for (end, origin), pos in zip(origins.items(), positions):
            if pos < 0 or origin not in history.index:
                continue
            row = history.loc[origin].astype(float)
            date = dates[pos]
            if (not np.isfinite(row).all()
                    or row.loc[~row.index.isin(model.covar[date].index)].ne(0).any()):
                continue
            vol = model.compute_tre_at_date(benchmark_weights=zero, portfolio_weights=row,
                                            date=date)
            result.at[end, portfolio] = variance_scale * vol ** 2
    return result


def compare_covariance_forecasts(
        realised_returns: pd.DataFrame, forecast_variances: Mapping[str, pd.DataFrame], *,
        reference_model: str, hac_lags: int = 3, confidence_level: float = .95,
) -> CovarianceForecastComparison:
    """Score covariance models on identical realised portfolio returns and dates.

    Args:
        realised_returns: Holding-period returns or common mean-adjusted innovations,
            indexed by realisation date, with one column per fixed portfolio rule.
        forecast_variances: Model name to positive holding-period variances on those labels.
            Missing forecasts exclude the portfolio-date for all candidates. Extra forecast
            dates are outside the evaluation period. Absolute QLIKE uses natural logarithms.
        reference_model: Model subtracted in each paired difference. Negative favours the
            candidate. The same returns, currency, exposures and horizons must underlie all.
        hac_lags: Bartlett lags for the ordered series of nonempty date-average differences.
        confidence_level: Two-sided normal-reference coverage for each paired comparison.

    Returns:
        Scores, coverage and paired inference. Bias uses ddof=1 within each portfolio.
        Q = u − log(u), u = r²/h, is infinite at a zero return. QLIKE and its difference
        remain finite there. Models share the same finite returns and positive variances.
        The summary gives each nonempty date equal weight and each matched portfolio on
        that date equal weight. Its bias is the arithmetic mean of defined portfolio biases.
        With fewer than two dates the paired interval is missing.

    Raises:
        ValueError: For ambiguous labels, invalid inference settings or a missing reference.
    """
    _check_panel(realised_returns, 'realised_returns')
    if realised_returns.empty or reference_model not in forecast_variances:
        raise ValueError('supply a nonempty return panel and a forecast for the reference_model')
    if (isinstance(hac_lags, (bool, np.bool_)) or not isinstance(hac_lags, (int, np.integer))
            or hac_lags < 0 or not 0 < confidence_level < 1):
        raise ValueError('require nonnegative integer hac_lags and confidence_level in (0, 1)')
    returns = realised_returns.sort_index()
    y = returns.to_numpy(dtype=float, na_value=np.nan).ravel()
    keys = pd.MultiIndex.from_product([returns.index, returns.columns], names=['date', 'portfolio'])
    matrices = {}
    matched = np.isfinite(y)
    for name, forecasts in forecast_variances.items():
        _check_panel(forecasts, 'forecast_variances')
        if not forecasts.columns.isin(returns.columns).all():
            raise ValueError(f'{name} contains portfolios outside realised_returns')
        values = forecasts.reindex_like(returns).to_numpy(dtype=float, na_value=np.nan).ravel()
        matrices[name] = values
        matched &= np.isfinite(values) & (values > 0)

    tables = {}
    ref = matrices[reference_model][matched]
    ref_u = (y[matched] / np.sqrt(ref)) ** 2
    for name, variance in matrices.items():
        h = variance[matched]
        b = y[matched] / np.sqrt(h)
        u = np.square(b)
        table = pd.DataFrame({'realised_return': y, 'variance': variance,
                              'available': np.isfinite(y) & np.isfinite(variance) & (variance > 0),
                              'matched': matched, 'standardised_return': np.nan,
                              'q': np.nan, 'qlike': np.nan, 'delta_qlike': np.nan}, index=keys)
        with np.errstate(divide='ignore'):
            table.loc[matched, ['standardised_return', 'q', 'qlike', 'delta_qlike']] = (
                np.column_stack([b, u - np.log(u), np.log(h) + u,
                                 (np.log(h) - np.log(ref)) + (u - ref_u)]))
        tables[name] = table
    detail = pd.concat(tables, names=['model'])
    by_portfolio = detail.groupby(level=['model', 'portfolio'], sort=False).agg(
        n_available=('available', 'sum'), n_matched=('matched', 'sum'),
        bias=('standardised_return', 'std'), mean_q=('q', 'mean'), mean_qlike=('qlike', 'mean'),
        delta_qlike=('delta_qlike', 'mean'))
    by_date = detail.groupby(level=['model', 'date'], sort=False).agg(
        n_matched=('matched', 'sum'), mean_q=('q', 'mean'), mean_qlike=('qlike', 'mean'),
        delta_qlike=('delta_qlike', 'mean'))
    summary = by_date.groupby(level='model', sort=False).agg(
        n_dates=('mean_qlike', 'count'), n_matched=('n_matched', 'sum'), mean_q=('mean_q', 'mean'),
        mean_qlike=('mean_qlike', 'mean'), delta_qlike=('delta_qlike', 'mean'))
    portfolios = by_portfolio.groupby(level='model', sort=False)
    summary['n_available'] = portfolios.n_available.sum()
    summary['mean_bias'] = portfolios.bias.mean()
    summary[['hac_se', 'ci_lower', 'ci_upper']] = np.nan
    for name in summary.index:
        differences = by_date.loc[name, 'delta_qlike'].dropna()
        if len(differences) < 2:
            continue
        if differences.max() == differences.min():
            interval = (0., differences.iloc[0], differences.iloc[0])
        else:
            fit = estimate_hac_mean(differences, hac_lags=hac_lags,
                                    confidence_level=confidence_level)
            interval = (fit.hac_se, *fit.confidence_interval)
        summary.loc[name, ['hac_se', 'ci_lower', 'ci_upper']] = interval
    return CovarianceForecastComparison(detail.reset_index(), by_portfolio, by_date, summary)
