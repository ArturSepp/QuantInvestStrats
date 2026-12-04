"""Reference examples for the Barra bias and Menchero–Li paired variance loss."""
import numpy as np
import pandas as pd
import pytest

from qis.portfolio.risk.covariance_forecast import (
    compare_covariance_forecasts, forecast_portfolio_variances,
)
from qis.portfolio.risk.risk_model import RiskModel


def test_published_half_and_double_volatility_penalties():
    # Section 4, Menchero and Li (2020), p. 100: 1.61 and 0.64.
    dates = pd.date_range('2020-01-31', periods=4, freq='ME')
    returns = pd.DataFrame({'asset': [-1., 1., -1., 1.]}, index=dates)
    forecasts = {k: returns * 0 + vol ** 2 for k, vol in
                 [('true', 1.), ('half', .5), ('double', 2.)]}
    result = compare_covariance_forecasts(returns, forecasts, reference_model='true')
    assert result.summary.loc['half', 'delta_qlike'] == pytest.approx(1.613705639)
    assert result.summary.loc['double', 'delta_qlike'] == pytest.approx(.636294361)
    for model, vol in [('true', 1.), ('half', .5), ('double', 2.)]:
        stats = result.by_portfolio.loc[(model, 'asset')]
        assert stats.bias == pytest.approx(np.sqrt(4 / 3) / vol)
        assert stats.mean_q == pytest.approx(1 + result.summary.loc[model, 'delta_qlike'])


def test_zero_returns_common_coverage_and_paired_date_inference():
    dates = pd.date_range('2020-01-31', periods=4, freq='ME')
    y = pd.DataFrame({'a': [0., 1., 2., np.nan], 'b': [2., 3., 4., 1.]}, index=dates)
    h = pd.DataFrame(1., columns=y.columns, index=dates)
    other = (h * 2).drop(index=dates[3])
    other.loc[dates[1], 'b'] = 0.
    result = compare_covariance_forecasts(y, {'A': h, 'B': other[['b', 'a']]},
                                          reference_model='A', hac_lags=0)
    # Equal portfolio weight within each date, then equal weight over dates.
    r2 = np.array([2., 1., 10.])
    diffs = np.log(2) - r2 / 2
    row = result.summary.loc['B']
    assert (row.n_dates, row.n_matched) == (3, 5)
    assert result.summary.loc['A', 'n_available'] == 7
    assert row.n_available == 5 and row.mean_qlike == pytest.approx(np.mean(np.log(2) + r2 / 2))
    assert row.delta_qlike == pytest.approx(diffs.mean())
    assert row.hac_se == pytest.approx(diffs.std(ddof=1) / np.sqrt(3))
    assert np.isinf(row.mean_q) and np.isfinite(row.delta_qlike)
    assert result.by_portfolio.loc[('B', 'a'), 'bias'] == pytest.approx(1 / np.sqrt(2))
    assert result.by_portfolio.loc[('A', 'b'), 'bias'] == pytest.approx(np.sqrt(2))
    assert not result.observations.query("portfolio == 'b' and date == @dates[1]").matched.any()


def test_origins_apply_shared_opening_weights_and_no_future_covariances():
    dates = pd.date_range('2021-01-31', periods=5, freq='ME')
    cov = pd.DataFrame([[.04, .02], [.02, .09]], index=list('ab'), columns=list('ab'))
    model = RiskModel({dates[1]: cov, dates[3]: cov * 4})
    w = pd.DataFrame([[.5, .5], [1., -1.], [0., 1.]], columns=list('ab'), index=dates[1:4])
    origins = pd.Series(dates[:-1], index=dates[1:])
    out = forecast_portfolio_variances(model, {'p': w[['b', 'a']]}, origins,
                                       variance_scale=1 / 12)
    np.testing.assert_allclose(out.p, np.array([np.nan, .0425, .09, .36]) / 12)
    with pytest.raises(ValueError, match='precede'):
        forecast_portfolio_variances(model, {'p': w}, pd.Series(dates, index=dates))


def test_gaussian_benchmark_and_return_unit_invariance():
    # Normal quantile midpoints approximate E[Q] = 1 + Euler's gamma + log(2).
    from scipy.stats import norm
    n = 4096
    z = norm.ppf((np.arange(n) + .5) / n)
    t = pd.date_range('2000-01-01', periods=n)
    returns = pd.DataFrame({'p': .02 * z}, index=t)
    deltas = []
    for units in (1., 100.):
        h = pd.DataFrame((units * .02) ** 2, index=t, columns=['p'])
        result = compare_covariance_forecasts(units * returns, {'base': h, 'wide': 4 * h},
                                              reference_model='base')
        base = result.summary.loc['base']
        assert base.mean_q == pytest.approx(1 + np.euler_gamma + np.log(2), abs=.001)
        assert base.mean_bias == pytest.approx(1., abs=.001)
        deltas.append(result.summary.loc['wide', 'delta_qlike'])
    assert deltas[0] == pytest.approx(deltas[1], abs=1e-13)


def test_projection_distinguishes_missing_held_and_unheld_assets():
    end = pd.DatetimeIndex(['2022-02-28'])
    start = pd.DatetimeIndex(['2022-01-31'])
    origins = pd.Series(start, index=end)
    matrix = pd.DataFrame([[.04, np.nan], [np.nan, np.nan]], index=list('ab'), columns=list('ab'))
    model = RiskModel({start[0]: matrix})
    cases = {'available': [1., 0., 0.], 'unavailable': [0., 1., 0.], 'outside': [0., 0., 1.]}
    weights = {name: pd.DataFrame([w], index=start, columns=list('abc'))
               for name, w in cases.items()}
    out = forecast_portfolio_variances(model, weights, origins)
    np.testing.assert_allclose(out.iloc[0], [.04, np.nan, np.nan])
