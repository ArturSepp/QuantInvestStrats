"""Direct checks of calendar gaps, held positions and per-asset EW risk."""

import numpy as np
import pandas as pd

from qis.models.linear.ewm import MeanAdjType
from qis.portfolio.risk import ewm_covar_risk as risk


def test_portfolio_covariance_uses_lagged_held_assets():
    dates = pd.date_range('2020-01-01', periods=6, freq='B')
    returns = pd.DataFrame({'a': [.1, -.02, .04, .03, -.01, .01],
                            'b': [np.nan, np.nan, np.nan, .1, -.1, .2]}, index=dates)
    weights = pd.DataFrame({'a': [1., 1., .5, .5, 0., 1.],
                            'b': [0., 0., .5, .5, 1., 0.]}, index=dates)
    variance = risk.compute_portfolio_vol(returns, weights, span=7, weight_lag=1,
                                          mean_adj_type=MeanAdjType.EWMA, is_return_vol=False)
    assert variance.iloc[0] == 0.
    np.testing.assert_allclose(variance.iloc[1:3], returns.a.ewm(span=7).var().iloc[1:3])
    assert np.isnan(variance.iloc[3])
    raw = returns.iloc[:5].to_numpy()
    w = .75 ** np.arange(4, -1, -1)[:, None]
    obs = w * np.isfinite(raw)
    mass = obs.sum(axis=0)
    z = np.nan_to_num(raw - np.nansum(w * raw, axis=0) / mass)
    z /= np.sqrt(mass - (obs ** 2).sum(axis=0) / mass)
    np.testing.assert_allclose(variance.iloc[4], w[:, 0] @ (z @ [.5, .5]) ** 2)
    np.testing.assert_allclose(variance.iloc[-1], returns.b.ewm(span=7).var().iloc[-1])


def test_group_var_uses_reference_marginals_and_covariance():
    dates = pd.date_range('2020-01-01', periods=20, freq='B')
    prices = pd.DataFrame(np.exp(np.random.default_rng(4).normal(size=(20, 2)) * .01),
                          index=dates, columns=['a', 'b'])
    weights = pd.DataFrame([[.6, -.4]] * len(dates), index=dates, columns=prices.columns)
    opts = dict(prices=prices, weights=weights, vol_span=7, mean_adj_type=MeanAdjType.EWMA)
    by_asset, total = risk.compute_portfolio_independent_var_by_ac(**opts)
    expected = np.log(prices).diff().ewm(span=7).std() * weights.abs() * risk.VAR99
    pd.testing.assert_frame_equal(by_asset, expected)
    pd.testing.assert_series_equal(total, expected.sum(axis=1))
    correlated = risk.compute_portfolio_correlated_var_by_groups(**opts)
    portfolio = (np.log(prices).diff() @ weights.iloc[0]).ewm(span=7).std()
    np.testing.assert_allclose(correlated.iloc[:, 0], risk.VAR99 * portfolio)
