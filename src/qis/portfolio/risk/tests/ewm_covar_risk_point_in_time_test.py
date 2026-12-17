"""Point-in-time EWM portfolio variance and consistent correlated and undiversified VaR.

``compute_portfolio_var_np`` runs S_t = (1 - lambda) r_t r_t' + lambda S_{t-1}. Its seed must
not use observations after t (a full-sample seed is look-ahead), and the requested decay must
apply to every step. The correlated and the undiversified VaR must pair the same weights with
the same covariance, so that sum_i |w_i| sigma_i >= sqrt(w' S w) holds on every date.
"""

import numpy as np
import pandas as pd
import pytest

import qis
from qis.datasets import generate_synthetic_prices
from qis.portfolio.risk.ewm_covar_risk import VAR99


def _returns_and_weights(n_rows: int = 120,
                         n_assets: int = 3,
                         seed: int = 7) -> tuple:
    """Fixed-seed returns and slowly varying weights.

    Args:
        n_rows: number of observations.
        n_assets: number of assets.
        seed: seed of the generator.

    Returns:
        Returns and weights as two (n_rows, n_assets) arrays.
    """
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.01, size=(n_rows, n_assets))
    weights = 0.2 + 0.1 * rng.random(size=(n_rows, n_assets))
    return returns, weights


def _reference_path(returns: np.ndarray,
                    weights: np.ndarray,
                    ewm_lambda: float,
                    seed_covar: np.ndarray = None) -> np.ndarray:
    """Independent loop: w_t' S_t w_t with S_t seeded at ``seed_covar`` (zeros by default).

    Args:
        returns: (T, N) returns.
        weights: (T, N) weights paired with the covariance on the same row.
        ewm_lambda: decay of the recursion.
        seed_covar: covariance before the first row.

    Returns:
        Portfolio variance path.
    """
    state = np.zeros((returns.shape[1], returns.shape[1])) if seed_covar is None else seed_covar
    path = []
    for row, w in zip(returns, weights):
        state = (1.0 - ewm_lambda) * np.outer(row, row) + ewm_lambda * state
        path.append(w @ state @ w)
    return np.array(path)


def test_portfolio_var_np_does_not_use_future_observations() -> None:
    """The estimate on each row is unchanged when later rows are removed."""
    returns, weights = _returns_and_weights()
    full = qis.compute_portfolio_var_np(returns=returns, weights=weights, span=33)
    for n_rows in (1, 10, 60):
        truncated = qis.compute_portfolio_var_np(returns=returns[:n_rows],
                                                 weights=weights[:n_rows], span=33)
        np.testing.assert_allclose(truncated, full[:n_rows], rtol=1e-13, atol=0.0)


@pytest.mark.parametrize('kwargs, ewm_lambda', [
    (dict(span=33), 1.0 - 2.0 / 34.0),
    (dict(ewm_lambda=0.9), 0.9),
    (dict(), 0.94),
])
def test_portfolio_var_np_uses_the_requested_decay_from_a_zero_seed(kwargs: dict,
                                                                    ewm_lambda: float) -> None:
    """The recursion starts from zero and every step uses the requested decay.

    Args:
        kwargs: decay arguments passed to the function.
        ewm_lambda: the decay they imply.
    """
    returns, weights = _returns_and_weights()
    actual = qis.compute_portfolio_var_np(returns=returns, weights=weights, **kwargs)
    np.testing.assert_allclose(actual, _reference_path(returns, weights, ewm_lambda),
                               rtol=1e-12, atol=0.0)


def test_portfolio_var_np_accepts_an_explicit_seed() -> None:
    """``covar0`` seeds the recursion; its weight on row t is lambda^(t+1)."""
    returns, weights = _returns_and_weights()
    seed_covar = np.diag([4e-4, 1e-4, 9e-4])
    actual = qis.compute_portfolio_var_np(returns=returns, weights=weights, ewm_lambda=0.9,
                                          covar0=seed_covar)
    np.testing.assert_allclose(actual, _reference_path(returns, weights, 0.9, seed_covar),
                               rtol=1e-12, atol=0.0)


def test_compute_portfolio_vol_lags_weights_and_honours_span() -> None:
    """The pandas wrapper pairs w_{t-1} with S_t by default and w_t with ``weight_lag=0``."""
    returns, weights = _returns_and_weights()
    index = pd.bdate_range('2024-01-01', periods=returns.shape[0])
    returns_df = pd.DataFrame(returns, index=index, columns=list('abc'))
    weights_df = pd.DataFrame(weights, index=index, columns=list('abc'))
    ewm_lambda = 1.0 - 2.0 / 34.0

    lagged = qis.compute_portfolio_vol(returns=returns_df, weights=weights_df, span=33,
                                       is_return_vol=False)
    lagged_weights = np.vstack([np.zeros((1, 3)), weights[:-1]])
    np.testing.assert_allclose(lagged.to_numpy(),
                               _reference_path(returns, lagged_weights, ewm_lambda),
                               rtol=1e-12, atol=0.0)

    same_date = qis.compute_portfolio_vol(returns=returns_df, weights=weights_df, span=33,
                                          is_return_vol=False, weight_lag=0)
    np.testing.assert_allclose(same_date.to_numpy(),
                               _reference_path(returns, weights, ewm_lambda),
                               rtol=1e-12, atol=0.0)

    with pytest.raises(ValueError, match='weight_lag'):
        qis.compute_portfolio_vol(returns=returns_df, weights=weights_df, weight_lag=-1)


@pytest.mark.parametrize('order', [[3, 2, 1, 0], [1, 3, 0, 2]])
@pytest.mark.parametrize('annual_centered', [False, True])
def test_compute_portfolio_vol_uses_dated_returns_and_lagged_weights(order, annual_centered):
    dates = pd.date_range('2024-01-31', periods=4, freq='ME', tz='UTC', name='date')
    returns = pd.DataFrame({'A': [.1, -.03, .02, -.01], 'B': [-.02, .04, .01, .03]}, index=dates)
    weights = pd.DataFrame({'A': [.6, .8, .1, .5], 'B': [.4, .2, .9, .5]}, index=dates)
    held = weights.shift().fillna(0.).to_numpy()
    observations = returns.to_numpy()
    mean_adj = qis.MeanAdjType.NONE
    if annual_centered:
        mean_adj = qis.MeanAdjType.EXPANDING
        observations = observations - observations.cumsum(axis=0) / np.arange(1, 5)[:, None]
    variance = pd.Series(_reference_path(observations, held, .5), index=dates)
    if annual_centered:
        variance *= 12
    shuffled = weights.iloc[order]
    actual = qis.compute_portfolio_vol(returns.iloc[[2, 0, 3, 1], ::-1], shuffled,
                                       ewm_lambda=.5, is_return_vol=False,
                                       mean_adj_type=mean_adj, annualize=annual_centered)
    pd.testing.assert_series_equal(actual, variance.reindex(shuffled.index))


def test_compute_portfolio_vol_accepts_nullable_returns_and_weights():
    """Nullable gaps retain zero-fill and weights still lag on the dated grid."""
    dates = pd.date_range('2025-01-31', periods=3, freq='ME', tz='UTC', name='date')
    returns = pd.DataFrame({
        'A': pd.array([.1, -.03, .05], dtype='Float64'),
        'B': pd.array([.02, pd.NA, -.01], dtype='Float32'),
    }, index=dates)
    weights = pd.DataFrame([[.6, .4], [pd.NA, .8], [.5, .5]], index=dates,
                           columns=returns.columns, dtype='Float64').iloc[::-1]
    # With decay .5, the lagged positions give monthly variances 0, .001318 and .000064.
    expected = pd.Series([.000768, .015816, 0.0], index=weights.index)
    actual = qis.compute_portfolio_vol(
        returns, weights, ewm_lambda=.5, is_return_vol=False, annualize=True,
    )

    pd.testing.assert_series_equal(actual, expected, rtol=3e-7, atol=1e-12)


@pytest.mark.parametrize('index', [
    pd.Index([2, 0, 1]),
    pd.DatetimeIndex(['2024-01-02', '2024-01-01', '2024-01-02']),
    pd.DatetimeIndex(['2024-01-02', None, '2024-01-01']),
])
def test_compute_portfolio_vol_keeps_positional_inputs_when_dates_are_ambiguous(index):
    returns = pd.DataFrame({'A': [.08, -.02, .04]}, index=index)
    weights = pd.DataFrame({'A': [1., -.5, .25]}, index=index)
    actual = qis.compute_portfolio_vol(returns, weights, ewm_lambda=.5, is_return_vol=False)
    held = np.array([[0.], [1.], [-.5]])
    expected = _reference_path(returns.to_numpy(), held, .5)
    pd.testing.assert_series_equal(actual, pd.Series(expected, index=index))


def test_var_functions_keep_chronological_history_before_a_shuffled_window():
    dates = pd.bdate_range('2024-01-01', periods=5)
    log_returns = np.array([0., .02, -.04, .01, .08])
    prices = pd.DataFrame({'Asset': np.exp(np.cumsum(log_returns))}, index=dates)
    weights = pd.DataFrame({'Asset': [1., .4, -.6, .8, 0.]}, index=dates)
    shuffled = weights.iloc[[3, 0, 4, 2, 1]]
    window = qis.TimePeriod(start=dates[1], end=dates[3])
    # One asset: the correlated VaR, its standalone VaR and the total must coincide.
    variance = _reference_path(log_returns[:, None], weights.to_numpy(), .5)
    wanted = pd.Series(VAR99 * np.sqrt(variance), index=dates).reindex(dates[[3, 2, 1]])
    correlated = qis.compute_portfolio_correlated_var_by_groups(
        prices, shuffled, vol_span=3, time_period=window)
    instruments, total = qis.compute_portfolio_independent_var_by_ac(
        prices, shuffled, vol_span=3, time_period=window)
    pd.testing.assert_frame_equal(correlated, wanted.to_frame('Total VAR'))
    pd.testing.assert_frame_equal(instruments, wanted.to_frame('Asset'))
    pd.testing.assert_series_equal(total, wanted)


@pytest.mark.parametrize('order', [list(range(5)), [3, 0, 4, 2, 1]])
@pytest.mark.parametrize('clipped', [False, True])
def test_var_without_matching_groups_keeps_positional_total(order, clipped):
    dates = pd.bdate_range('2024-01-01', periods=5)
    log_returns = np.array([0., .02, -.04, .01, .08])
    prices = pd.DataFrame({'Asset': np.exp(np.cumsum(log_returns))}, index=dates)
    weights = pd.DataFrame({'Asset': [1., .4, -.6, .8, 0.]}, index=dates)
    variance = _reference_path(log_returns[:, None], weights.to_numpy(), .5)
    wanted = pd.DataFrame({'Asset': VAR99 * np.sqrt(variance)}, index=dates).iloc[order]
    window = qis.TimePeriod(start=dates[1], end=dates[3]) if clipped else None
    if clipped:
        wanted = wanted.loc[wanted.index.isin(dates[1:4])]
    groups = pd.Series({'Unheld': 'Other'})
    instruments, total = qis.compute_portfolio_independent_var_by_ac(
        prices, weights.iloc[order], group_data=groups, vol_span=3, time_period=window)
    pd.testing.assert_frame_equal(instruments, wanted, check_freq=False)
    # With no matching group the native total has positional rows, in instrument report order.
    pd.testing.assert_frame_equal(total, wanted.set_axis(['Total'], axis=1).reset_index(drop=True))
    correlated = qis.compute_portfolio_correlated_var_by_groups(
        prices, weights.iloc[order], group_data=groups, vol_span=3, time_period=window)
    pd.testing.assert_frame_equal(correlated, pd.DataFrame())


def _synthetic_prices_and_switching_weights() -> tuple:
    """Three synthetic instruments with a downward weight switch in mid-sample.

    Returns:
        Prices and business-day weights on the price index.
    """
    tickers = ['SEQ_US', 'SBD_TSY', 'SCM_GLD']
    prices = generate_synthetic_prices(start='2022-01-03', end='2023-06-30',
                                       apply_quirks=False)[tickers]
    weights = pd.DataFrame(np.tile([0.5, 0.3, 0.2], (len(prices.index), 1)),
                           index=prices.index, columns=tickers)
    weights.loc['2022-09-01':, :] = [0.1, 0.1, 0.1]
    return prices, weights


def test_undiversified_var_bounds_correlated_var_on_every_date() -> None:
    """Warm-up days and the weight switch included, sum |w| sigma >= sqrt(w' S w)."""
    prices, weights = _synthetic_prices_and_switching_weights()
    groups = pd.Series(['Risky', 'Defensive', 'Defensive'], index=prices.columns)

    correlated = qis.compute_portfolio_correlated_var_by_groups(
        prices=prices, weights=weights, vol_span=33)['Total VAR']
    _, undiversified = qis.compute_portfolio_independent_var_by_ac(
        prices=prices, weights=weights, vol_span=33)
    assert correlated.index.equals(undiversified.index)
    assert (undiversified - correlated).min() >= -1e-15

    correlated_groups = qis.compute_portfolio_correlated_var_by_groups(
        prices=prices, weights=weights, group_data=groups, vol_span=33)
    _, undiversified_groups = qis.compute_portfolio_independent_var_by_ac(
        prices=prices, weights=weights, group_data=groups, vol_span=33)
    for column in ['Total', 'Risky', 'Defensive']:
        gap = undiversified_groups[column] - correlated_groups[column]
        assert gap.min() >= -1e-15, column


@pytest.mark.parametrize('dtype', ['float64', 'Float64'])
def test_var_functions_share_same_date_weights_and_covariance(dtype) -> None:
    """Both VaR figures on date t use w_t and the zero-seeded EWM covariance through t."""
    prices, weights = _synthetic_prices_and_switching_weights()
    returns = qis.to_returns(prices=prices, freq='B', is_log_returns=True)
    ewm_lambda = 1.0 - 2.0 / 34.0

    state, covars = np.zeros((3, 3)), []
    for row in np.nan_to_num(returns.to_numpy(), nan=0.0):
        state = (1.0 - ewm_lambda) * np.outer(row, row) + ewm_lambda * state
        covars.append(state)
    w = weights.reindex(index=returns.index).to_numpy()
    expected_correlated = np.array([VAR99 * np.sqrt(x @ s @ x) for x, s in zip(w, covars)])
    expected_instruments = VAR99 * np.abs(w) * np.sqrt(np.diagonal(covars, axis1=1, axis2=2))
    expected_undiversified = expected_instruments.sum(axis=1)

    prices, weights = prices.astype(dtype), weights.astype(dtype)
    correlated = qis.compute_portfolio_correlated_var_by_groups(
        prices=prices, weights=weights, vol_span=33)['Total VAR']
    instrument_var, undiversified = qis.compute_portfolio_independent_var_by_ac(
        prices=prices, weights=weights, vol_span=33)
    np.testing.assert_allclose(correlated.to_numpy(), expected_correlated, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(undiversified.to_numpy(dtype=float), expected_undiversified,
                               rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(instrument_var.to_numpy(dtype=float), expected_instruments,
                               rtol=1e-12, atol=1e-18)
    pd.testing.assert_index_equal(instrument_var.index, returns.index)
    pd.testing.assert_index_equal(instrument_var.columns, returns.columns)

    switch = returns.index.get_loc(pd.Timestamp('2022-09-01'))
    np.testing.assert_allclose(w[switch], [0.1, 0.1, 0.1])
    assert correlated.iloc[switch] == pytest.approx(expected_correlated[switch], rel=1e-12)


def test_var_limit_annualises_like_business_day_returns() -> None:
    """The default converts annual volatility to one day with af=252, qis's 'B' factor."""
    weights = np.array([0.5, 0.3, 0.2])
    vols = np.array([0.20, 0.10, 0.15])
    an = qis.get_annualization_factor('B')
    capped = qis.limit_weights_to_max_var_limit(weights=weights, vols=vols,
                                                max_var_limit_bp=100.0)
    np.testing.assert_allclose(capped, [100.0 * np.sqrt(an) / (VAR99 * 1e4 * 0.20), 0.3, 0.2],
                               rtol=1e-12)
    np.testing.assert_allclose(
        capped, qis.limit_weights_to_max_var_limit(weights=weights, vols=vols,
                                                   max_var_limit_bp=100.0,
                                                   annualization_factor=252.0),
        rtol=0.0, atol=0.0)
