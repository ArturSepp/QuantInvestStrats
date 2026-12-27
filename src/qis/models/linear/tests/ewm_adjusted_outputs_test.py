"""Adjusted EW variance outputs, verified against pandas and direct weighted designs."""

import numpy as np
import pandas as pd
import pytest

from qis.datasets.synthetic import generate_synthetic_universe
from qis.models.linear import auto_corr, ewm, ra_returns
from qis.models.linear.corr_cov_matrix import estimate_rolling_ewma_covar
from qis.perfstats.returns import to_returns


EWMA = ewm.MeanAdjType.EWMA


def _panel():
    return pd.DataFrame(
        np.random.default_rng(42).normal(.02, .1, size=(24, 2)),
        index=pd.date_range('2000-01-05', periods=24, freq='W-WED'), columns=['x', 'y'],
    )


def test_synthetic_weekly_log_variances_at_rebalances():
    prices = generate_synthetic_universe().prices
    returns = to_returns(prices, is_log_returns=True, drop_first=True, freq='W-WED')
    expected = 52. * returns.ewm(span=52).var()
    actual = estimate_rolling_ewma_covar(prices, returns_freq='W-WED', rebalancing_freq='QE')
    for date in pd.to_datetime(['2010-06-30', '2011-04-06', '2025-12-31']):
        np.testing.assert_allclose(np.diag(actual[date]), expected.loc[date], rtol=1e-10, atol=0)


def test_normalised_covariance_keeps_correlation():
    data = _panel()
    prices = np.exp(data.cumsum())
    prices['flat'] = 1.
    raw = to_returns(prices, is_log_returns=True, drop_first=True, freq='W-WED')
    scaled = estimate_rolling_ewma_covar(
        prices, span=7, rebalancing_freq='W-WED', is_apply_vol_normalised_returns=True,
        apply_an_factor=False,
    )
    # Reconstruct the legacy correlation from scaled forecast errors on this complete grid.
    x = raw.iloc[:, :2]
    prior = x.ewm(span=7, adjust=False).mean() - .75 ** np.arange(1, len(x) + 1)[:, None] * (
        x.iloc[0].to_numpy()
    )
    errors = (x - prior) / .75 * np.sqrt(.875)
    norm = errors / np.sqrt(errors.pow(2).ewm(span=7, adjust=False).mean())
    moment = np.zeros((2, 2))
    for date, row in norm.iterrows():
        moment = .75 * moment + .25 * np.outer(row, row)
        vol = np.sqrt(np.diag(moment))
        corr = moment / np.outer(vol, vol)
        marginal = raw.loc[:date].ewm(span=7).std().iloc[-1].to_numpy()
        if date in scaled:
            matrix = scaled[date].to_numpy()
            np.testing.assert_allclose(matrix[:2, :2], corr * np.outer(marginal[:2], marginal[:2]),
                                       atol=1e-14)
            if np.isfinite(marginal[-1]):
                np.testing.assert_array_equal(matrix[-1], 0.)


@pytest.mark.parametrize('policy', list(ewm.NanBackfill))
def test_scalar_column_spans_ignore_seeds(policy):
    data = _panel()
    data.iloc[:5, 1] = np.nan
    data.iloc[10:12, 0] = np.nan
    spans = np.array([4., 9.])
    expected = pd.concat([data.iloc[:, j].ewm(span=span).var()
                          for j, span in enumerate(spans)], axis=1)
    if policy == ewm.NanBackfill.NAN_FILL:
        expected = expected.where(data.notna())
    actual = ewm.compute_ewm_vol(
        data, span=spans, mean_adj_type=EWMA, init_type=ewm.InitType.VAR, init_value=1e4,
        nan_backfill=policy, annualize=True, annualization_factor=52., apply_sqrt=False,
    )
    pd.testing.assert_frame_equal(actual, 52. * expected, atol=1e-13, rtol=0)
    assert ewm.compute_ewm_vol(data.x, span=1, mean_adj_type=EWMA).isna().all()


def test_adjusted_risk_preserves_scale_and_newey_west_ratio():
    data = _panel()
    centred = ewm.compute_rolling_mean_adj(data, span=8)
    legacy = ewm.compute_ewm_vol(centred, span=8, init_value=.02)
    standard, weights, vol = ra_returns.compute_ra_returns(
        data, span=8, mean_adj_type=EWMA, init_value=.02,
    )
    pd.testing.assert_frame_equal(weights, (1. / legacy).shift(), check_exact=True)
    pd.testing.assert_frame_equal(standard, data * weights, check_exact=True)
    pd.testing.assert_frame_equal(vol, data.ewm(span=8).std())
    _, old_ratio = ewm.compute_ewm_newey_west_vol(centred, span=8)
    nw, ratio = ewm.compute_ewm_newey_west_vol(data, span=8, mean_adj_type=EWMA, apply_sqrt=False)
    pd.testing.assert_frame_equal(ratio, old_ratio, check_exact=True)
    pd.testing.assert_frame_equal(nw, data.ewm(span=8).var() * ratio)
    flat, ratio = ewm.compute_ewm_newey_west_vol(data * 0., span=8, mean_adj_type=EWMA)
    assert flat.isna().all().all() and ratio.isna().all().all()


def test_cross_covariance_on_different_calendars():
    data = _panel()
    data.iloc[2:5, 0] = np.nan
    data.iloc[7:10, 1] = np.nan
    result = ewm.compute_ewm_cross_xy(data.x, data.y, span=7, mean_adj_type=EWMA,
                                      warmup_period=3)
    for t, value in enumerate(result):
        a = data.iloc[:t + 1].to_numpy()
        if np.isfinite(a).all(axis=1).sum() <= 3:
            assert np.isnan(value)
            continue
        w = .75 ** np.arange(t, -1, -1)[:, None]
        obs = w * np.isfinite(a)
        mass = obs.sum(axis=0)
        divisor = mass - (obs ** 2).sum(axis=0) / mass
        centre = np.nansum(w * a, axis=0) / mass
        z = np.nan_to_num(a - centre)
        expected = np.sum(w[:, 0] * z[:, 0] * z[:, 1]) / np.sqrt(divisor.prod())
        np.testing.assert_allclose(value, expected, atol=1e-14)


@pytest.mark.parametrize('aggregation', ['mean', 'median'])
def test_lagged_covariance_uses_aligned_observations(aggregation):
    data = _panel()
    matrix = auto_corr.compute_ewm_matrix_autocorr_df(
        data, lag=2, ewm_lambda=.75, aggregation_type=aggregation, is_normalize=False,
    )
    vector = auto_corr.compute_ewm_vector_autocorr_df(data, span=7, lag=2, is_normalize=False)
    aligned = pd.concat([data.shift(2), data], axis=1, ignore_index=True).iloc[2:]
    expected = aligned.ewm(span=7).cov()
    assert matrix.iloc[:3].isna().all().all() and vector.iloc[:3].isna().all().all()
    for date in aligned.index[1:]:
        block = expected.loc[date].to_numpy()[:2, 2:]
        diag = np.diag(block)
        values = ([diag.mean(), (block[0, 1] + block[1, 0]) / 2.] if aggregation == 'mean'
                  else [np.median(diag), np.median(block)])
        np.testing.assert_allclose(matrix.loc[date], values, atol=1e-14)
        np.testing.assert_allclose(vector.loc[date], diag, atol=1e-14)


def test_forecast_diagnostics_keep_fit_and_use_weighted_hat_trace():
    data = _panel()
    data.iloc[7:9, 1] = np.nan
    args = dict(span=7, beta_init_value=.3, annualize=True)
    out = ewm.compute_ewm_beta_alpha_forecast(data.x, data[['y']], mean_adj_type=EWMA, **args)
    centred = ewm.compute_rolling_mean_adj(data, span=7)
    old = ewm.compute_ewm_beta_alpha_forecast(centred.x, centred[['y']], **args)
    for i in (0, 1, 2, 5):
        pd.testing.assert_frame_equal(out[i], old[i], check_exact=True)
    np.testing.assert_allclose(out[3].y, data.x.ewm(span=7).var() * 52.)
    assert out[4].iloc[:2].isna().all().all()
    for t in range(2, len(data)):
        sample = data.iloc[:t + 1]
        w = .75 ** np.arange(t, -1, -1)[sample.notna().all(axis=1)]
        x, y = sample.dropna().to_numpy().T
        design = np.column_stack([np.ones(len(x)), x])
        gram = design.T @ (w[:, None] * design)
        h = np.trace(np.linalg.solve(gram, design.T @ (w[:, None] ** 2 * design)))
        residual = y - out[0].iloc[t, 0] * x
        residual -= np.average(residual, weights=w)
        expected = 52. * (w @ residual ** 2) / (w.sum() - h)
        np.testing.assert_allclose(out[4].iloc[t, 0], expected, atol=1e-13)
