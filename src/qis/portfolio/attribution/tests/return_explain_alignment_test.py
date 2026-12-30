"""Independent controls for prior monthly estimates and four-way return reconciliation."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qis.datasets import generate_synthetic_universe
from qis.perfstats.config import ReturnTypes
from qis.portfolio.attribution.holdings_factor import (
    AttributionBook, compute_holdings_factor_attribution,
)
from qis.portfolio.attribution.return_explain import compute_return_explain_periods
from qis.portfolio.attribution.return_explain_alignment import (
    compute_prior_factor_regression, compute_return_explain,
)


@pytest.fixture(scope='module')
def market():
    prices = generate_synthetic_universe(
        start='2018-12-03', end='2024-12-31', apply_quirks=False,
    ).prices[['SEQ_US', 'SBD_TSY', 'SCM_GLD']].resample('ME').last()
    returns = prices.pct_change(fill_method=None).iloc[1:]
    moves = pd.DataFrame({'Market': returns.SEQ_US, 'Rates': returns.SBD_TSY * 10000.})
    y = .001 + .3*moves.Market - .00002*moves.Rates + .1*returns.SCM_GLD
    return prices.index, returns, moves, y


def _fit(data, *, y=None, moves=None, **options):
    dates, _, factors, active = data
    return compute_prior_factor_regression(
        active if y is None else y, openings=dates[:-1],
        factor_moves=factors if moves is None else moves,
        factor_units={'Market': 'simple return', 'Rates': 'bp'}, **options)


def _reference(moves, response, span, lags):
    """Solve the weighted model by SVD and use the full Bartlett kernel matrix."""
    x = np.column_stack([np.ones(len(moves)), moves])
    n, k = x.shape
    w = ((span-1.)/(span+1.)) ** np.arange(n-1, -1, -1)
    z = np.sqrt(w[:, None]) * x
    beta = np.linalg.lstsq(z, np.sqrt(w)*response, rcond=None)[0]
    score = x * (w * (response-x @ beta))[:, None]
    kernel = np.maximum(1. - np.abs(np.subtract.outer(np.arange(n), np.arange(n)))/(lags+1), 0.)
    inv = np.linalg.pinv(z)
    bread = inv @ inv.T
    cov = bread @ (score.T @ kernel @ score) @ bread * n/(n-k)
    return beta, cov, w.sum()**2 / (w @ w)


def test_prior_ewma_joint_fit_and_full_covariance(market):
    _, _, moves, y = market
    result = _fit(market)
    assert result.minimum_history == result.span == 36
    assert result.hac_lags == 3
    assert result.coefficients.iloc[:36].isna().all().all()
    assert result.coefficients.iloc[36:].notna().all().all()
    for i in (36, 52, 71):
        date = y.index[i]
        beta, cov, effective = _reference(moves.iloc[:i], y.iloc[:i].to_numpy(), 36, 3)
        expected_se = np.sqrt(cov.diagonal())
        assert result.sample_dates[date].equals(y.index[:i])
        assert result.diagnostics.loc[date, 'Last included'] == y.index[i-1]
        assert result.diagnostics.loc[date, 'Effective N'] == pytest.approx(effective)
        np.testing.assert_allclose(result.coefficients.loc[date], beta, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(result.covariance[date], cov, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(result.lower.loc[date], beta-1.95996398454*expected_se,
                                   atol=1e-12, rtol=0.)
        np.testing.assert_allclose(result.upper.loc[date], beta+1.95996398454*expected_se,
                                   atol=1e-12, rtol=0.)
        row = result.contributions.loc[date]
        np.testing.assert_allclose(row[['Market', 'Rates']], beta[1:]*moves.loc[date], atol=1e-12)
        assert row.Intercept == pytest.approx(beta[0])


def test_response_and_move_shocks_have_no_effect_on_the_opening_fit(market):
    _, _, moves, y = market
    original = _fit(market)
    changed_y, changed_moves = y.copy(), moves.copy()
    changed_y.iloc[44:] += .03
    changed_moves.iloc[44:, 0] -= .10
    changed = _fit(market, y=changed_y, moves=changed_moves)
    for attr in ('coefficients', 'lower', 'upper'):
        pd.testing.assert_frame_equal(getattr(original, attr).iloc[:45],
                                      getattr(changed, attr).iloc[:45])
    pd.testing.assert_frame_equal(original.contributions.iloc[:44], changed.contributions.iloc[:44])
    assert abs(original.coefficients.iloc[45, 0] - changed.coefficients.iloc[45, 0]) > 1e-6
    assert changed.contributions.iloc[44].Market != original.contributions.iloc[44].Market


def test_late_releases_unknown_release_and_retained_row_decay(market):
    _, _, moves, y = market
    released = y.index.to_series()
    released.iloc[39] = y.index[42]
    released.iloc[37] = pd.NaT
    fit = _fit(market, available_at=released, span=18, minimum_history=24, hac_lags=1)
    assert fit.coefficients.iloc[24].notna().all()
    assert fit.diagnostics.iloc[42]['Last release'] == y.index[41]
    assert y.index[39] not in fit.sample_dates[y.index[42]]
    assert y.index[39] in fit.sample_dates[y.index[43]]
    assert y.index[37] not in fit.sample_dates[y.index[-1]]
    retained = y.index[:42].delete([37, 39])
    assert fit.sample_dates[y.index[42]].equals(retained)
    beta, cov, _ = _reference(moves.loc[retained], y.loc[retained].to_numpy(), 18, 1)
    np.testing.assert_allclose(fit.coefficients.iloc[42], beta, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(fit.covariance[y.index[42]], cov, atol=1e-12, rtol=0.)
    shocked = y.copy()
    shocked.iloc[39] += 1.
    later = _fit(market, y=shocked, available_at=released, span=18, minimum_history=24,
                 hac_lags=1)
    pd.testing.assert_frame_equal(later.coefficients.iloc[:43], fit.coefficients.iloc[:43])


def test_missing_move_calendar_gap_and_unavailable_bucket(market):
    dates, returns, moves, y = market
    missing = y.index[41]
    result = _fit(market, moves=moves.drop(missing))
    assert result.coefficients.loc[missing].isna().all()
    assert pd.isna(result.contributions.loc[missing].Residual)
    assert result.contributions.loc[missing].Unattributed == y.loc[missing]
    assert missing not in result.sample_dates[y.index[-1]]
    assert result.contributions.iloc[42].Unattributed == 0.
    np.testing.assert_allclose(result.contributions.sum(axis=1), y, atol=1e-14, rtol=0.)
    # No monthly observation exists between the two marks straddling the gap.
    shorter = (dates.delete(42), returns, moves.drop(missing), y.drop(missing))
    gap = _fit(shorter)
    assert gap.missing_months.equals(pd.PeriodIndex([missing], freq='M'))
    assert gap.contributions.loc[y.index[42]].Unattributed == y.iloc[42]
    assert y.index[42] not in gap.sample_dates[y.index[-1]]


def test_partial_close_and_insufficient_degrees_of_freedom(market):
    _, _, _, y = market
    result = _fit(market, partial_month=True, minimum_history=2)
    assert 'more than 3' in result.diagnostics.iloc[3].Status
    assert result.diagnostics.iloc[4].Status == 'Fitted'
    assert result.diagnostics.iloc[-1].Status == 'Partial month'
    assert result.coefficients.iloc[-1].isna().all()
    assert result.contributions.Unattributed.iloc[-1] == y.iloc[-1]
    with pytest.raises(ValueError, match='release'):
        _fit(market, available_at=y.index.to_series() - pd.Timedelta(days=1))
    with pytest.raises(ValueError, match='minimum_history'):
        _fit(market, minimum_history=0)


def test_ineligible_fits_never_fall_back_to_full_sample(market):
    _, _, moves, y = market
    for fit, reason in [
            (_fit(market, moves=moves.assign(Rates=2*moves.Market)), 'singular'),
            (_fit(market, span=2), 'effective'),
            (_fit(market, minimum_history=80), 'history')]:
        assert reason in fit.diagnostics.iloc[-1].Status.lower()
        assert fit.coefficients.isna().all().all() and not fit.covariance
        assert fit.contributions.Residual.isna().all()
        np.testing.assert_array_equal(fit.contributions.Unattributed, y)
    with pytest.raises(ValueError, match='span'):
        _fit(market, span=1)
    with pytest.raises(ValueError, match='units'):
        _fit(market, moves=moves.rename(columns={'Rates': 'Yield'}))
    with pytest.raises(ValueError, match='release'):
        _fit(market, available_at=y.index.to_series().iloc[1:])


def _model_pair(market, *, horizons=('1M', '12M', '36M', 'inception'), missing=False):
    dates, returns, moves, _ = market

    def book(name, equity, fee):
        weights = pd.DataFrame({'SEQ_US': equity, 'SBD_TSY': .8-equity, 'SCM_GLD': .2},
                               index=dates[:-1])
        pnl = returns * weights.to_numpy()
        levels = 100. * np.r_[1., (1.+pnl.sum(axis=1)-fee).cumprod()]
        return AttributionBook(pd.Series(levels, index=dates, name=name), weights,
                               instrument_pnl=pnl,
                               costs=pd.DataFrame({'Fee': fee}, index=dates[1:]))

    p = book('Fund', np.where(np.arange(len(returns)) % 2, .7, .4), .001)
    b = book('Reference', .5, .001)
    load = pd.DataFrame([[.9, 0.], [0., .0001], [.2, .00001]],
                        index=returns.columns, columns=moves.columns)
    factors = moves.copy()
    if missing:
        factors.iloc[43, 1] = np.nan
    model = compute_holdings_factor_attribution(
        p, benchmark=b, currency='USD', asset_returns=returns, factor_returns=factors,
        loadings={dates[0]: load, dates[45]: 2*load},
        available_at={dates[0]: dates[0], dates[45]: dates[47]},
        model_return_type=ReturnTypes.RELATIVE,
        factor_units={'Market': 'simple return', 'Rates': 'bp'})
    periods = compute_return_explain_periods(
        p, benchmark=b, currency='USD', horizons=horizons,
        groups=pd.Series(['Stocks', 'Bonds', 'Metals'], index=returns.columns))
    return periods, model


def test_all_views_rebase_on_same_dates_and_preserve_unavailable_returns(market):
    periods, model = _model_pair(market, missing=True)
    result = compute_return_explain(periods, holdings_factor=model)
    assert result.holdings_factor is model
    assert model.snapshot_cutoffs.iloc[46] == market[0][0]
    assert model.snapshot_cutoffs.iloc[47] == market[0][45]
    assert set(result.native) == {'Holdings', 'Brinson', 'Regression', 'Factors'}
    for frame in result.native.values():
        assert frame.index.equals(periods.native.index)
        np.testing.assert_allclose(frame.sum(axis=1), periods.native['Active net'], atol=1e-12)
    for key, window in periods.periods.items():
        for frame in result.linked[key].values():
            assert frame.index.equals(window.cumulative.index)
            np.testing.assert_allclose(frame.sum(axis=1), window.cumulative['Active net'],
                                       rtol=0., atol=1e-12)
    assert result.native['Regression'].Residual.iloc[:36].isna().all()
    assert pd.isna(result.native['Regression'].Residual.iloc[43])
    assert result.native['Factors']['Outside model'].iloc[43] != 0.
    assert result.linked['inception']['Regression'].Unattributed.iloc[35] == pytest.approx(
        periods.periods['inception'].cumulative['Active net'].iloc[35])
    # A 12-month display must still use the earlier history.
    short, _ = _model_pair(market, horizons=('12M',))
    shown = compute_return_explain(short, holdings_factor=model)
    pd.testing.assert_frame_equal(shown.linked['12M']['Regression'],
                                  result.linked['12M']['Regression'])
    assert shown.regression.diagnostics.iloc[-12]['N'] == 59


def test_reject_wrong_calendar_model_units_and_unreleased_vintage(market):
    periods, model = _model_pair(market)
    late = model.snapshot_releases.copy()
    late.iloc[48] = late.index[49]
    for wrong in [replace(model, snapshot_releases=late),
                  replace(model, factor_returns=model.factor_returns.iloc[1:]),
                  replace(model, currency='EUR'),
                  replace(model, factor_units={'Market': 'simple return'}),
                  replace(model, factor_returns=model.factor_returns*3.)]:
        with pytest.raises(ValueError):
            compute_return_explain(periods, holdings_factor=wrong)
