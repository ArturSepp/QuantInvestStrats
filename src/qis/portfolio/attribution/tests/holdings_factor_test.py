"""Independent ledger and timing checks for supplied factor return attribution."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qis.perfstats.config import ReturnTypes
from qis.portfolio.attribution.holdings_factor import (
    AttributionBook,
    compute_holdings_factor_attribution,
)


def _inputs():
    dates = pd.date_range('2022-01-31', periods=4, freq='ME')
    assets = ['Stock', 'Bond']
    loadings = pd.DataFrame([[1., 0.], [0., -4.]], index=assets, columns=['Equity', 'Yield'])
    moves = pd.DataFrame({'Equity': [.02, -.1, .05], 'Yield': [.001, .002, -.005]},
                         index=dates[1:])
    returns = pd.DataFrame([[.03, .01], [-.06, .02], [.04, -.02]],
                           index=dates[1:], columns=assets)

    def book(rows):
        weights = pd.DataFrame(rows, index=dates[:-1], columns=assets)
        pnl = np.sum(weights.to_numpy() * returns.to_numpy(), axis=1)
        nav = pd.Series(100 * np.cumprod(np.r_[1., 1. + pnl]), index=dates)
        return AttributionBook(nav, weights)

    return dict(portfolio=book([[.62, .38], [1.2, -.2], [.8, .2]]),
                benchmark=book([[.5, .5], [.4, .6], [.45, .55]]),
                asset_returns=returns, factor_returns=moves,
                loadings={dates[0]: loadings, dates[1]: (2 * loadings).iloc[::-1, ::-1]},
                available_at={dates[0]: dates[0], dates[1]: dates[2]},
                currency='USD', factor_units={'Equity': 'simple', 'Yield': 'decimal change'},
                model_return_type=ReturnTypes.RELATIVE)


def test_lagged_loadings_asset_products_and_independent_wealth_recurrence():
    args = _inputs()
    result = compute_holdings_factor_attribution(**args)
    p, b = args['portfolio'], args['benchmark']
    dates = p.nav.index
    assert result.snapshot_cutoffs.tolist() == [dates[0], dates[0], dates[1]]
    assert result.active.contributions.Equity.iloc[0] == pytest.approx(.0024)
    for leg, weights, target in [
        (result.portfolio, p.opening_weights, p.nav / 100 - 1),
        (result.benchmark, b.opening_weights, b.nav / 100 - 1),
        (result.active, p.opening_weights - b.opening_weights, (p.nav - b.nav) / 100),
    ]:
        # Independently compute each factor from the signed positions. The second fit
        # is delayed, while the short bond position becomes effective immediately.
        scale = np.array([1., 1., 2.])
        equity = weights.Stock.to_numpy() * scale
        duration = -4 * weights.Bond.to_numpy() * scale
        expected = np.column_stack([equity * [.02, -.1, .05], duration * [.001, .002, -.005]])
        np.testing.assert_allclose(leg.exposures, np.column_stack([equity, duration]))
        np.testing.assert_allclose(leg.contributions[['Equity', 'Yield']], expected)
        np.testing.assert_allclose(leg.asset_contributions['Yield']['Bond'], expected[:, 1])
        known = np.sum(weights.to_numpy() * args['asset_returns'].to_numpy(), axis=1)
        np.testing.assert_allclose(leg.contributions.Specific, known - expected.sum(axis=1),
                                   atol=1e-14)
        np.testing.assert_allclose(leg.contributions.sum(axis=1), known, atol=1e-14)
        np.testing.assert_allclose(leg.linked_increments.cumsum().sum(axis=1),
                                   target.iloc[1:], atol=1e-14)
        np.testing.assert_allclose(leg.nav_gap, 0., atol=1e-14)
    path = np.zeros(2)
    for j in range(3):
        path *= b.nav.iloc[j+1] / b.nav.iloc[j]
        path += p.nav.iloc[j] / 100 * expected[j]
        np.testing.assert_allclose(
            result.active.linked_increments[['Equity', 'Yield']].iloc[:j+1].sum(), path)
    args['loadings'][dates[1]] *= 100
    later = compute_holdings_factor_attribution(**args)
    pd.testing.assert_frame_equal(later.active.contributions.iloc[:2],
                                  result.active.contributions.iloc[:2])
    assert later.active.contributions.Equity.iloc[-1] != result.active.contributions.Equity.iloc[-1]


def test_identical_portfolios_cancel_and_optional_benchmark():
    args = _inputs()
    args['benchmark'] = args['portfolio']
    pair = compute_holdings_factor_attribution(**args)
    np.testing.assert_array_equal(pair.active.contributions, 0.)
    np.testing.assert_array_equal(pair.active.linked_increments, 0.)
    assert pair.active.coverage['Gross weight'].eq(0).all()
    del args['benchmark']
    single = compute_holdings_factor_attribution(**args)
    assert single.benchmark is None and single.active is None
    pd.testing.assert_frame_equal(single.portfolio.contributions, pair.portfolio.contributions)


def test_explicit_log_excess_cash_bridge_ledgers_and_unexplained_nav():
    args = _inputs()
    p = args['portfolio']
    r = args['asset_returns']
    cash = pd.Series([.003, .004, .005], index=r.index)
    args.update(model_return_type=ReturnTypes.LOG, cash_returns=cash)
    weights = p.opening_weights.set_axis(r.index)
    pnl = weights * r
    pnl.iloc[0, 0] += .0005
    costs = pd.DataFrame({'Fees': .0002, 'Trading': .0003}, index=r.index)
    other = pd.DataFrame({'Financing': -.0001}, index=r.index)
    net = pnl.sum(axis=1) + other.Financing - costs.sum(axis=1)
    net.iloc[1] += .0007  # Deliberately absent from the supplied ledger.
    args['portfolio'] = AttributionBook(
        pd.Series(np.r_[1., (1. + net).cumprod()], index=p.nav.index),
        p.opening_weights, instrument_pnl=pnl, other_contributions=other, costs=costs)
    result = compute_holdings_factor_attribution(**args)
    leg = result.portfolio
    effects = leg.contributions
    log_total = np.log1p(r)
    model_y = log_total.sub(np.log1p(cash), axis=0)
    np.testing.assert_allclose(effects[['Equity', 'Yield', 'Specific']].sum(axis=1),
                               (weights * model_y).sum(axis=1), atol=1e-14)
    np.testing.assert_allclose(effects.Cash, np.log1p(cash))
    np.testing.assert_allclose(effects['Log to simple'], ((r - log_total) * weights).sum(axis=1))
    np.testing.assert_allclose(effects['Trading and timing'], [.0005, 0., 0.], atol=1e-14)
    np.testing.assert_allclose(effects[['Fees', 'Trading']], -costs)
    np.testing.assert_allclose(leg.gross_returns, net + .0005, atol=1e-14)
    np.testing.assert_allclose(result.active.cumulative_returns.Gross,
                               (1. + net + .0005).cumprod() - args['benchmark'].nav.iloc[1:] / 100)
    np.testing.assert_allclose(leg.nav_gap, [0., .0007, 0.], atol=1e-14)
    gap = .0007 * (1. + net.iloc[0])
    np.testing.assert_allclose(leg.linked_nav_gap, [0., gap, gap], atol=1e-14)
    rb = result.benchmark.returns.iloc[-1]
    np.testing.assert_allclose(result.active.linked_nav_gap,
                               [0., gap, gap * (1. + rb)], atol=1e-14)
    np.testing.assert_allclose(result.active.nav_gap, leg.nav_gap, atol=1e-14)
    np.testing.assert_allclose(result.active.contributions.Trading, -.0003)


def test_uncovered_pnl_no_backfill_no_stale_cells_or_renormalisation():
    args = _inputs()
    p = args['portfolio']
    start, cut, release, _ = p.nav.index
    args['available_at'][start] = cut
    args['loadings'][cut].loc['Bond', 'Yield'] = np.nan
    args['factor_returns'].loc[release, 'Yield'] = np.nan
    result = compute_holdings_factor_attribution(**args)
    assert pd.isna(result.snapshot_cutoffs.iloc[0])
    assert result.exclusions.Bond.tolist() == [
        'No released snapshot', 'Missing factor move', 'Missing loading']
    assert result.specific_returns.Bond.isna().all()
    assert np.isnan(result.specific_returns.Stock.iloc[0])
    leg = result.portfolio
    np.testing.assert_allclose(leg.coverage['Gross weight'], [1., 1.4, 1.])
    np.testing.assert_allclose(leg.coverage['Covered fraction'], [0., 0., .8])
    np.testing.assert_allclose(leg.contributions['Outside model'],
                               [.62*.03 + .38*.01, 1.2*(-.06) - .2*.02, .2*(-.02)])
    np.testing.assert_allclose(leg.contributions.Equity, [0., 0., .8*2*.05])
    np.testing.assert_allclose(leg.nav_gap, 0., atol=1e-14)
    np.testing.assert_allclose(result.active.nav_gap, 0., atol=1e-14)


def test_observed_pnl_required_for_missing_held_return():
    args = _inputs()
    p = args['portfolio']
    r = args['asset_returns']
    args.pop('benchmark')
    pnl = p.opening_weights.set_axis(r.index) * r
    r.iloc[0, 1] = np.nan
    with pytest.raises(ValueError, match='Missing held asset return'):
        compute_holdings_factor_attribution(**args)
    args['portfolio'] = replace(p, instrument_pnl=pnl)
    result = compute_holdings_factor_attribution(**args)
    assert result.exclusions.Bond.iloc[0] == 'Missing asset return'
    assert result.portfolio.contributions['Outside model'].iloc[0] == pytest.approx(.0038)
    np.testing.assert_allclose(result.portfolio.nav_gap, 0., atol=1e-14)


def test_different_universes_one_interval_and_linked_asset_cells():
    args = _inputs()
    p = args['portfolio']
    dates = p.nav.index[:2]
    for name, asset, end in [('portfolio', 'Stock', 103.), ('benchmark', 'Bond', 101.)]:
        args[name] = AttributionBook(pd.Series([100., end], index=dates),
                                     pd.DataFrame({asset: [1.]}, index=dates[:1]))
    for name in ['asset_returns', 'factor_returns']:
        args[name] = args[name].iloc[:1]
    result = compute_holdings_factor_attribution(**args)
    assert result.active.exposures.Yield.iloc[0] == 4.
    assert result.active.linked_asset_increments.sum(axis=1).iloc[0] == pytest.approx(.02)
    assert result.active.cumulative_returns.Net.iloc[0] == pytest.approx(.02)
    np.testing.assert_allclose(result.active.nav_gap, 0., atol=1e-14)


def test_late_older_release_does_not_displace_latest_fit():
    args = _inputs()
    first, second, third, _ = args['portfolio'].nav.index
    args['available_at'] = {first: third, second: second}
    result = compute_holdings_factor_attribution(**args)
    assert pd.isna(result.snapshot_cutoffs.iloc[0])
    assert result.snapshot_cutoffs.iloc[1:].eq(second).all()


@pytest.mark.parametrize('field', [
    'factor_units', 'available_at', 'asset_returns', 'factor_returns', 'weights',
    'loadings', 'nav', 'cash_returns', 'costs', 'ledger', 'model_return_type',
])
def test_inconsistent_inputs_fail_before_linking(field):
    args = _inputs()
    p = args['portfolio']
    dates = p.nav.index
    if field in ('factor_units', 'available_at'):
        args[field].popitem()
    elif field in ('asset_returns', 'factor_returns'):
        args[field] = args[field].iloc[::-1]
    elif field == 'weights':
        args['portfolio'] = replace(p, opening_weights=p.opening_weights.set_axis(dates[1:]))
    elif field == 'loadings':
        args['loadings'][dates[0]].columns = ['Yield', 'Rate']
    elif field == 'nav':
        p.nav.iloc[1] = 0.
    elif field == 'cash_returns':
        args[field] = pd.Series([0., .1, np.nan], index=dates[1:])
    elif field == 'costs':
        args['portfolio'] = replace(p, costs=pd.DataFrame({'Fee': -.1}, index=dates[1:]))
    elif field == 'ledger':
        args['portfolio'] = replace(p, costs=pd.DataFrame({'Specific': .1}, index=dates[1:]))
    else:
        args[field] = ReturnTypes.DIFFERENCE
    with pytest.raises(ValueError):
        compute_holdings_factor_attribution(**args)


def test_named_ledgers_and_consistent_cost_classification():
    args = _inputs()
    p = args['portfolio']
    fees = pd.DataFrame({'Fees': .0002}, index=p.nav.index[1:])
    with pytest.raises(TypeError):
        AttributionBook(p.nav, p.opening_weights, None, fees)
    args['portfolio'] = replace(p, other_contributions=fees)
    args['benchmark'] = replace(args['benchmark'], costs=fees)
    with pytest.raises(ValueError, match='both'):
        compute_holdings_factor_attribution(**args)


@pytest.mark.parametrize('name', ['cash_returns', 'nav'])
def test_nullable_unknown_cash_and_wealth_are_rejected(name):
    args = _inputs()
    p = args['portfolio']
    values = p.nav.astype('Float64')
    values.iloc[1] = pd.NA
    if name == 'nav':
        args['portfolio'] = replace(p, nav=values)
    else:
        args[name] = values.iloc[1:]
    with pytest.raises(ValueError, match='finite'):
        compute_holdings_factor_attribution(**args)
