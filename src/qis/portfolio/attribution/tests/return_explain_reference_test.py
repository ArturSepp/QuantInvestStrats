"""Reference cases for return explain, before adding any new calculation or report mode."""
from inspect import signature

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import qis
from qis.datasets import generate_synthetic_universe
from qis.perfstats.config import ReturnTypes
from qis.portfolio.attribution.holdings_factor import (
    AttributionBook, compute_holdings_factor_attribution,
)
from qis.portfolio.attribution.return_attribution import compute_return_attribution
from qis.portfolio.reports.attribution_factsheet import (
    attribution_tables, generate_attribution_factsheet,
)


def _two_period_pair(fund_fee=0., base_fee=0.):
    """Each asset is its own class. The outperformer switches at the rebalance."""
    dates = pd.date_range('2020-12-31', periods=3, freq='ME')
    returns = pd.DataFrame([[.12, .04], [.04, .12]], index=dates[1:], columns=['A', 'B'])

    def book(name, initial, weights, gross, fee):
        opening = pd.DataFrame(weights, index=dates[:-1], columns=returns.columns)
        # Independent ledger control. Gross fund and base returns are 10% and 8% each month.
        nav = pd.Series(initial * (1 + gross - fee) ** np.arange(3), index=dates, name=name)
        return AttributionBook(
            nav, opening, instrument_pnl=returns * opening.to_numpy(),
            costs=pd.DataFrame({'Fee': fee}, index=dates[1:]))

    fund = book('Fund', 200., [[.75, .25], [.25, .75]], .10, fund_fee)
    base = book('Base', 50., [[.5, .5], [.5, .5]], .08, base_fee)
    return compute_return_attribution(
        fund, benchmark=base, methods=['holdings', 'brinson'], currency='USD',
        groups=pd.Series({'A': 'Growth', 'B': 'Income'})).tables


def test_separate_opening_navs_and_two_period_allocation():
    tables = _two_period_pair()
    for method in ('Holdings', 'Brinson'):
        paths = tables[method+' returns']
        np.testing.assert_allclose(paths.Target, [.02, .02], atol=1e-14, rtol=0)
        np.testing.assert_allclose(paths.Cumulative, [.02, .0436], atol=1e-14, rtol=0)
        np.testing.assert_allclose(paths['Linked gap'], 0., atol=1e-14)
    np.testing.assert_allclose(tables['Holdings Portfolio increments'][['A', 'B']].sum(),
                               [.101, .109], atol=1e-14, rtol=0)
    np.testing.assert_allclose(tables['Brinson increments'].sum(),
                               [.0436, 0., 0.], atol=1e-14, rtol=0)


@pytest.mark.parametrize('fund_fee,base_fee', [(.001, .001), (.002, .0005)])
def test_fee_debits_once_and_gross_brinson_unchanged(fund_fee, base_fee):
    tables = _two_period_pair(fund_fee, base_fee)
    for role, fee in [('Portfolio', fund_fee), ('Benchmark', base_fee)]:
        np.testing.assert_allclose(tables[f'Holdings {role} contributions'].Fee, -fee)
    expected = (1.10 - fund_fee)**2 - (1.08 - base_fee)**2
    net = tables['Holdings increments'].to_numpy().sum()
    gross = tables['Brinson increments'].to_numpy().sum()
    assert net == pytest.approx(expected, abs=1e-14)
    assert gross == pytest.approx(.0436, abs=1e-14)
    if fund_fee == base_fee:
        # Equal dated fees cancel, but both legs compound at lower rates.
        assert net - gross == pytest.approx(-.00004, abs=1e-14)


def test_trade_between_month_ends_preserves_actual_pnl():
    # A rises 10% before sale. Reinvest 110 in B which rises 10% after the trade.
    dates = pd.to_datetime(['2024-01-31', '2024-02-15', '2024-02-29'])
    nav = pd.Series([100., 110., 121.], index=dates, name='Fund')
    weights = pd.DataFrame([[1., 0.], [0., 1.]], index=dates[:-1], columns=['A', 'B'])
    pnl = pd.DataFrame([[.10, 0.], [0., .10]], index=dates[1:], columns=['A', 'B'])
    daily = AttributionBook(nav, weights, instrument_pnl=pnl)
    monthly = AttributionBook(nav.iloc[[0, 2]], weights.iloc[:1],
                              instrument_pnl=pd.DataFrame([[.10, .11]], index=dates[-1:],
                                                          columns=['A', 'B']))
    for book in (daily, monthly):
        result = compute_return_attribution(book, currency='USD', methods=['holdings'])
        linked = result.tables['Holdings increments']
        np.testing.assert_allclose(linked.sum(), [.10, .11], atol=1e-14, rtol=0)
        assert linked.to_numpy().sum() == pytest.approx(.21)


@pytest.fixture(scope='module')
def synthetic_pair():
    """72 monthly intervals, changing equity weight and a deliberately delayed model."""
    prices = generate_synthetic_universe(
        start='2018-12-03', end='2024-12-31', apply_quirks=False,
    ).prices[['SEQ_US', 'SBD_TSY']].resample('ME').last()
    returns = prices.pct_change(fill_method=None).iloc[1:]
    dates = prices.index

    def book(name, level, equity, fee):
        weights = pd.DataFrame({'SEQ_US': equity, 'SBD_TSY': 1. - equity}, index=dates[:-1])
        pnl = returns * weights.to_numpy()
        costs = pd.DataFrame({'Fee': fee}, index=returns.index)
        values = level * np.r_[1., (1. + pnl.sum(axis=1) - fee).cumprod()]
        return AttributionBook(pd.Series(values, index=dates, name=name), weights,
                               instrument_pnl=pnl, costs=costs)

    fund = book('Strategy', 120., np.where(np.arange(len(returns)) % 2, .45, .75), .0005)
    base = book('Reference', 80., .5, .0002)
    moves = returns.rename(columns={'SEQ_US': 'Equity', 'SBD_TSY': 'Rates'})
    units = dict.fromkeys(moves, 'simple return')
    initial = pd.DataFrame(np.eye(2), index=returns.columns, columns=moves.columns)
    model = compute_holdings_factor_attribution(
        fund, benchmark=base, asset_returns=returns, factor_returns=moves,
        loadings={dates[0]: initial, dates[1]: 2. * initial},
        available_at={dates[0]: dates[0], dates[1]: dates[2]}, factor_units=units,
        model_return_type=ReturnTypes.RELATIVE, currency='USD')
    return compute_return_attribution(
        fund, benchmark=base, methods=['holdings', 'brinson', 'regression', 'factors'],
        groups=pd.Series({'SEQ_US': 'Equities', 'SBD_TSY': 'Bonds'}), factors=moves,
        factor_units=units, holdings_factor=model, currency='USD')


def test_opening_exposure_excludes_unreleased_snapshot(synthetic_pair):
    model = synthetic_pair.model
    dates = synthetic_pair.navs.index
    assert model.snapshot_cutoffs.iloc[:3].tolist() == [dates[0], dates[0], dates[1]]
    assert (model.snapshot_releases <= dates[:-1]).all()
    # The second opening still uses beta one. The third uses beta two.
    moves = model.factor_returns.Equity.iloc[:3]
    np.testing.assert_allclose(model.active.contributions.Equity.iloc[:3],
                               moves * [.25, -.05, .50], atol=1e-14, rtol=0)


def test_legacy_regression_is_one_descriptive_joint_fit(synthetic_pair):
    tables = attribution_tables(synthetic_pair)
    assert len(tables) == 68
    nav = synthetic_pair.navs
    returns = nav.pct_change(fill_method=None).iloc[1:]
    y = (returns.Strategy - returns.Reference).to_numpy()
    x = tables['Regression moves'].to_numpy()
    assert x.shape == (72, 2)
    design = np.column_stack([np.ones(len(y)), x])
    root_w = np.sqrt((35. / 37.) ** np.arange(len(y)-1, -1, -1))
    beta = np.linalg.lstsq(design * root_w[:, None], y * root_w, rcond=None)[0]
    fit = tables['Regression fit'].iloc[0]
    assert (fit['N'], fit['Span'], fit['HAC lags']) == (72, 36, 3)
    np.testing.assert_allclose(tables['Regression coefficients'].Estimate, beta,
                               atol=1e-12, rtol=0)
    effects = tables['Regression contributions']
    np.testing.assert_allclose(effects[['Intercept', 'Equity', 'Rates']], design * beta,
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(effects.Residual, y - design @ beta, atol=1e-12, rtol=0)
    rebased = nav.iloc[1:] / nav.iloc[0]
    for method in ('Holdings', 'Regression', 'Factors'):
        linked = tables[method+' increments'].sum(axis=1).cumsum()
        np.testing.assert_allclose(linked, rebased.Strategy - rebased.Reference,
                                   atol=1e-12, rtol=0)


def test_facade_keeps_attribution_opt_in_and_tickers_by_default(synthetic_pair):
    assert signature(qis.factsheet).parameters['reporting_frequency'].default == 'monthly'
    params = signature(generate_attribution_factsheet).parameters
    assert params['use_instrument_names'].default is False
    figures = qis.factsheet(synthetic_pair.navs)
    try:
        assert isinstance(figures, list) and len(figures) == 1
    finally:
        for fig in figures:
            plt.close(fig)
