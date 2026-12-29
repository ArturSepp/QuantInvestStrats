"""Check plotted observations, exported matrices and strategy-benchmark routing."""
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import qis
from qis.datasets.synthetic import generate_synthetic_prices
from qis.perfstats.config import ReturnTypes
from qis.portfolio.attribution.holdings_factor import (
    AttributionBook,
    compute_holdings_factor_attribution,
)
from qis.portfolio.reports.holdings_factor_factsheet import (
    HoldingsFactorReport,
    generate_holdings_factor_factsheet,
)


def _report(n=3, incomplete=False, gap=0.):
    dates = pd.date_range('2023-01-31', periods=n+1, freq='ME')
    names = ['A', 'B', 'C']
    returns = pd.DataFrame([[.04, -.02, .01], [.01, .06, .02], [-.02, .01, .03]][:n],
                           index=dates[1:], columns=names)
    moves = pd.DataFrame({'Equity': [.02, .01, -.02][:n], 'Yield': [.003, .002, -.001][:n]},
                         index=dates[1:])
    betas = pd.DataFrame([[1., 0.], [0., -5.], [.2, -2.]], index=names, columns=moves.columns)
    if incomplete:
        betas.loc['B', 'Yield'] = np.nan

    def book(w, cost, delta):
        weights = pd.DataFrame([w]*n, index=dates[:-1], columns=names)
        net = (returns @ w).to_numpy() - cost + delta
        nav = pd.Series(np.r_[1., (1. + net).cumprod()], index=dates)
        return AttributionBook(nav, weights, costs=pd.DataFrame({'Fees': cost}, index=dates[1:]))

    data = compute_holdings_factor_attribution(
        portfolio=book([.7, .4, -.1], .001, gap), benchmark=book([.4, .3, .3], .0002, 0.),
        loadings={dates[0]: betas}, available_at={dates[0]: dates[0]},
        asset_returns=returns, factor_returns=moves, model_return_type=ReturnTypes.RELATIVE,
        factor_units={'Equity': 'simple', 'Yield': 'decimal change'}, currency='USD')
    return HoldingsFactorReport(data, portfolio_name='Fund', benchmark_name='SAA',
                                asset_groups=pd.Series(['Risk', 'Income', 'Income'], index=names))


def _text(page):
    return ' '.join(t.get_text() for t in page.texts)


def test_waterfall_and_paths_match_exported_cells(tmp_path):
    report = replace(_report(), offline_directory=tmp_path)
    tables = report.tables()
    pages = generate_holdings_factor_factsheet(report)
    try:
        assert len(pages) == 4
        for page in pages:
            page.canvas.draw()
            links = [t.get_url() for t in page.texts if t.get_url()]
            assert len(links) == 2
            local = next(url for url in links if not url.startswith('https:'))
            path, topic = local.split('#')
            assert f'id="{topic}"' in (tmp_path/path).read_text(encoding='utf-8')
        a = report.result.active
        expected = a.linked_increments.sum()
        np.testing.assert_allclose(tables['Breakdown']['Active'], expected, atol=1e-14)
        bars = pages[0].axes[0].containers[0]
        np.testing.assert_allclose([b.get_width() for b in bars], expected * 1e4, atol=1e-12)
        assert '+0.300' in _text(pages[0])
        np.testing.assert_allclose(pages[1].axes[0].lines[0].get_ydata(),
                                   report.result.portfolio.exposures.Equity)
        paths = {line.get_label(): line for ax in pages[2].axes for line in ax.lines}
        for column in ['Equity', 'Yield', 'Specific']:
            np.testing.assert_allclose(paths[column].get_ydata(),
                                       a.linked_increments[column].cumsum()*1e4)
        np.testing.assert_allclose(paths['Net'].get_ydata(), a.cumulative_returns.Net * 1e4)
        cells = tables['Assets']
        np.testing.assert_allclose(cells.sum(), expected.reindex(cells.columns), atol=1e-14)
        np.testing.assert_allclose(tables['Groups'].loc['Income'], cells.loc[['B', 'C']].sum())
        pd.testing.assert_frame_equal(tables['Active asset increments'], a.linked_asset_increments)
        assert 'Income' in _text(pages[3]) and 'Fees' in _text(pages[3])
        assert f'{expected.Fees*1e4:+.1f}' in _text(pages[3])
    finally:
        for page in pages:
            plt.close(page)


def test_one_interval_missing_model_and_nav_gap_are_disclosed():
    report = _report(n=1, incomplete=True, gap=.002)
    pages = generate_holdings_factor_factsheet(report)
    try:
        assert len(pages) == 4
        assert 'Move' in _text(pages[0]) and 'NAV gap' in _text(pages[0])
        assert 'Missing loading' in _text(pages[2])
        assert 'NAV gap' in _text(pages[2]) and '+20.0' in _text(pages[2])
        assert 'Net return' in _text(pages[2]) and '+72.0' in _text(pages[2])
        assert '1 fit vintages' not in _text(pages[1])
        assert not pages[1].axes and not pages[2].axes
        assert '+20.0' in _text(pages[0])
        assert 'Outside' in _text(pages[3])
        assert report.tables()['Assets'].at['B', 'Outside model'] == pytest.approx(-.002)
    finally:
        for page in pages:
            plt.close(page)


def test_strategy_benchmark_route_respects_selected_pair():
    history = generate_synthetic_prices(start='2020-01-02', end='2024-12-31', apply_quirks=False)
    prices = history[['SEQ_US', 'SBD_TSY']]
    portfolios = [qis.backtest_model_portfolio(
        prices, pd.DataFrame([w], index=prices.index[:1], columns=prices.columns), ticker=name)
        for w, name in [([.4, .6], 'Ref'), ([.7, .3], 'Fund')]]
    pair = qis.MultiPortfolioData(portfolios, benchmark_prices=history[['SEQ_EM']])
    dates = prices.index
    base = dates[0]
    result = compute_holdings_factor_attribution(
        portfolio=AttributionBook(portfolios[1].nav, portfolios[1].weights.iloc[:-1]),
        benchmark=AttributionBook(portfolios[0].nav, portfolios[0].weights.iloc[:-1]),
        loadings={base: pd.DataFrame({'X': [1., 0.]}, index=prices.columns)},
        available_at={base: base}, factor_units={'X': 'simple'}, currency='USD',
        model_return_type=ReturnTypes.RELATIVE, asset_returns=prices.pct_change().iloc[1:],
        factor_returns=prices.pct_change().iloc[1:, :1].set_axis(['X'], axis=1))
    report = HoldingsFactorReport(result, portfolio_name='Fund', benchmark_name='Ref')
    kwargs = dict(kind='strategy_benchmark', add_performance_inference_sheet=False,
                  add_brinson_attribution=False, holdings_factor_report=report)
    with pytest.raises(ValueError, match='NAV'):
        qis.factsheet(pair, **kwargs)
    pages = qis.factsheet(pair, strategy_idx=1, benchmark_idx=0, **kwargs)
    try:
        assert len(pages) == 5
        assert 'Fund' in _text(pages[1]) and 'Ref' in _text(pages[1])
    finally:
        for page in pages:
            plt.close(page)
