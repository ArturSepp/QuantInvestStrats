"""The executive pages must show the exact same dated QIS calculation."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import qis
from qis.datasets.synthetic import generate_synthetic_prices
from qis.perfstats.config import ReturnTypes
from qis.portfolio.attribution.holdings_factor import (
    AttributionBook, compute_holdings_factor_attribution,
)
from qis.portfolio.attribution.return_explain import compute_return_explain_periods
from qis.portfolio.attribution.return_explain_alignment import compute_return_explain
from qis.portfolio.reports.return_explain_factsheet import generate_return_explain_factsheet


@pytest.fixture(autouse=True)
def _cleanup():
    before = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


def _example(n=72, *, missing=False):
    prices = generate_synthetic_prices(
        start='2018-12-03', end='2024-12-31', apply_quirks=False,
    ).resample('ME').last().iloc[:n+1]
    dates, assets = prices.index, prices.columns
    returns = prices.pct_change(fill_method=None).iloc[1:]

    def book(label, tilt, fee):
        w = np.linspace(.05, .15, len(assets))
        if tilt:
            w = w[::-1]
        weights = pd.DataFrame(np.tile(w, (n, 1)), index=dates[:-1], columns=assets)
        pnl = returns.mul(w, axis=1)
        levels = 100.*np.r_[1., (1.+pnl.sum(axis=1)-fee).cumprod()]
        return AttributionBook(pd.Series(levels, index=dates, name=label), weights,
                               instrument_pnl=pnl,
                               costs=pd.DataFrame({'Fee': fee}, index=dates[1:]))

    p, b = book('Fund', True, .001), book('Base', False, .0002)
    moves = returns[['SEQ_US', 'SBD_TSY']].copy()
    moves.columns = ['Market', 'Yield']
    moves.Yield *= 10000.
    if missing:
        moves.iloc[-1, 1] = np.nan
    load = pd.DataFrame({'Market': .2, 'Yield': .00001}, index=assets)
    model = compute_holdings_factor_attribution(
        p, benchmark=b, asset_returns=returns, factor_returns=moves,
        factor_units={'Market': 'simple return', 'Yield': 'bp'}, currency='USD',
        model_return_type=ReturnTypes.RELATIVE, loadings={dates[0]: load},
        available_at={dates[0]: dates[0]})
    periods = compute_return_explain_periods(
        p, benchmark=b, groups=pd.Series(assets, index=assets), currency='USD',
        horizons=('MTD', '1M', '3M', 'QTD', 'YTD', '12M', '36M', 'inception'),
        custom_baselines={'selected': dates[max(0, n-14)]})
    return compute_return_explain(periods, holdings_factor=model), prices


@pytest.fixture(scope='module')
def case():
    return _example()


def _values(page):
    return {t.get_gid(): t.get_text() for t in page.texts if t.get_gid()}


def test_snapshot_waterfall_and_ranked_remainder(case):
    result, _ = case
    p = result.periods
    first, _ = generate_return_explain_factsheet(
        result, horizons=('1M', 'MTD', 'QTD', '3M', 'YTD', '12M'), top_n=1)
    text = _values(first)
    assert 'MTD:Active net' not in text and '3M:Active net' not in text
    assert text['1M:Active net'] == f"{p.native['Active net'].iloc[-1]*10000:+.2f}"
    pnl = p.holdings['Instrument'].iloc[-1]
    names = [pnl.idxmax(), pnl.idxmin()]
    assert [k[9:] for k in text if k.startswith('position:')][:2] == names
    assert text['position:rest'] == f'{pnl.drop(names).sum()*10000:+.2f}'
    bars = first.axes[1].patches
    effects = p.brinson.iloc[-1].groupby(level=0, sort=False).sum().to_numpy()
    np.testing.assert_allclose([v.get_width() for v in bars[:3]], effects, atol=1e-14)
    np.testing.assert_allclose([v.get_x() for v in bars[:3]], np.r_[0., effects[:2].cumsum()])
    assert bars[-1].get_width() == pytest.approx(p.native['Active net'].iloc[-1])
    assert bars[-2].get_width() == pytest.approx(-.0008)
    assert len(first.axes[0].patches) == 6


def test_history_paths_rebased_at_custom_opening(case):
    result, _ = case
    p = result.periods
    _, page = generate_return_explain_factsheet(result, history='selected')
    assert len(page.axes) == 4
    nav = [leg.nav.iloc[-15:] for leg in (p.portfolio, p.benchmark)]
    target = 100*(nav[0]/nav[0].iloc[0]-nav[1]/nav[1].iloc[0])
    for ax in page.axes:
        lines = [line for line in ax.lines if line.get_gid()]
        assert lines[-1].get_color() == 'black'
        assert pd.DatetimeIndex(lines[-1].get_xdata()).equals(target.index)
        np.testing.assert_allclose(lines[-1].get_ydata(), target, atol=1e-12)
        np.testing.assert_allclose(sum(v.get_ydata() for v in lines[:-1]), target, atol=1e-12)
    line = page.axes[2].lines[0]
    np.testing.assert_allclose(line.get_ydata()[1:], 100*result.linked['selected'][
        'Regression'].Intercept)


def test_ineligible_months_have_separate_effect_and_denominator():
    result, _ = _example(42, missing=True)
    first, last = generate_return_explain_factsheet(result, history='inception')
    assert _values(first)['bar:Regression:Prior alpha'] == 'n/a'
    assert _values(first)['bar:Regression:Unattributed'] == _values(first)['1M:Active net']
    assert _values(last)['count:Regression:Systematic'].endswith('/5')
    assert _values(last)['last:Regression:Residual'] == 'n/a'
    assert len(last.axes[2].patches) == 37
    assert any('5 of 42 fitted' in t.get_text() for t in last.texts)


def test_single_month_adapts_history_and_needs_no_excel_writer(tmp_path, monkeypatch):
    result, _ = _example(n=1)
    for module in ('openpyxl', 'xlsxwriter'):
        monkeypatch.setitem(sys.modules, module, None)
    pages = generate_return_explain_factsheet(result)
    assert len(pages) == 2 and not pages[1].axes
    assert 'History unavailable' in [t.get_text() for t in pages[1].texts]
    file = qis.save_figs_to_pdf(pages, 'snapshot', local_path=str(tmp_path), add_current_date=False)
    assert (tmp_path / 'snapshot.pdf').read_bytes().startswith(b'%PDF')
    assert str(file).endswith('snapshot.pdf')


def test_long_and_duplicate_names_display_only(case):
    result, prices = case
    original = result.periods.holdings.copy()
    labels = dict.fromkeys(prices.columns, 'Identical multi-asset fund ' * 8)
    first, _ = generate_return_explain_factsheet(
        result, use_instrument_names=True, instrument_names=labels, top_n=5)
    texts = [t.get_text() for t in first.texts if t.get_text().startswith('Ident')]
    assert len(texts) >= 2 and len(set(texts)) == len(texts)
    pd.testing.assert_frame_equal(result.periods.holdings, original)
    with pytest.raises(ValueError, match='history'):
        generate_return_explain_factsheet(result, history='absent')
    with pytest.raises(ValueError, match='top_n'):
        generate_return_explain_factsheet(result, top_n=6)


def test_facade_checks_pair_and_omits_duplicate_brinson(case):
    result, prices = case
    books = (result.periods.benchmark, result.periods.portfolio)
    data = [qis.PortfolioData(book.nav, prices=prices,
                              weights=book.opening_weights.reindex(prices.index).ffill())
            for book in books]
    pair = qis.MultiPortfolioData(data, benchmark_prices=prices[['SEQ_US']].rename(
        columns={'SEQ_US': 'Index'}))
    opts = dict(kind='strategy_benchmark', return_explain_report=result,
                add_performance_inference_sheet=False, return_explain_options=dict(history='12M'))
    with pytest.raises(ValueError, match='NAV'):
        qis.factsheet(pair, **opts)
    with pytest.raises(ValueError, match='one attribution'):
        qis.factsheet(pair, attribution_report=object(), **opts)
    pages = qis.factsheet(pair, strategy_idx=1, benchmark_idx=0, **opts)
    assert len(pages) == 3
    assert len(pages[-1].axes[0].lines[0].get_xdata()) == 13
    assert any(t.get_text() == 'Brinson attribution' for t in pages[1].texts)
