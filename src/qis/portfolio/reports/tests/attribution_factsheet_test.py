"""Native attribution tables and opt-in routing across report presets."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import qis
from qis.portfolio.attribution.holdings_factor import AttributionBook
from qis.portfolio.attribution.return_attribution import compute_return_attribution
from qis.portfolio.reports.attribution_factsheet import (
    attribution_tables, generate_attribution_factsheet, take_attribution,
)
from qis.portfolio.reports.config import fetch_default_report_kwargs
from qis.portfolio.reports.tests.holdings_factor_factsheet_test import _report


def _books(n=2):
    dates = pd.date_range('2021-01-31', periods=n+1, freq='ME')

    def book(name, w, fees):
        weights = pd.DataFrame([w]*n, index=dates[:-1], columns=['A', 'B'])
        pnl = pd.DataFrame([[.1, -.1], [-.05, .1]][:n], index=dates[1:], columns=['A', 'B'])*w
        debit = pd.DataFrame({'Fees': fees}, index=dates[1:])
        nav = pd.Series(np.r_[1., (1 + pnl.sum(axis=1) - fees).cumprod()], index=dates, name=name)
        return AttributionBook(nav, weights, instrument_pnl=pnl, costs=debit)

    return book('Fund', [1.1, -.1], .001), book('SAA', [.4, .6], 0.)


def _pair(n=2, **kwargs):
    p, b = _books(n)
    return compute_return_attribution(
        p, benchmark=b, currency='USD', methods=['holdings', 'brinson'],
        groups=pd.Series({'A': 'Growth ' * 20, 'B': 'Bonds'}), **kwargs)


@pytest.mark.parametrize('n', [1, 2])
def test_native_and_linked_effects_and_offline_guides(n, tmp_path):
    result = _pair(n)
    p, b = _books(n)
    tables = attribution_tables(result)
    net = (p.nav - b.nav).iloc[1:]
    gross = ((1 + p.instrument_pnl.sum(axis=1)).cumprod()
             - (1 + b.instrument_pnl.sum(axis=1)).cumprod())
    for method, target in [('Holdings', net), ('Brinson', gross)]:
        np.testing.assert_allclose(tables[method+' increments'].sum(axis=1).cumsum(), target)
        assert tables[method+' returns'].index.equals(target.index)
    assert tables['Holdings increments'].iloc[0].Fees == pytest.approx(-.001)
    assert tables['Holdings increments'].iloc[0].B == pytest.approx(.07)
    pages = generate_attribution_factsheet(result, offline_directory=tmp_path)
    try:
        assert len(pages) == 2
        assert bool(pages[1].axes) == (n > 1)
        for page in pages:
            page.canvas.draw()
            online, offline = [t.get_url() for t in page.texts if t.get_url()]
            assert '/stable/' in online and '#' in online
            path, topic = offline.split('#')
            assert f'id="{topic}"' in (tmp_path/path).read_text(encoding='utf-8')
    finally:
        for page in pages:
            plt.close(page)


@pytest.mark.parametrize('n_groups', [2, 30])
def test_brinson_column_layout_is_independent_of_group_count(n_groups):
    p, b = _books(1)
    matrix = pd.DataFrame(np.full((2, n_groups), 1/n_groups), index=['A', 'B'],
                          columns=[f'Group {i}' for i in range(n_groups)])
    result = compute_return_attribution(p, benchmark=b, currency='USD', methods=['brinson'],
                                        lookthrough_matrix=matrix)
    page, = generate_attribution_factsheet(result)
    try:
        page.canvas.draw()
        headers = [t for t in page.texts
                   if t.get_text() in ('Allocation', 'Selection', 'Interaction', 'Active')]
        boxes = [t.get_window_extent() for t in headers[-4:]]
        assert len(boxes) == 4
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
        assert boxes[-1].x1 < page.bbox.x1
    finally:
        plt.close(page)


def test_missing_inputs_do_not_turn_into_zero_or_an_implied_book():
    p, b = _books()
    with pytest.raises(ValueError, match='instrument'):
        compute_return_attribution(p.nav, methods=['holdings'], currency='USD')
    with pytest.raises(ValueError, match='group'):
        compute_return_attribution(p, benchmark=b, methods=['brinson'], currency='USD')
    p.instrument_pnl.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match='missing'):
        compute_return_attribution(p, methods=['holdings'], currency='USD')


def test_return_only_hac_and_preset(tmp_path):
    dates = pd.date_range('2001-01-31', periods=97, freq='ME')
    x = pd.DataFrame(np.random.default_rng(94).normal(0, .01, (96, 2)),
                     index=dates[1:], columns=['Market', 'Rates'])
    y = .001 + x.Market*.7 - x.Rates*2
    nav = pd.Series(np.r_[1., (1+y).cumprod()], index=dates, name='Fund')
    options = dict(methods=['regression'], currency='EUR',
                   factor_units={'Market': 'simple', 'Rates': 'decimal change'})
    result = compute_return_attribution(nav, factors=x, **options)
    tables = attribution_tables(result)
    np.testing.assert_allclose(tables['Regression coefficients'].Estimate, [.001, .7, -2])
    np.testing.assert_allclose(tables['Regression increments'].sum(axis=1).cumsum(),
                               nav.iloc[1:]-1)
    with pytest.raises(ValueError, match='aligned'):
        compute_return_attribution(nav, factors=x.iloc[1:], **options)
    with pytest.raises(ValueError, match='singular'):
        compute_return_attribution(nav, factors=x.assign(Rates=x.Market), **options)
    with pytest.raises(ValueError, match='NAV'):
        qis.factsheet(nav**2, reporting_frequency='monthly', attribution_report=result)
    figures = qis.factsheet(nav.to_frame().assign(Other=nav**.8), reporting_frequency='monthly',
                            attribution_report=result)
    try:
        assert len(figures) == 2
        assert 'HAC' in ' '.join(t.get_text() for t in figures[-1].texts)
    finally:
        for page in figures:
            plt.close(page)


def test_reuse_four_holdings_factor_pages_and_check_selected_nav():
    model = _report()
    p, b = model.result.portfolio, model.result.benchmark

    def nav(leg, name):
        dates = leg.opening_weights.index[:1].append(leg.returns.index)
        return pd.Series(np.r_[1., (1+leg.returns).cumprod()], index=dates, name=name)

    options = dict(benchmark=nav(b, 'SAA'), methods=['factors'], holdings_factor=model.result,
                   currency='USD', groups=model.asset_groups)
    with pytest.raises(ValueError, match='NAV'):
        compute_return_attribution(nav(p, 'Fund')**2, **options)
    result = compute_return_attribution(nav(p, 'Fund'), **options)
    pd.testing.assert_frame_equal(attribution_tables(result)['Factors increments'],
                                  model.result.active.linked_increments)
    pages = generate_attribution_factsheet(result)
    assert len(pages) == 4
    for page in pages:
        plt.close(page)


def test_base_selection_presets_and_interaction():
    separate = _pair()
    merged = _pair(separate_interaction=False)
    kwargs = fetch_default_report_kwargs(override={'attribution_report': merged})
    p, b = _books()
    with pytest.raises(ValueError, match='base'):
        take_attribution(kwargs.copy(), merged.navs, None, base='Fund')
    with pytest.raises(ValueError, match='NAV'):
        take_attribution(kwargs.copy(), [b.nav, p.nav], None)
    current, _ = take_attribution(kwargs, merged.navs, None, base='SAA')
    assert current is merged and 'attribution_report' not in kwargs
    terms = separate.tables['Brinson increments']
    np.testing.assert_allclose(merged.tables['Brinson increments']['Selection Total'],
                               terms['Selection Total']+terms['Interaction Total'])
    # A funding entry is outside the gross instrument basis and cannot hide a NAV gap.
    funding = pd.DataFrame({'Funding': .0001}, index=p.nav.index[1:])
    book = replace(p, other_contributions=funding)
    result = compute_return_attribution(book, currency='USD', methods=['holdings'])
    np.testing.assert_allclose(result.tables['Holdings returns'].Gap, -.0001, atol=1e-14)


def test_instrument_names_are_display_only_and_require_opt_in():
    result = _pair()
    p, b = _books()
    panels = [qis.PortfolioData(p.nav, instrument_names=pd.Series({'A': 'Fund A'})),
              qis.PortfolioData(b.nav, tickers_to_names_map={'B': 'Bond B'})]
    kwargs = dict(attribution_report=result, use_instrument_names=True,
                  instrument_names={'A': 'Equity A', 'Fees': 'Wrong label'})
    _, options = take_attribution(kwargs, [p.nav, b.nav], None, portfolios=panels)
    assert not kwargs
    before = result.tables['Holdings positions'].copy()
    for enabled in [False, True]:
        pages = generate_attribution_factsheet(
            result, **dict(options, use_instrument_names=enabled))
        try:
            labels = [t.get_text() for t in pages[0].texts]
            assert ('A' in labels and 'B' in labels) == (not enabled)
            assert ('Equity A' in labels and 'Bond B' in labels) == enabled
            assert 'Fees' in labels and 'Wrong label' not in labels
        finally:
            for page in pages:
                plt.close(page)
    pd.testing.assert_frame_equal(before, result.tables['Holdings positions'])


def test_factor_page_names_keep_distinct_holdings_and_fallback():
    model = _report()
    leg = model.result.portfolio
    dates = leg.opening_weights.index[:1].append(leg.returns.index)
    nav = pd.Series(np.r_[1., (1+leg.returns).cumprod()], index=dates, name='Fund')
    result = compute_return_attribution(
        nav, methods=['factors'], currency='USD', groups=model.asset_groups,
        holdings_factor=replace(model.result, benchmark=None, active=None))
    long = 'Global Equity Opportunities and Absolute Return Fund Class A Accumulation USD'
    for mapping, expected in [
        (pd.Series({'A': 'Credit', 'B': 'Credit', 'C': '   '}), ['Credit (A)', 'Credit (B)', 'C']),
        ({'C': pd.NA, 'A': long}, [long, 'B', 'C']),
    ]:
        pages = generate_attribution_factsheet(
            result, use_instrument_names=True, instrument_names=mapping)
        try:
            page = pages[-1]
            page.canvas.draw()
            labels = {t.get_text(): t for t in page.texts}
            for name in expected:
                assert labels[name].get_window_extent().x1 < labels['Weight'].get_window_extent().x0
        finally:
            for page in pages:
                plt.close(page)


def test_cash_addback_and_named_cash_factor_are_distinct():
    dates = pd.date_range('2018-01-31', periods=37, freq='ME')
    factor = pd.Series(np.linspace(-.01, .03, 36), index=dates[1:], name='Cash')
    nav = pd.Series(np.r_[1., (1+.4*factor).cumprod()], index=dates, name='Fund')
    for name, cash in [('Cash', None), ('Rate', factor)]:
        result = compute_return_attribution(
            nav, methods=['regression'], factors=factor.to_frame(name),
            factor_units={name: 'simple'}, cash_returns=cash, span=None, currency='USD')
        np.testing.assert_allclose(result.tables['Regression returns']['Linked gap'], 0.,
                                   atol=1e-14)
        page, = generate_attribution_factsheet(result)
        try:
            strings = [t.get_text() for t in page.texts]
            assert strings.count('Cash') == 1
            assert any(x.startswith('Portfolio' if cash is None else 'Excess') and
                       'simple return' in x for x in strings)
        finally:
            plt.close(page)
