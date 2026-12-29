"""A common, opt-in appendix for QIS reports and standalone attribution."""
from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from qis.portfolio.attribution.return_attribution import ReturnAttribution
from qis.portfolio.reports.holdings_factor_factsheet import (
    HoldingsFactorReport, STABLE_DOCS, _BLUE, _GOLD, _INK, _LIGHT, _MUTED, _Page, _RULE,
    _TEAL, _fit_name, _guide, _instrument_labels, _line, _number, _short, _sign,
    generate_holdings_factor_factsheet,
)


_TOPICS = [
    ('summary', 'Net return and trading', 'factsheets_and_reporting#performance-costs-and-turnover',
     'The summary uses the actual NAVs. Each total return is ending NAV divided by opening '
     'NAV less one. Active performance is the difference between these returns. Turnover '
     'measures trading activity and the cost panel shows booked trading costs. Separately '
     'charged management fees reduce NAV even when there are no trading costs.'),
    ('holdings', 'Holdings and costs', 'portfolio_backtesting#held-unit-accounting-and-drift',
     'Each position contributes its booked P&amp;L divided by opening NAV. Weights are '
     'arithmetic means of actual opening weights. Costs enter once as negative amounts. '
     'The gap shows the signed difference between NAV return and all supplied entries. '
     'Group totals and instruments are two views of the same contributions.'),
    ('brinson', 'Allocation and selection', 'brinson_attribution#single-period-bhb-effects',
     'Allocation values differences in opening weights at benchmark group returns. '
     'Selection uses benchmark weights times differences in group returns. Interaction '
     'is the remaining active effect. Zero-weight groups have a defined return of zero. '
     'Their P&amp;L remains in the total. These effects explain gross instrument returns.'),
    ('regression', 'Time-series factor regression',
     'factor_and_backtest_significance#means-and-regression-alphas',
     'The joint in-sample fit uses the entire displayed sample. The intercept is a return '
     'per interval. Each coefficient multiplies the observed change in its stated unit. '
     'The residual is the response less the intercept and all factor effects. Pointwise '
     '95% intervals use the Bartlett HAC sandwich. Effective observations equal the squared '
     'sum of regression weights divided by the sum of their squares. Cash is added back '
     'after fitting an excess return. The fit does not represent a historical trading rule.'),
    ('linking', 'How to read the totals', 'brinson_attribution#multiple-periods-frongello-linking',
     'Absolute contributions use prior wealth. For each active effect, grow the prior '
     'linked value by the benchmark gross growth factor and add the current difference '
     'times prior portfolio wealth. The target is the difference between two wealth '
     'paths starting at one. Each method explains a separate view of returns. Never sum '
     'the methods. One basis point is 0.01 percentage point.'),
]


def _factor_report(result, directory=None, names=None):
    labels = result.navs.columns
    assets = result.model.portfolio.opening_weights.columns
    return HoldingsFactorReport(
        result.model, portfolio_name=str(labels[0]),
        benchmark_name=str(labels[1]) if len(labels) == 2 else 'Benchmark',
        asset_labels=_instrument_labels(assets, names) if names else None,
        model_name=result.model_name, asset_groups=result.groups, offline_directory=directory)


def attribution_tables(result: ReturnAttribution) -> dict[str, pd.DataFrame]:
    """Export full-precision frames. Each method includes contributions, increments and returns.

    Args:
        result: Output of compute_return_attribution.

    Returns:
        Named DataFrames including NAVs, diagnostics and all holdings-based factor tables.
    """
    tables = {'NAV': result.navs, **result.tables}
    if result.model is not None:
        tables.update({'Factors '+k: v for k, v in _factor_report(result).tables().items()})
    return tables


def _name_map(*sources):
    """First nonblank name wins. Always look up by ticker, never by position."""
    names = {}
    for source in sources:
        if source is None:
            continue
        if not isinstance(source, (Mapping, pd.Series)):
            raise TypeError('instrument_names must be a ticker mapping or an indexed Series')
        if isinstance(source, pd.Series) and not source.index.is_unique:
            raise ValueError('instrument_names requires unique ticker keys')
        for ticker, name in source.items():
            if isinstance(name, str) and name.strip():
                names.setdefault(ticker, ' '.join(name.split()))
    return names


def take_instrument_names(kwargs, portfolios):
    """Resolve the display flag before forwarding the remaining plot options."""
    enabled = kwargs.pop('use_instrument_names', False)
    override = kwargs.pop('instrument_names', None)
    if not enabled:
        return None
    sources = [source for book in portfolios
               for source in (book.instrument_names, book.tickers_to_names_map)]
    return _name_map(override, *sources)


def take_attribution(kwargs, navs, period, *, base=None, portfolios=()):
    """Consume report options before plot kwargs and check the actual selected returns."""
    report = kwargs.pop('attribution_report', None)
    directory = kwargs.pop('attribution_directory', None)
    if report is None:
        return None, None
    if not isinstance(report, ReturnAttribution):
        raise TypeError('attribution_report requires compute_return_attribution output')
    if kwargs.get('holdings_factor_report') is not None:
        raise ValueError('Use one attribution_report including factors for a combined report')
    if isinstance(navs, pd.DataFrame):
        labels = report.navs.columns
        if not navs.columns.is_unique or not labels.isin(navs.columns).all():
            raise ValueError('Choose the exact named NAV columns for attribution')
        if base is not None and (len(labels) != 2 or labels[1] != base):
            raise ValueError('Attribution benchmark must match the multi-strategy base portfolio')
        if portfolios:
            portfolios = [portfolios[navs.columns.get_loc(name)] for name in labels]
        navs = [navs[name] for name in labels]
    if len(navs) != report.navs.shape[1]:
        raise ValueError('Attribution requires the same number of NAV legs as the selected report')
    for i, nav in enumerate(navs):
        selected = (period.locate(nav) if period is not None else nav).dropna()
        expected = report.navs.iloc[:, i]
        if (not selected.index.equals(expected.index)
                or not np.allclose(selected/selected.iloc[0], expected/expected.iloc[0],
                                   rtol=1e-10, atol=1e-12)):
            raise ValueError('Attribution NAV returns must match the selected legs and period')
    names = take_instrument_names(kwargs, portfolios)
    return report, dict(offline_directory=directory, use_instrument_names=names is not None,
                        instrument_names=names)


def _pp(x):
    return _number(x*100) + '%'


def append_attribution(figures, result, options):
    """Attach the same appendix once after the existing report, including its summary key."""
    directory = options['offline_directory']
    summary = figures[0]
    if summary.get_constrained_layout() and not summary.get_supxlabel():
        navs = result.navs
        returns = navs.iloc[-1]/navs.iloc[0]-1
        label = 'Net    /    ' + '     '.join(
            f'{_short(key, 17)}  {_pp(value)}' for key, value in returns.items())
        if len(returns) == 2:
            label += f'     Active  {_number((returns.iloc[0]-returns.iloc[1])*100)} pp'
        summary.supxlabel(label, fontsize=6, color=_INK, parse_math=False)
        key, _, url, _ = _TOPICS[0]
        summary.text(.02, .008, 'QIS methodology online', fontsize=6, color=_TEAL,
                     url=f'{STABLE_DOCS}/{url.replace("#", ".html#")}')
        if directory:
            guide = _guide(directory, _TOPICS, 'Return attribution')
            summary.text(.98, .008, 'Offline guide', ha='right', fontsize=6,
                         color=_TEAL, url=f'{guide}#{key}')
    figures.extend(generate_attribution_factsheet(result, **options))


class _ReturnPage(_Page):
    def __init__(self, result, topic, title, caption, guide, height=850):
        self.w, self.h = 1200, height
        self.fig = plt.figure(figsize=(self.w/72, height/72), facecolor='white', layout='none')
        dates = result.navs.index
        names = '   /   '.join(_short(s, 36) for s in result.navs)
        key, label, url, _ = next(t for t in _TOPICS if t[0] == topic)
        self.box(0, 0, self.w, 5, _TEAL)
        self.text(36, 30, 'QIS     /     RETURN ATTRIBUTION', 10, _TEAL, bold=True)
        self.text(1164, 30, names, 11, _INK, 'right', True)
        self.text(36, 64, title, 23, bold=True)
        self.text(1164, 64, f'{dates[0]:%d %b %Y}  -  {dates[-1]:%d %b %Y}', 12, _INK, 'right')
        self.text(36, 94, caption, 11, _MUTED)
        self.text(1164, 94, f'{result.currency}    /    {len(dates)-1} interval'
                  + ('s' if len(dates) > 2 else ''), 10, _MUTED, 'right')
        returns = result.tables[topic.capitalize()+' returns']
        p, b = (1+returns.Portfolio).prod()-1, (1+returns.Benchmark).prod()-1
        amounts = [('Portfolio', _pp(p))]
        if len(result.navs.columns) > 1:
            amounts.extend([('Benchmark', _pp(b)), ('Active', _number(100*(p-b))+' pp')])
        amounts.append(('Linked gap', _number(returns['Linked gap'].iloc[-1]*1e4)+' bp'))
        self.box(36, 114, 1128, 42, _LIGHT)
        for i, (role, value) in enumerate(amounts):
            x = 51 + i*1128/len(amounts)
            self.text(x, 135, role, 11, _MUTED)
            self.text(x+113, 135, value, 14, bold=True)
        self.box(36, height-43, 1128, 1, _RULE)
        self.text(36, height-23, 'QIS methodology online', 9, _TEAL,
                  url=f'{STABLE_DOCS}/{url.replace("#", ".html#")}')
        if guide:
            self.text(184, height-23, 'Offline guide', 9, _TEAL, url=f'{guide}#{key}')
        self.text(1164, height-23, label, 9, _MUTED, 'right', True)

    def bar(self, x, y, size, value, scale):
        width = size*value/scale if scale else 0.
        self.box(x+min(width, 0), y-5, abs(width), 10, _sign(value))
        self.box(x-.45, y-10, .9, 20, _MUTED)


def _rank(frame, limit):
    ranked = frame.sort_values('Contribution', key=abs, ascending=False)
    if len(frame) <= limit:
        return list(ranked.iterrows())
    return [*ranked.iloc[:limit].iterrows(),
            (f'Other ({len(frame)-limit})', ranked.iloc[limit:].sum())]


def _holdings(result, guide, names):
    data = result.tables
    positions = data['Holdings positions']
    groups = data.get('Holdings groups')
    ledger = data['Holdings ledger'].sum()
    rows = []
    if groups is not None:
        rows.append(('Asset classes', None))
        rows.extend(_rank(groups, 6))
    rows.append(('Instruments ranked by absolute contribution', None))
    if names:
        positions = positions.set_axis(_instrument_labels(positions.index, names))
    rows.extend(_rank(positions, 9))
    if len(ledger):
        rows.append(('Other entries and costs', None))
        rows.extend((k, pd.Series({'Weight': np.nan, 'Contribution': v}))
                    for k, v in ledger.items())
    page = _ReturnPage(result, 'holdings', 'Which holdings drove the return?',
                       'Net NAV   /   Positions use booked P&L per opening NAV. Group rows '
                       'summarise the same positions. Costs enter once.', guide,
                       height=max(525, 329+len(rows)*25))
    scale = max(abs(row.Contribution) for _, row in rows if row is not None)
    active = 'active ' if len(result.navs.columns) > 1 else ''
    page.text(45, 182, 'Opening positions', 10, bold=True)
    prefix = 'Mean ' if len(result.navs) > 2 else 'Opening '
    page.text(516, 182, prefix+active+'weight', 10, align='right', bold=True)
    page.text(776, 182, 'Linked '+active+'effect', 10, align='center', bold=True)
    page.text(1154, 182, 'Basis points', 10, align='right', bold=True)
    for i, (name, row) in enumerate(rows):
        y = 209+25*i
        if row is None:
            page.strip(y, name)
            continue
        page.text(45, y, _fit_name(name, 389, 10) if names else _short(name, 40), 10)
        if pd.notna(row.Weight):
            page.text(516, y, _pp(row.Weight), 10, align='right')
        page.bar(776, y, 215, row.Contribution, scale)
        page.text(1154, y, _number(row.Contribution*1e4), 10, _sign(row.Contribution),
                  'right', True)
    if active and len(ledger) and len(result.navs) > 2:
        page.text(45, page.h-90, 'Equal fees cancel in the period difference but can still '
                  'reduce the compounded spread by changing both wealth paths.', 10, _MUTED)
    page.text(45, page.h-68, 'The linked gap is NAV performance less all booked contributions. '
              'Use the individual portfolio and benchmark tables for separate cost effects.'
              if active else 'The linked gap is NAV performance less all booked contributions.',
              10, _MUTED)
    return page.fig


def _brinson(result, guide):
    table = result.tables['Brinson summary']
    linked = result.tables['Brinson increments']
    separate = 'Interaction' in table
    caption = 'Gross instrument P&L   /   ' + (
        'Interaction is shown separately.' if separate else 'Selection includes interaction.')
    history = len(linked) > 1
    bottom = 236+28*len(table)
    page = _ReturnPage(result, 'brinson', 'Allocation and selection', caption, guide,
                       height=max(480, bottom + (416 if history else 153)))
    page.strip(185, 'Group effects   /   Linked basis points     •     Opening weights in %')
    page.text(46, 211, 'Group', bold=True)
    if history:
        page.text(403, 211, 'Mean active weight', align='right', bold=True)
    else:
        for x, name in [(260, 'Portfolio'), (337, 'Benchmark'), (403, 'Active wt.')]:
            page.text(x, 211, name, align='right', bold=True)
    effects = table.iloc[:, 4:]
    columns = 423 + 735*np.arange(1, effects.shape[1]+1)/effects.shape[1]
    scale = effects.iloc[:-1].abs().to_numpy().max()
    for x, name in zip(columns, effects):
        page.text(x, 211, str(name).split()[-1], align='right', bold=True)
    for i, (key, row) in enumerate(table.iterrows()):
        y, total = 238+i*28, i == len(table)-1
        if total or i % 2 == 0:
            page.box(36, y-13, 1128, 26, _LIGHT if not total else _RULE)
        page.text(46, y, 'Total' if total else _short(key, 27 if history else 21), bold=total)
        if not history:
            page.text(260, y, _pp(row.iloc[0]), align='right', bold=total)
            page.text(337, y, _pp(row.iloc[1]), align='right', bold=total)
        page.text(403, y, _pp(row.iloc[0]-row.iloc[1]), align='right', bold=total)
        for x, value in zip(columns, row.iloc[4:]):
            if not total:
                page.bar(x-123, y, 46, value, scale)
            page.text(x, y, _number(value*1e4), 10, _sign(round(value*1e4, 1)), 'right', True)
    flagged = result.tables['Brinson zero weight with pnl'].sum().sum()
    page.text(44, bottom+10, f'Zero-weight group returns are set to zero. {flagged} group '
              'observations have zero net weight and nonzero P&L. Fees are excluded.', 10, _MUTED)
    if history:
        page.strip(bottom+47, 'Cumulative linked effects   /   Percentage points')
        ax = page.axes(95, bottom+94, 1044, 215)
        ax.axhline(0, color=_MUTED, lw=.7)
        for name, color in zip(linked, [_TEAL, _BLUE, _GOLD]):
            _line(ax, linked[name].cumsum(), name.split()[0], color)
        _line(ax, linked.sum(axis=1).cumsum(), 'Active', _INK, 2.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1, symbol=''))
        ax.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=4, frameon=False)
    else:
        page.text(44, bottom+48, 'Single interval. The effects use the actual opening weights.',
                  11, bold=True)
    return page.fig


def _regression(result, guide):
    data = result.tables
    coef = data['Regression coefficients']
    linked = data['Regression increments'].sum()
    fit = data['Regression fit'].iloc[0]
    active = len(result.navs.columns) == 2
    add_cash = 'Cash' in linked and 'Cash' not in coef.index
    target = 'Active' if active else 'Excess' if add_cash else 'Portfolio'
    weights = 'Equal weights' if pd.isna(fit.Span) else f'EWMA span {fit.Span:g} observations'
    page = _ReturnPage(result, 'regression', 'Time-series factor regression',
                       f'{target} simple return   /   Descriptive joint fit   /   {weights}',
                       guide, height=max(720, 390+len(linked)*32))
    r2 = _pp(fit['R squared']) if np.isfinite(fit['R squared']) else 'undefined'
    page.strip(185, f'Observations   {fit.N:g}          Effective observations   '
               f'{fit["Effective N"]:.1f}          R²   {r2}          '
               f'Bartlett HAC   {fit["HAC lags"]:g} lags        /        Pointwise 95% intervals')
    for x, label in [(45, 'Component'), (257, 'Input unit'), (533, 'Estimate'),
                     (766, '95% interval'), (999, 'Linked effect'), (1154, 'Basis points')]:
        page.text(x, 219, label, 10, align='left' if x < 500 else 'right', bold=True)
    order = linked.loc[coef.index[1:]].abs().sort_values(ascending=False).index
    keys = [*order, 'Intercept', 'Residual'] + (['Cash'] if add_cash else [])
    slopes = coef.loc[order]
    scales = slopes[['Lower', 'Upper']].abs().max(axis=1).groupby(slopes.Unit).transform('max')
    for i, key in enumerate(keys):
        y = 250+32*i
        if i % 2 == 0:
            page.box(36, y-15, 1128, 30, _LIGHT)
        page.text(45, y, _short(key, 23), 10, bold=key == 'Intercept')
        if key in coef.index:
            row = coef.loc[key]
            page.text(257, y, _short(row.Unit, 20), 10, _MUTED)
            factor = key != 'Intercept'
            fmt = (lambda x: _number(x, 3)) if factor else (lambda x: _number(x*1e4)+' bp')
            page.text(533, y, fmt(row.Estimate), align='right')
            page.text(766, y, f'[{fmt(row.Lower)},  {fmt(row.Upper)}]', align='right')
            if factor:
                # Compare slopes only within the same declared unit.
                step = 40/scales[key] if scales[key] else 0.
                page.box(591, y-10, .8, 20, _MUTED)
                page.box(591+step*row.Lower, y-1, step*(row.Upper-row.Lower), 2, _BLUE)
                page.box(588+step*row.Estimate, y-3, 6, 6, _INK)
        page.bar(925, y, 118, linked[key], linked.abs().max())
        page.text(1154, y, _number(linked[key]*1e4), 10, _sign(linked[key]), 'right', True)
    page.strip(page.h-134, 'Reading the estimates   /   Blue intervals share a scale within '
               'each input unit. The vertical tick marks zero.')
    page.text(45, page.h-104, 'The intercept is measured per interval. Each slope multiplies '
              'one unit of the stated move. The residual excludes the intercept.', 10)
    page.text(45, page.h-77, 'The fit uses the full displayed period. The bars link dated '
              'effects through both wealth paths.' if active else 'The fit uses the full '
              'displayed period. The bars link dated effects using prior wealth.', 10, _MUTED)
    return page.fig


def generate_attribution_factsheet(
        result: ReturnAttribution, *, offline_directory: Path | None = None,
        use_instrument_names: bool = False,
        instrument_names: Mapping | pd.Series | None = None,
) -> list[plt.Figure]:
    """Render each requested method once, in holdings, Brinson, regression, model order.

    Args:
        result: Precomputed return attribution for the exact reporting period.
        offline_directory: Directory beside the PDF for the linked HTML guides.
        use_instrument_names: Display names on holdings and factor detail pages.
        instrument_names: Ticker-to-name mapping or Series indexed by ticker. Blank or
            missing names retain the ticker. Shared names include the ticker in parentheses.

    Returns:
        One figure per selected view and four for a supplied holdings-based factor result.
    """
    names = _name_map(instrument_names) if use_instrument_names else None
    renderers = {'holdings': lambda r, g: _holdings(r, g, names),
                 'brinson': _brinson, 'regression': _regression}
    guide = (_guide(offline_directory, _TOPICS, 'Return attribution')
             if offline_directory and any(m in renderers for m in result.methods) else None)
    pages = [draw(result, guide) for key, draw in renderers.items() if key in result.methods]
    if result.model is not None:
        factor_report = _factor_report(result, offline_directory, names)
        pages.extend(generate_holdings_factor_factsheet(factor_report))
    return pages
