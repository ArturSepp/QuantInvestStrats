"""Holdings-based factor factsheets from the dated attribution result.

Use generate_holdings_factor_factsheet for standalone figures or pass the same
HoldingsFactorReport as holdings_factor_report to the strategy-benchmark factsheet.
All contribution and linking calculations belong to portfolio.attribution.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath
import numpy as np
import pandas as pd

from qis.plots.derived.signal_documentation import STABLE_DOCS, _install_guide
from qis.portfolio.attribution.holdings_factor import HoldingsFactorAttribution


_INK, _MUTED, _RULE = '#102f46', '#49657a', '#d4dfe5'
_TEAL, _RUST, _BLUE, _GOLD = '#007568', '#bd4736', '#245e9b', '#976009'
_PALE, _LIGHT = '#e4f0f3', '#f4f8fa'
_METHODS = [
    ('returns', 'Return breakdown', 'factor_risk_models#the-linear-factor-model-and-its-covariance',
     'Multiply each opening position by its factor loading and the subsequent factor move. '
     'Specific return is the asset return in model units less the sum of those factor effects. '
     'It includes any intercept. Add back cash for excess models. For a log model add the '
     'difference between the simple and log total returns. Uncovered positions contribute '
     'observed P&amp;L outside the model. Trading and timing records the difference between '
     'observed and implied P&amp;L. Costs enter once as debits.'),
    ('exposures', 'Opening exposures', 'factor_risk_models#point-in-time-use-of-loadings',
     'Use the latest fit released by the opening. Sum weight times loading across covered '
     'holdings without rescaling. Active exposure is portfolio less benchmark. The mean is '
     'the arithmetic mean across openings. Gross coverage divides the absolute weight with '
     'model data by total absolute weight. A flat book has no coverage ratio.'),
    ('linking', 'Cumulative contributions',
     'brinson_attribution#multiple-periods-frongello-linking',
     'Both portfolios start at unit wealth. Multiply absolute contributions by prior wealth. '
     'For each active effect, grow the previous cumulative contribution at the benchmark '
     'return, then add the current portfolio-minus-benchmark effect times prior portfolio '
     'wealth. This Frongello link reconciles to the difference of the two wealth paths. '
     'The NAV gap is the difference still unexplained after all accounting entries.'),
    ('assets', 'Asset detail', 'factor_risk_models#linearmodel-diagnostics-as-implemented',
     'Each cell sums the linked increments for an instrument and a factor. Group rows sum '
     'the underlying instruments. Portfolio-level entries are separate. Mean weight is the '
     'average actual opening allocation. One basis point is 0.01 percentage point. '
     'Totals use unrounded contributions.'),
]


def _guide(directory, methods=_METHODS, heading='Holdings-based return attribution'):
    sections = ''.join(f'<section id="{key}"><h2>{title}</h2><p>{body}</p>'
                       f'<a href="{STABLE_DOCS}/{url.replace("#", ".html#")}">'
                       'QIS methodology online</a></section>' for key, title, url, body in methods)
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<title>QIS | {heading}</title><style>'
            'body{max-width:45em;margin:3em auto;color:#102f46;font:18px/1.6 system-ui}'
            'section{padding:1em 0}section:target{border-top:4px solid #007568}'
            'a{color:#007568}</style>'
            f'<h1>{heading}</h1>'
            f'{sections}<p><a href="https://github.com/ArturSepp/QuantInvestStrats">QIS</a>'
            ' &middot; <a href="https://github.com/ArturSepp/QuantInvestStrats/blob/main/'
            'CITATION.cff">Citation</a></p></html>').encode()
    prefix = 'holdings-factor' if methods is _METHODS else 'return'
    name = f'{prefix}-methods-{sha256(html).hexdigest()[:12]}.html'
    _install_guide(Path(directory) / name, html)
    return name


@dataclass(frozen=True)
class HoldingsFactorReport:
    """Display settings for a computed attribution. No downstream models are required.

    Attributes:
        result: Complete result on the reporting window, including any unreconciled amounts.
        portfolio_name: Display name of the strategy.
        benchmark_name: Display name of the comparison portfolio.
        model_name: Caller-supplied model label.
        asset_groups: Optional classification by asset identifier.
        asset_labels: Optional display names by asset identifier. Missing names use the ID.
        offline_directory: Existing output directory for the companion HTML guide. Use the
            directory where the PDF will be saved to include relative offline links.
    """

    result: HoldingsFactorAttribution
    portfolio_name: str = 'Portfolio'
    benchmark_name: str = 'Benchmark'
    model_name: str = 'Factor model'
    asset_groups: pd.Series | None = None
    asset_labels: pd.Series | None = None
    offline_directory: Path | None = None

    @property
    def legs(self):
        """Ordered portfolio, benchmark and active legs, or just the absolute portfolio."""
        legs = {'Portfolio': self.result.portfolio}
        if self.result.active is not None:
            legs.update(Benchmark=self.result.benchmark, Active=self.result.active)
        return legs

    def validate_pair(self, strategy, benchmark, period):
        """Reject mismatched reporting windows, switched portfolios and stale results."""
        if self.result.active is None:
            raise ValueError('A strategy-benchmark factor report requires both legs')
        for series, leg in [(strategy, self.result.portfolio), (benchmark, self.result.benchmark)]:
            dates = leg.opening_weights.index[:1].append(leg.returns.index)
            nav = period.locate(series).dropna()
            if (nav.empty or nav.index[0] != dates[0] or nav.index[-1] != dates[-1]
                    or not np.allclose(nav.reindex(dates).pct_change(fill_method=None).iloc[1:],
                                       leg.returns, rtol=1e-10, atol=1e-12)):
                raise ValueError('Factor report NAVs must match the selected pair and period')

    def tables(self) -> dict[str, pd.DataFrame]:
        """Return full-precision page data and the dated matrices in decimal units."""
        r = self.result
        target = r.active or r.portfolio
        cells = target.linked_asset_increments.sum().unstack('component').reindex(
            index=target.opening_weights.columns,
            columns=target.asset_contributions.columns.unique('component'))
        labels = pd.Series(cells.index, index=cells.index, dtype=object)
        if self.asset_labels is not None:
            labels = self.asset_labels.reindex(cells.index).astype(object).fillna(labels)
        groups = pd.Series('Holdings', index=cells.index)
        if self.asset_groups is not None:
            groups = self.asset_groups.reindex(cells.index).astype(object).fillna('Unclassified')
        totals = {k: v.linked_increments.sum().reindex(target.contributions.columns,
                                                      fill_value=0.)
                  for k, v in self.legs.items()}
        tables = {
            'Breakdown': pd.DataFrame(totals),
            'Assets': cells,
            'Groups': cells.groupby(groups, sort=False).sum(),
            'Positions': pd.DataFrame({'Group': groups, 'Label': labels,
                                       'Weight': target.opening_weights.mean()}),
            'Factor moves': r.factor_returns,
            'Factor units': pd.Series(r.factor_units).to_frame('Unit'),
            'Specific returns': r.specific_returns,
            'Exclusions': r.exclusions,
            'Vintages': pd.concat([r.snapshot_cutoffs, r.snapshot_releases], axis=1, sort=True),
        }
        for name, leg in self.legs.items():
            tables[name + ' exposures'] = leg.exposures
            tables[name + ' statistics'] = leg.exposures.agg(['mean', 'min', 'max']).T.assign(
                latest=leg.exposures.iloc[-1])
            tables[name + ' coverage'] = leg.coverage
            tables[name + ' contributions'] = leg.contributions
            tables[name + ' increments'] = leg.linked_increments
            tables[name + ' cumulative'] = leg.linked_increments.cumsum()
            tables[name + ' asset contributions'] = leg.asset_contributions
            tables[name + ' asset increments'] = leg.linked_asset_increments
            tables[name + ' returns'] = leg.cumulative_returns.assign(
                net_return=leg.returns, gross_return=leg.gross_returns, gap=leg.nav_gap,
                linked_gap=leg.linked_nav_gap)
        return tables


def _instrument_labels(assets, names):
    """Keep the asset index intact, even when two share classes carry the same name."""
    labels = pd.Series([names.get(k, str(k)) for k in assets], index=assets, dtype=object)
    for key in labels.index[labels.duplicated(keep=False)]:
        labels.at[key] = f'{labels.at[key]} ({key})'
    return labels


def _fit_name(name, width, size):
    """Fit a holding name in points, retaining the distinguishing suffix on long names."""
    text = str(name)
    font = FontProperties(family='DejaVu Sans', size=size)
    measure = TextToPath().get_text_width_height_descent
    length = measure(text, font, ismath=False)[0]
    while length > width and len(text) > 5:
        keep = max(1, int((len(text)-3)*width/length)//2)
        text = text[:keep] + '...' + text[-keep:]
        length = measure(text, font, ismath=False)[0]
    return text


def _number(x, digits=1):
    if not np.isfinite(x):
        return 'n/a'
    return f'{x:+.{digits}f}' if round(x, digits) else f'{0:.{digits}f}'


def _sign(x):
    return _TEAL if x > 0 else _RUST if x < 0 else _MUTED


def _short(name, n=24):
    s = str(name)
    return s if len(s) <= n else s[:n-3] + '...'


class _Page:
    """Landscape page with point coordinates measured from the upper left."""

    def __init__(self, report, page, title, subtitle, guide, height=850, width=1200):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width/72, height/72), facecolor='white', layout='none')
        data = report.result
        pair = report.portfolio_name
        if data.active is not None:
            pair += '  /  ' + report.benchmark_name
        self.box(0, 0, width, 5, _TEAL)
        self.text(36, 31, 'QIS     /     ' + report.model_name.upper() +
                  '     /     FACTOR ATTRIBUTION', 10, _TEAL, bold=True)
        self.text(width-36, 31, pair, 11, _INK, 'right', True)
        self.text(36, 66, title, 23, bold=True)
        self.text(36, 95, subtitle, 11, _MUTED)
        start = data.portfolio.opening_weights.index[0]
        end = data.factor_returns.index[-1]
        self.text(width-36, 66, f'{start:%d %b %Y}  -  {end:%d %b %Y}', 12, _INK, 'right')
        self.text(width-36, 95, f'{data.currency}    /    {len(data.factor_returns)} intervals'
                  if len(data.factor_returns) > 1 else f'{data.currency}    /    1 interval',
                  10, _MUTED, 'right')
        self.box(36, height-43, width-72, 1, _RULE)
        key, label, url, _ = _METHODS[page-1]
        self.text(36, height-23, 'QIS methodology online', 9, _TEAL,
                  url=f'{STABLE_DOCS}/{url.replace("#", ".html#")}')
        if guide:
            self.text(184, height-23, 'Offline guide', 9, _TEAL, url=f'{guide}#{key}')
        self.text(width-36, height-23, f'{label}      /      0{page}    of    04', 9, _MUTED,
                  'right', True)

    def text(self, x, y, value, size=10, color=_INK, align='left', bold=False, **kwargs):
        self.fig.text(x/self.w, 1-y/self.h, str(value), fontsize=size, color=color,
                      ha=align, va='center', fontfamily='DejaVu Sans', parse_math=False,
                      weight='bold' if bold else 'normal', **kwargs)

    def box(self, x, y, width, height, color, **kwargs):
        self.fig.add_artist(Rectangle((x/self.w, 1-(y+height)/self.h), width/self.w,
                                      height/self.h, transform=self.fig.transFigure,
                                      facecolor=color, linewidth=0, zorder=-1, **kwargs))

    def axes(self, x, y, width, height):
        return self.fig.add_axes([x/self.w, 1-(y+height)/self.h, width/self.w, height/self.h],
                                 facecolor='none')

    def strip(self, y, label):
        self.box(36, y-11, self.w-72, 22, _PALE)
        self.text(44, y, label, 10, bold=True)


def _labels(report):
    labels = [_short(report.portfolio_name, 10)]
    if report.result.active is not None:
        labels += [_short(report.benchmark_name, 10), 'Active']
    return labels


def _breakdown(report, tables, guide):
    data = report.result
    single = len(data.factor_returns) == 1
    factors = data.factor_returns.columns
    target = 'Active' if data.active is not None else 'Portfolio'
    shown = tables['Breakdown'] * 1e4
    steps = shown[target]
    gap = report.legs[target].linked_nav_gap.iloc[-1] * 1e4
    row = min(32, max(21, 435 / len(steps)))
    height = max(850, 415 + len(steps)*row)
    page = _Page(report, 1, f'{target} return by source',
                 'Opening exposures and contributions in basis points' if single else
                 'Mean opening exposures and linked contributions in basis points',
                 guide, height)
    for j, (name, leg) in enumerate(report.legs.items()):
        x = 36 + j*295
        total = leg.cumulative_returns.iloc[-1]
        page.text(x, 135, _labels(report)[j] + '   /   Net', 10, _MUTED, bold=True)
        page.text(x, 163, f'{total.Net:+.2%}', 21, _INK, bold=True)
        page.text(x+122, 165, f'Gross  {total.Gross:+.2%}', 11, _MUTED)
    lo = min(leg.coverage['Covered fraction'].min() for leg in
             [data.portfolio] + ([data.benchmark] if data.active is not None else []))
    page.text(931, 135, 'Minimum gross coverage', 10, _MUTED, bold=True)
    page.text(931, 163, f'{lo:.1%}' if np.isfinite(lo) else 'n/a', 21, _INK, bold=True)
    page.box(36, 193, 1128, 1, _RULE)
    page.text(42, 229, 'Source', 10, bold=True)
    page.text(306, 209, 'Opening loading' if single else 'Mean loading', 10, _MUTED, 'center')
    page.text(596, 209, 'Contribution  /  bp', 10, _MUTED, 'center')
    page.text(974, 216, f'{target} return waterfall  /  bp', 11, _INK, 'center', True)
    if single:
        page.text(413, 229, 'Move', 9, _MUTED, 'right')
    for j, label in enumerate(_labels(report)):
        for x in (228+j*66, 516+j*97):
            page.text(x, 229, label, 9, _INK, 'right', True)
    y0 = 256
    for i, key in enumerate(steps.index):
        y = y0+i*row
        if i % 2 == 0:
            page.box(36, y-row/2, 1128, row, _LIGHT)
        if key == 'Specific':
            page.box(36, y-row/2, 1128, 1, _RULE)
        page.text(42, y, _short(key, 22), 10, bold=key == 'Specific')
        if single and key in factors:
            page.text(413, y, _number(data.factor_returns[key].iloc[0], 4), 9, _MUTED, 'right')
        for j, name in enumerate(report.legs):
            if key in factors:
                page.text(228+j*66, y, _number(tables[name+' statistics'].at[key, 'mean'], 3),
                          10, _MUTED, 'right')
            value = shown.at[key, name]
            color = _sign(round(value, 1)) if name == target else _INK
            page.text(516+j*97, y, _number(value), 10, color, 'right', name == target)
    start = steps.cumsum() - steps
    end = steps.sum() + gap
    ax = page.axes(746, y0-row/2, 404, row*(len(steps)+2))
    ax.barh(range(len(steps)), steps, left=start, height=.62,
            color=[_sign(v) for v in steps], label='Linked effects')
    for i, v in enumerate(steps.cumsum()):
        ax.plot([v, v], [i+.31, i+1-.31], color='#91a4ad', lw=.8)
    ax.barh(len(steps), gap, left=steps.sum(), height=.62, color=_MUTED)
    ax.barh(len(steps)+1, end, height=.66, color=_INK)
    ax.set_ylim(len(steps)+1.5, -.5)
    ax.axvline(0, color=_INK, lw=.7)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='x', colors=_MUTED, length=0, labelsize=8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    y = y0 + len(steps)*row
    page.text(42, y, 'NAV gap', 10, _MUTED)
    page.box(36, y+row/2, 1128, row, _PALE)
    page.text(42, y+row, 'Net return', 11, bold=True)
    for j, leg in enumerate(report.legs.values()):
        page.text(516+j*97, y, _number(leg.linked_nav_gap.iloc[-1]*1e4), 10, _MUTED, 'right')
        page.text(516+j*97, y+row, _number(leg.cumulative_returns.Net.iloc[-1]*1e4),
                  11, _INK, 'right', True)
    systematic = steps.loc[factors].sum()
    specific = steps['Specific']
    page.text(36, height-86, f'{target} factors  {_number(systematic)} bp      '
              f'Specific  {_number(specific)} bp      '
              f'Other effects  {_number(end-systematic-specific-gap)} bp',
              12, _INK, bold=True)
    page.text(36, height-61,
              'Active effects are linked after subtracting the benchmark each period. '
              'Gross returns exclude explicit costs. All totals use unrounded values.'
              if data.active is not None else
              'Each period is weighted by opening wealth. Gross returns exclude explicit costs.',
              10, _MUTED)
    return page.fig


def _line(ax, series, label, color, lw=1.4, **kwargs):
    ax.plot(series.index, series.to_numpy(), label=label, color=color, lw=lw, **kwargs)
    ax.margins(x=0, y=.12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=_MUTED, labelsize=8)


def _mini(ax):
    ax.axhline(0, lw=.55, color='#adbec7', zorder=0)
    ax.set_xticks([])
    ax.set_yticks([])


def _exposures(report, tables, guide):
    r = report.result
    starts = r.snapshot_cutoffs.index
    single = len(starts) == 1
    factors = r.factor_returns.columns
    row = min(85, max(42, 585/len(factors)))
    height = max(850, 265+row*len(factors))
    page = _Page(report, 2, 'Opening factor exposures',
                 'Signed loadings on the covered holdings. Each row uses its own vertical scale.'
                 if not single else 'The opening loading multiplied by the next move gives '
                 'each factor contribution.', guide, height)
    missing = r.exclusions.ne('').any(axis=1).to_numpy()
    changes = r.snapshot_cutoffs.ne(r.snapshot_cutoffs.shift()) & r.snapshot_cutoffs.notna()
    every_opening = changes.all()
    colors = [_BLUE, _GOLD, _TEAL]
    titles = _labels(report)
    page.text(40, 159, 'Factor  /  unit', 10, bold=True)
    if not single:
        page.text(202, 143, 'Opening history', 10, bold=True)
        for j, title in enumerate(titles):
            page.text(202+j*91, 164, title, 9, colors[j], bold=True)
    for j, label in enumerate(titles):
        x = 480+228*j
        page.text(x+113, 139, label, 11, colors[j], 'center', True)
        if not single:
            for k, stat in enumerate(['Mean', 'Min', 'Max', 'Latest']):
                page.text(x+55+k*55, 163, stat, 9, _MUTED, 'right')
        else:
            for k, stat in enumerate(['Loading', 'Effect (bp)']):
                page.text(x+96+k*108, 163, stat, 10, _MUTED, 'right')
    if single:
        page.text(399, 159, 'Realised move', 10, _MUTED, 'right', True)
    for i, key in enumerate(factors):
        y = 181 + row*(i+.5)
        if i % 2 == 0:
            page.box(36, y-row/2, 1128, row, _LIGHT)
        page.text(42, y-7, _short(key, 22), 10, bold=True)
        page.text(42, y+8, _short(r.factor_units[key], 24), 9, _MUTED)
        if single:
            page.text(399, y, _number(r.factor_returns[key].iloc[0], 5), 11, _INK, 'right')
        else:
            ax = page.axes(201, y-row*.40, 256, .8*row)
        for j, (name, leg) in enumerate(report.legs.items()):
            x = 480+j*228
            if single:
                page.text(x+96, y, _number(leg.exposures[key].iloc[0], 3), 11, _INK, 'right')
                page.text(x+204, y, _number(leg.contributions[key].iloc[0]*1e4),
                          11, colors[j], 'right', True)
            else:
                _line(ax, leg.exposures[key], name, colors[j], 1.35 if j == 2 else 1.)
                for k, v in enumerate(tables[name+' statistics'].loc[key]):
                    page.text(x+55+k*55, y, _number(v, 3), 9.5,
                              colors[j] if k == 3 else _INK, 'right', k == 3)
        if not single:
            _mini(ax)
            for n in np.flatnonzero(missing):
                ax.axvspan(starts[n], r.factor_returns.index[n], color=_RUST, alpha=.13)
            if not every_opening:
                for date in starts[changes][1:]:
                    ax.axvline(date, ymin=0, ymax=.08, lw=.55, color=_MUTED)
            ax.set_xlim(starts[0], r.factor_returns.index[-1])
    if single:
        cutoff = r.snapshot_cutoffs.iloc[0]
        fitted = 'No available fit' if pd.isna(cutoff) else f'Fit cutoff   {cutoff:%d %b %Y}'
        note = f'Opening   {starts[0]:%d %b %Y}      /      {fitted}'
    else:
        note = (f'Opening dates   {starts[0]:%d %b %Y} - {starts[-1]:%d %b %Y}      /      '
                f'Fit vintages   {r.snapshot_cutoffs.nunique()}      /      '
                f'Intervals with missing data   {missing.sum()}      /      ')
        note += 'A fresh fit at each opening.' if every_opening else 'Ticks mark new fits.'
        if missing.any():
            note += ' Shading marks missing data.'
    page.text(36, height-63, note, 10, _MUTED)
    return page.fig


def _history(report, tables, guide):
    result = report.result
    target = 'Active' if result.active is not None else 'Portfolio'
    leg = report.legs[target]
    cum = tables[target+' cumulative'] * 1e4
    factors = result.factor_returns.columns
    other = cum.drop(columns=[*factors, 'Specific'])
    single = len(cum) == 1
    rows = (len(factors)+2)//3
    height = max(850, 225+rows*136, 650+len(other.columns)*19)
    title = 'Interval reconciliation' if single else f'Cumulative {target.lower()} contributions'
    page = _Page(report, 3, title, 'Contributions in basis points. The NAV gap is shown separately.'
                 if single else 'Linked contributions over the reporting period in basis points. '
                 'The net return follows the observed NAVs.', guide, height)
    if single:
        page.strip(144, 'Source')
        for j, label in enumerate(_labels(report)):
            page.text(670+j*201, 144, label, 10, _INK, 'right', True)
        rows_data = tables['Breakdown']*1e4
        for i, (key, values) in enumerate(rows_data.iterrows()):
            y = 175+i*min(34, 510/len(rows_data))
            page.text(44, y, key, 11)
            for j, value in enumerate(values):
                page.text(670+j*201, y, _number(value), 11, _sign(value), 'right')
        summary_y = 175 + min(34*len(rows_data), 510)
        page.text(44, summary_y, 'NAV gap', 11, _MUTED)
        page.strip(summary_y+30, 'Net return')
        for j, book in enumerate(report.legs.values()):
            page.text(670+j*201, summary_y, _number(book.nav_gap.iloc[0]*1e4),
                      11, _MUTED, 'right')
            page.text(670+j*201, summary_y+30, _number(book.returns.iloc[0]*1e4),
                      11, _INK, 'right', True)
        reasons = result.exclusions.iloc[0]
        labels = tables['Positions'].Label
        detail = ', '.join(f'{labels.get(k, k)} ({v})' for k, v in reasons[reasons.ne('')].items())
        page.text(44, height-85, 'Excluded holdings     ' + _short(detail or 'None', 135), 11)
        page.text(44, height-62, 'The period has one observation. '
                  'The exposure table shows the realised move for each factor.', 10, _MUTED)
        return page.fig

    page.text(36, 135, 'Sources of return', 13, bold=True)
    page.text(644, 135, 'Individual factors', 13, bold=True)
    page.text(1164, 135, 'Independent scales   /   end values in bp', 9, _MUTED, 'right')
    ax = page.axes(82, 187, 521, 273)
    series = [('Factors', cum[factors].sum(axis=1), _BLUE),
              ('Specific', cum.Specific, _RUST),
              ('Other', other.sum(axis=1), _GOLD),
              ('Net', leg.cumulative_returns.Net*1e4, _INK)]
    for j, (label, path, color) in enumerate(series):
        _line(ax, path, label, color, 2.3 if j == 3 else 1.65)
        page.text(37+j*145, 162, label+'   '+_number(path.iloc[-1]), 10, color, bold=True)
    reconstructed = cum.sum(axis=1)
    _line(ax, reconstructed, 'Sum of effects', _TEAL, 0, marker='o', markersize=3.2,
          markerfacecolor='white', markevery=max(1, len(cum)//22))
    ax.axhline(0, color=_MUTED, lw=.7)
    ax.grid(axis='y', color=_RULE, linewidth=.5, visible=True)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    page.text(36, 510, 'Open circles show the sum of the linked effects.', 10, _TEAL)
    page.box(36, 529, 566, 1, _RULE)
    page.text(36, 555, 'Other effects', 12, bold=True)
    page.text(599, 555, 'Linked bp', 10, _MUTED, 'right')
    for i, (name, value) in enumerate(other.iloc[-1].items()):
        page.text(37, 585+i*19, name, 10)
        page.text(599, 585+i*19, _number(value), 10, _INK, 'right')
    page.text(37, height-66, 'Largest absolute cumulative NAV gap', 10, _MUTED)
    page.text(599, height-66, f'{leg.linked_nav_gap.abs().max()*1e4:.2f} bp', 10, _INK, 'right')
    rh = min(211, (height-225)/rows)
    for i, key in enumerate(factors):
        x, y = 644 + (i%3)*177, 175 + (i//3)*rh
        path = cum[key]
        color = _sign(path.iloc[-1])
        page.text(x, y, _short(key, 17), 10, bold=True)
        page.text(x+162, y, _number(path.iloc[-1]), 10, color, 'right', True)
        small = page.axes(x, y+16, 162, rh-47)
        _line(small, path, key, color)
        small.fill_between(path.index, path.to_numpy(), 0, color=color, alpha=.09)
        _mini(small)
    return page.fig


def _assets(report, tables, guide):
    target = 'Active' if report.result.active is not None else 'Portfolio'
    assets, groups, positions = (tables[k] for k in ['Assets', 'Groups', 'Positions'])
    linked = tables['Breakdown'][target]
    extra = linked.drop(assets.columns)
    items = []
    for name, subtotal in groups.iterrows():
        names = positions.index[positions.Group.eq(name)]
        items.append((name, positions.Weight.loc[names].sum(), subtotal, True))
        for key in names:
            items.append((positions.Label[key], positions.Weight[key], assets.loc[key], False))
    rows = len(items) + len(extra) + 3
    rh = min(32, max(14, 612/rows))
    height = max(850, 238+rh*rows)
    # Give names their own space without narrowing the existing factor columns.
    extra_width = 280 if report.asset_labels is not None else 0
    width = max(1200, 320+46*len(assets.columns)) + extra_width
    page = _Page(report, 4, f'{target} contribution by holding',
                 'Linked basis points by asset and factor. Shaded rows are group subtotals. '
                 'Weights are opening averages.', guide, height, width)
    left = 258 + extra_width
    step = (width-36-left) / (len(assets.columns)+1)
    edge = width-41
    labels = {'Commodities': 'Commod.', 'Log to simple': 'Log to\nsimple',
              'Outside model': 'Outside\nmodel',
              'Trading and timing': 'Trade /\ntiming'}
    page.text(42, 139, 'Group and holding', 10, bold=True)
    page.text(left-6, 139, 'Weight', 9, _MUTED, 'right', True)
    columns = list(assets.columns) + ['Total']
    for i, name in enumerate(columns):
        label = labels.get(name, str(name).replace(' ', '\n', 1))
        page.text(left+(i+1)*step-5, 139, '\n'.join(_short(s, 9) for s in label.splitlines()),
                  8.5, _INK, 'right', True)
    for i, (name, weight, values, subtotal) in enumerate(items):
        y = 164+(i+.5)*rh
        if subtotal:
            page.box(36, y-rh/2, width-72, rh, _PALE)
        label = (_fit_name(name, left-115, 9) if extra_width and not subtotal
                 else _short(name, 29))
        page.text(42 if subtotal else 51, y, label, 9, bold=subtotal)
        page.text(left-6, y, f'{weight:z.1%}', 8.8, _MUTED, 'right', subtotal)
        for j, value in enumerate([*values, values.sum()]):
            bp = value*1e4
            x = left+j*step
            if not subtotal and abs(bp) >= .05:
                page.box(x, y-rh/2+.4, step-1, rh-.8, _sign(bp),
                         alpha=min(.20, .025+abs(bp)/800))
            page.text(x+step-5, y, _number(bp) if abs(bp) >= .05 else '-',
                      8.5, _INK if subtotal or abs(bp) < .05 else _sign(bp),
                      'right', subtotal or j == len(assets.columns))
    y = 164 + (len(items)+.5)*rh
    page.box(36, y-rh/2, width-72, rh, _INK)
    page.text(42, y, 'All holdings', 9, 'white', bold=True)
    page.text(left-6, y, f'{positions.Weight.sum():z.1%}', 9, 'white', 'right', True)
    for j, v in enumerate([*assets.sum(), assets.sum().sum()]):
        page.text(left+(j+1)*step-5, y, _number(v*1e4), 8.5, 'white', 'right', True)
    leg = report.legs[target]
    for name, value in [*extra.items(), ('NAV gap', leg.linked_nav_gap.iloc[-1]),
                        ('Net return', leg.cumulative_returns.Net.iloc[-1])]:
        y += rh
        page.text(42, y, name, 9, bold=True)
        page.text(edge, y, _number(value*1e4), 9, _INK, 'right', True)
    page.text(36, height-59, 'A dash means less than 0.05 bp in absolute value. '
              'Costs and other portfolio-level entries appear below the holdings total.',
              9, _MUTED)
    return page.fig


def generate_holdings_factor_factsheet(report: HoldingsFactorReport) -> list[plt.Figure]:
    """Render four pages from one attribution without changing any reporting defaults.

    Args:
        report: Holdings, labels and model result for the chosen window.

    Returns:
        Figures for the breakdown, opening exposures, linked paths and holding detail.
        A single interval replaces time paths with numerical tables.
    """
    tables = report.tables()
    guide = _guide(report.offline_directory) if report.offline_directory else None
    return [render(report, tables, guide)
            for render in (_breakdown, _exposures, _history, _assets)]
