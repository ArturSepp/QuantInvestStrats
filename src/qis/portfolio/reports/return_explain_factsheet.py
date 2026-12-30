"""Executive and research views of one monthly ReturnExplain calculation."""
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qis.plots.derived.signal_documentation import STABLE_DOCS, _companion_name, _install_guide
from qis.portfolio.attribution.return_explain_alignment import ReturnExplain
from qis.portfolio.reports.attribution_factsheet import _name_map, take_instrument_names
from qis.portfolio.reports.return_explain_exports import _details, _horizons, _ledger
from qis.portfolio.reports.holdings_factor_factsheet import (
    HoldingsFactorReport, _BLUE, _GOLD, _INK, _LIGHT, _MUTED, _Page, _RULE, _RUST, _TEAL,
    _fit_name, _instrument_labels, _number, _sign,
)


_METHODS = ('Holdings', 'Brinson', 'Regression', 'Factors')
_COLORS = (_TEAL, _BLUE, _RUST, _GOLD, '#75579c', '#617984', '#a15c80')
_DEFAULT_ROWS = ('1M', '3M', 'YTD', '12M')


# The handbook uses the same fragment names as the portable guide. Keep the related
# stable chapters until the seven dedicated sections are available on Read the Docs.
_TOPICS = (
    ('month', 'Monthly snapshot',
     'brinson_attribution#portfolio-wrapper-reporting-periods-and-costs',
     'Read the four panels separately. Each explains the same net active return. '
     'For each book divide closing NAV by opening NAV and subtract one. Subtract the '
     'benchmark (Base) return from the portfolio (Fund) return. Multiply by 10,000 for '
     'basis points (bp). Gross is booked instrument profit or loss divided by opening NAV. '
     'Deduct positive cost debits once and add signed other entries. Across several months '
     'the cost and other rows include compounding. The gap is the target less the explained '
     'amount before rounding. Valuation flags identify marks requiring attention.'),
    ('history', 'Linked history',
     'brinson_attribution#multiple-periods-frongello-linking',
     'Both books start at one on the selected baseline. The black line is fund wealth '
     'less base wealth in percentage points (pp). Grow each previous contribution at the '
     'base return and add the current active effect multiplied by opening fund wealth. '
     'Restart for each period. Gross Brinson uses gross wealth and a separate net bridge. '
     'Last bp measures only the final month. Up counts monthly effects above 1e-12 in '
     'decimal units among available observations. Gaps in prior estimates are excluded. '
     'A single month has no history chart.'),
    ('holdings', 'Holdings and booked returns',
     'portfolio_backtesting#held-unit-accounting-and-drift',
     'Opening weights include drift in the units held. Use actual booked profit or loss '
     'so trades during the month are counted. Subtract each base contribution from its '
     'fund counterpart. The class table and the instrument ranking describe the same '
     'positions. The largest gains and losses are ranked by monthly active bp. The '
     'remainder keeps every other position. Add signed ledger entries once to reach net '
     'NAV. Linked pp uses the net wealth path. IDs distinguish repeated names.'),
    ('brinson', 'Allocation, selection and interaction',
     'brinson_attribution#single-period-bhb-effects',
     'Within each group divide gross contribution by opening weight. Use zero for the '
     'group return at zero weight and flag nonzero bookings. Allocation equals active '
     'weight times the base return. Selection equals base weight times the group return '
     'difference. Interaction is the gross remainder. Link these effects on gross wealth. '
     'For each book separately link signed entries using its net wealth and gross return. '
     'Subtract the base bridge from the fund bridge. Equal fees can leave a cumulative '
     'difference when the wealth paths diverge.'),
    ('regression', 'Prior estimates and subsequent returns',
     'factor_and_backtest_significance#means-and-regression-alphas',
     'At each opening fit monthly net active returns jointly on prior factor moves released '
     'by then. The default 36-month exponentially weighted span sets decay across retained '
     'rows. At least 36 complete prior observations are required. The prior intercept is '
     'monthly alpha. Each slope times its subsequent move gives a contribution. The '
     'residual is the balance after alpha and those contributions. Pointwise 95% intervals '
     'use Bartlett HAC standard errors with three lags by default. They describe coefficient '
     'uncertainty. Effective N measures weight concentration. Missing moves, incomplete '
     'months and failed fits put the known return in Unattributed.'),
    ('matf', 'Opening exposures and model returns',
     'factor_risk_models#point-in-time-use-of-loadings',
     'For each book sum opening weights times supplied asset loadings available at the '
     'opening. Multiply by the subsequent factor moves in their declared units. Specific '
     'return is the remainder on the model basis, including any intercept. Restore cash '
     'and the log-to-simple difference where applicable. Gross coverage is the fraction '
     'of absolute opening weight covered in each book. Keep uncovered bookings outside '
     'the model without rescaling. Add trading and timing differences and the signed ledger '
     'to reach net NAV. The NAV gap is a separate accounting check.'),
    ('instruments', 'Instrument contributions by factor',
     'factor_risk_models#the-linear-factor-model-and-its-covariance',
     'Each factor cell is the difference between fund and base contributions for one '
     'instrument this month, in bp. Each book contributes opening weight times the '
     'available asset loading times the factor move. Read across to reconcile booked '
     'gross returns. Class rows subtotal the displayed membership. A missing estimate '
     'is n/a even if the booked return is zero. Add portfolio-level items only once '
     'below the gross total. Join Matrix to Positions by ID for complete names.'),
)


def _online(path):
    return f'{STABLE_DOCS}/{path.replace("#", ".html#")}'


def _guide_html():
    sections = ''.join(
        f'<section id="return-explain-{key}"><h2>{title}</h2><p>{body}</p>'
        f'<a href="{_online(path)}">Related QIS methodology online</a></section>'
        for key, title, path, body in _TOPICS)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Return Explain | QIS</title><style>'
        'body{font:17px/1.6 system-ui;color:#102f46;max-width:44em;margin:2em auto;padding:1em}'
        'section{padding:1em 0;border-top:1px solid #ccd9df}a{color:#00675b}'
        'section:target{border-top:4px solid #007568}h2{line-height:1.2}'
        '</style></head><body><h1>Return Explain</h1>'
        '<p>Monthly simple returns in one currency. All contributions are unannualised. '
        'One percentage point is 100 basis points.</p>'
        f'{sections}<footer><a href="https://github.com/ArturSepp/QuantInvestStrats">QIS</a>'
        ' · <a href="https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff">'
        'CITATION.cff</a></footer></body></html>').encode('utf-8')


def install_return_explain_guide(directory: str | Path) -> Path:
    """Install the self-contained report guide when using a third-party PDF writer.

    The standard QIS PDF writer installs this file automatically beside its output.
    Copy it with the PDF without renaming it.

    Args:
        directory: Existing destination directory containing the PDF.

    Returns:
        Local path to the versioned HTML document.

    Raises:
        ValueError: If a different file already occupies the expected path.
        OSError: If the directory is absent or cannot be written.
    """
    html = _guide_html()
    path = Path(directory) / _companion_name(html)
    _install_guide(path, html)
    return path


def _link_pages(pages):
    html = _guide_html()
    name = _companion_name(html)
    for fig, topic in zip(pages, _TOPICS[:len(pages)], strict=True):
        fig._qis_offline_guide = html
        width, height = fig.get_size_inches()*72
        left = width-221 if topic[0] == 'instruments' else 754
        for x, label, url in [(left, 'Method online', _online(topic[2])),
                              (left+96, 'Offline guide', f'{name}#return-explain-{topic[0]}')]:
            fig.text(x/width, 1-25/height, label, url=url, fontsize=9.5, color=_TEAL,
                     weight='bold', fontfamily='DejaVu Sans', va='center')


def _bp(x):
    return _number(x*10000, 2)


def _percent(x):
    return f'{x:z.1%}' if pd.notna(x) else 'n/a'


def _groups(result):
    """Keep one fixed class partition for both dates and both pages."""
    matrix = result.periods.partition
    if matrix.shape[1] <= 5:
        return matrix
    pnl = result.native['Holdings']['Instrument'].dot(matrix)
    main = pnl.abs().sum().nlargest(4).index
    reduced = matrix[main].copy()
    reduced.insert(4, 'Remaining classes', matrix.drop(columns=main).sum(axis=1))
    return reduced


def _components(views, groups, factors):
    """Collapse additive columns only, preserving the original return basis of each."""
    h, b, r, f = (views[key] for key in _METHODS)
    holdings = h['Instrument'].dot(groups)
    ledger = h.drop(columns='Instrument', level=0).sum(axis=1)
    holdings.insert(len(holdings.columns), 'Ledger', ledger)
    gross = ['Allocation', 'Selection', 'Interaction']
    brinson = pd.DataFrame({key: b[key].sum(axis=1) for key in gross})
    brinson['Net bridge'] = b.drop(columns=gross, level=0).sum(axis=1)
    regression = pd.DataFrame({
        'Prior alpha': r.Intercept, 'Systematic': r[factors].sum(axis=1, skipna=False),
        'Residual': r.Residual, 'Unattributed': r.Unattributed})
    extras = ['Specific', 'Outside model', 'Cash', 'Log to simple', 'Trading and timing']
    model = pd.DataFrame({
        'Systematic': f[factors].sum(axis=1), 'Specific': f.Specific,
        'Outside model': f['Outside model'], 'Cash': f.Cash, 'Log to simple': f['Log to simple'],
        'Trading + timing': f['Trading and timing'],
        'Ledger': f.drop(columns=[*factors, *extras]).sum(axis=1)})
    return dict(zip(_METHODS, (holdings, brinson, regression, model), strict=True))


def _rank_positions(pnl, n):
    ranked = pd.concat([pnl[pnl > 0].nlargest(n), pnl[pnl < 0].nsmallest(n)], sort=False)
    return ranked, pnl.drop(ranked.index).sum()


def _move(x, unit):
    if pd.isna(x):
        return 'n/a'
    if unit.lower() in ('log return', 'simple return', 'simple', 'log', 'return'):
        return _number(x*100) + '%'
    return _number(x, 2) + ' ' + unit


def _coverage(result, dates):
    p = result.periods
    model = result.holdings_factor
    opening = result.regression.diagnostics.loc[dates, 'Opening']
    coverage = [leg.coverage.loc[opening, 'Covered fraction'] for leg in
                (model.portfolio, model.benchmark)]
    marked = (model.portfolio.opening_weights.ne(0) | model.benchmark.opening_weights.ne(0))
    held = marked.loc[opening].set_axis(dates)
    excluded = model.exclusions.loc[dates].ne('') & held
    statuses = result.regression.diagnostics.loc[dates, 'Status']
    n = len(dates)
    if n == 1:
        flags = int(excluded.iloc[0].sum())
        marks = f'{flags} outside model' if flags else 'No held exclusions'
        cov = ' / '.join(_percent(x.iloc[-1]) for x in coverage)
        prior = result.regression.diagnostics.loc[dates[-1]]
        fit = (f'{int(prior.N)} observations through {prior["Last included"]:%d %b %Y}'
               if statuses.iloc[-1] == 'Fitted' else 'Unavailable  /  '+statuses.iloc[-1])
        return (f'{int(held.iloc[-1].sum())} positions held across both books',
                f'{p.partition.shape[1]} classes   /   Gross effects plus net bridge',
                fit, f'Gross weight covered   {cov}   /   {marks}')
    count = statuses.eq('Fitted').sum()
    poor = int(excluded.any(axis=1).sum())
    cov = ' / '.join(_percent(x.min()) for x in coverage)
    return (f'{n} intervals   /   Opening holdings and booked ledger entries',
            f'{n} intervals   /   Gross effects plus the linked net bridge',
            f'{count} of {n} fitted   /   {n-count} unattributed'
            + (' (shaded)' if count < n else ''),
            f'Minimum coverage   {cov}   /   Intervals with exclusions   {poor}')


class _ExecutivePage(_Page):
    """Coordinates in points, with a common grid for all four methods."""

    def __init__(self, result, page, title, label, value, unit, caption, note):
        self.w, self.h = 1200, 850
        self.fig = plt.figure(figsize=(self.w/72, self.h/72), facecolor='white', layout='none')
        p = result.periods
        fund, base = p.portfolio.nav.name or 'Portfolio', p.benchmark.nav.name or 'Benchmark'
        self.box(0, 0, self.w, 5, _TEAL)
        self.text(30, 25, 'QIS    /    RETURN EXPLAIN', 10, _TEAL, bold=True)
        pair = _fit_name(f'{fund}  vs  {base}', 440, 11)
        self.text(240, 25, pair+'     /     '+p.currency, 10, _MUTED, bold=True)
        self.text(30, 55, title, 23, bold=True)
        self.text(30, 81, _fit_name(caption, 820, 10), 10, _MUTED)
        self.text(1170, 26, label.upper(), 10, _MUTED, 'right', True)
        self.text(1170, 59, f'{value} {unit}', 26, _INK, 'right', True, gid='headline')
        self.box(30, 811, 1140, 1, _RULE)
        self.text(30, 830, note, 9.5, _MUTED)
        self.text(1170, 830, f'RETURN EXPLAIN     /     0{page}   OF   02', 9, _TEAL, 'right', True)

    def panel(self, i, y, title, status, total, gap, unit):
        x = 30 + 580*(i % 2)
        self.box(x, y, 560, 32, _LIGHT)
        self.box(x, y, 3, 32, _TEAL)
        self.text(x+12, y+16, 'ABCD'[i], 11, _TEAL, bold=True)
        self.text(x+34, y+16, _fit_name(title, 268, 14), 12.5, bold=True)
        self.text(x+448, y+16, f'Net  {total} {unit}', 10.5, _INK, 'right', True,
                  gid=f'net:{_METHODS[i]}')
        self.text(x+551, y+16, f'Gap  {_bp(gap)} bp', 9, _MUTED, 'right')
        self.text(x+10, y+47, _fit_name(status, 530, 10), 9.5, _MUTED)
        return x

    def numeric(self, x, y, value, size=10, key=None):
        self.text(x, y, _bp(value), size, _sign(value), 'right', True, gid=key)

    def rule(self, x, y, label):
        self.box(x+8, y-13, 544, .7, _RULE)
        self.text(x+10, y, _fit_name(label, 535, 9.5), 9, _MUTED)


def _summary(page, periods, horizons):
    """Show requested windows once, even for coextensive quarter and month starts."""
    shown = _horizons(periods, horizons)
    headers = ('Period', 'Fund gross', 'Base gross', 'Gross active', 'Costs', 'Other',
               'Fund net', 'Base net', 'Net active')
    fields = ('Portfolio gross', 'Benchmark gross', 'Active gross', 'Costs', 'Other',
              'Portfolio net', 'Benchmark net', 'Active net')
    offsets = [42, 219, 354, 491, 600, 705, 860, 998, 1158]
    page.box(30, 98, 1140, 21, _INK)
    for j, text in enumerate(headers):
        page.text(offsets[j], 108, text, 9.5, 'white', 'right' if j else 'left', True)
    for i, key in enumerate(shown):
        y = 129 + i*19
        if i % 2 == 0:
            page.box(30, y-9.5, 1140, 19, _LIGHT)
        page.text(42, y, _fit_name(key, 78, 10), 10, bold=True)
        if key in periods.unavailable:
            page.text(141, y, 'Unavailable  /  '+periods.unavailable[key], 9, _MUTED)
            continue
        source = '1M' if key == 'MTD' and '1M' in periods.summary.index else key
        row = periods.summary.loc[source]
        for j, field in enumerate(fields, 1):
            value = row[field]
            text = _percent(value) if j in (1, 2, 6, 7) else _bp(value)
            page.text(offsets[j], y, text, 10, _INK, 'right', j == 8, gid=f'{key}:{field}')
    return 130 + 19*len(shown)


def _bars(page, x, y, height, key, values, weights=None):
    """Signed bars, with a running baseline for the Brinson waterfall."""
    waterfall = key == 'Brinson'
    if waterfall:
        gross = values.iloc[:3].sum()
        values = pd.Series([*values.iloc[:3], gross, values.iloc[3], values.sum()],
                           index=[*values.index[:3], 'Gross active', 'Net bridge', 'Net active'])
    step = min((height-114)/len(values), 30)
    page.text(x+9, y+70, 'Asset class' if weights is not None else 'Component', 9, _MUTED)
    if weights is not None:
        page.text(x+144, y+70, 'Active wt.', 9, _MUTED, 'right')
    page.text(x+267, y+70, 'bp', 9, _MUTED, 'right')
    base = (np.array([0., values.iloc[0], values.iloc[:2].sum(), 0., gross, 0.])
            if waterfall else np.zeros(len(values)))
    start = 151 if weights is not None else 102
    ax = page.axes(x+start, y+80, 213-start, step*len(values))
    ax.set_axis_off()
    ax.set_ylim(len(values)-.5, -.5)
    extent = max(1e-10, np.nanmax(np.abs(base+values.to_numpy())))
    ax.set_xlim(-extent*1.04, extent*1.04)
    ax.axvline(0, color=_MUTED, lw=.7)
    for j, (label, value) in enumerate(values.items()):
        mid = y+80+step*(j+.5)
        total = waterfall and j in (3, 5)
        page.text(x+9, mid, _fit_name(label, 87, 9), 9, bold=total)
        if weights is not None and j < len(weights):
            page.text(x+144, mid, _number(100*weights.iloc[j])+'%', 9, _INK, 'right',
                      gid=f'weight:{label}')
        if np.isfinite(value):
            bar = ax.barh(j, value, left=base[j], height=.52,
                          color=_INK if total else _sign(value))[0]
            bar.set_gid(f'{key}:{label}')
        page.numeric(x+267, mid, value, 9.5, f'bar:{key}:{label}')


def _positions(page, x, y, height, result, names, top_n):
    pnl = result.native['Holdings']['Instrument'].iloc[-1]
    labels = _instrument_labels(pnl.index, names)
    ranked, rest = _rank_positions(pnl, top_n)
    page.text(x+292, y+70, 'Leading positions', 9, _MUTED)
    page.text(x+551, y+70, 'bp', 9, _MUTED, 'right')
    rows = [(labels[k], v, k) for k, v in ranked.items()]
    rows += [('Remaining positions', rest, 'rest'), ('All positions', pnl.sum(), 'total')]
    step = min(22, (height-113)/len(rows))
    size = min(9.5, .78*step)
    for i, (label, value, code) in enumerate(rows):
        mid = y+80+step*(i+.5)
        page.text(x+292, mid, _fit_name(label, 198, size), size, bold=i == len(rows)-1)
        page.numeric(x+551, mid, value, size, f'position:{code}')


def _drivers(page, x, y, height, result):
    data = result.periods.brinson.iloc[-1].unstack(0)
    data['Gross'] = data.sum(axis=1)
    data = data.loc[data.Gross.abs().sort_values(ascending=False).index]
    if len(data) > 6:
        data = pd.concat([data.head(5), data.iloc[5:].sum().to_frame('Rest').T], sort=False)
    page.text(x+292, y+70, 'Class  /  bp', 9, _MUTED)
    for j, name in enumerate(('Allocation', 'Selection', 'Interaction', 'Gross')):
        right = x+413+j*46
        page.text(right, y+70, ('Alloc.', 'Select.', 'Inter.', 'Gross')[j], 8.5, _MUTED, 'right')
        for i, (label, value) in enumerate(data[name].items()):
            mid = y+80+min(26, (height-114)/len(data))*(i+.5)
            if not j:
                page.text(x+292, mid, _fit_name(label, 77, 9), 9)
            page.numeric(right, mid, value, 8.5, f'group:{label}:{name}')


def _factors(page, x, y, height, result, key):
    reg = result.regression
    moves = reg.factor_moves.iloc[-1]
    effects = result.native[key].iloc[-1][moves.index]
    exposure = (reg.coefficients.iloc[-1] if key == 'Regression'
                else result.holdings_factor.active.exposures.iloc[-1])
    move_label = 'Log move' if set(reg.factor_units.values()) == {'log return'} else 'Move'
    for offset, label in [(292, 'Factor'), (446, move_label), (497, 'Beta' if key == 'Regression'
                                                           else 'Exposure'), (551, 'bp')]:
        page.text(x+offset, y+70, label, 9, _MUTED, 'left' if offset == 292 else 'right')
    # A move ranking is meaningful only among observations in the same unit.
    same = len(set(reg.factor_units.values())) == 1
    rank = moves if same and key == 'Regression' else effects
    order = rank.abs().sort_values(ascending=False).index
    shown = order if len(order) <= 6 else order[:5]
    rows = len(shown) + int(len(order) > len(shown)) + 1
    step = min((height-114)/rows, 23)
    for j, k in enumerate(shown):
        mid = y+80+step*(j+.5)
        page.text(x+292, mid, _fit_name(k, 89, 9), 9)
        move = _move(moves[k], reg.factor_units[k])
        page.text(x+446, mid, _fit_name(move, 60, 9), 9, _MUTED, 'right', gid=f'move:{key}:{k}')
        page.text(x+497, mid, _number(exposure[k], 3), 9, _INK, 'right', gid=f'beta:{key}:{k}')
        page.numeric(x+551, mid, effects[k], 9, f'effect:{key}:{k}')
    if len(order) > len(shown):
        mid = y+80+step*(rows-1.5)
        page.text(x+292, mid, 'Remaining factors', 9)
        page.numeric(x+551, mid, effects.drop(shown).sum(skipna=False), 9, f'rest:{key}')
    mid = y+80+step*(rows-.5)
    page.text(x+292, mid, 'All factors', 9, bold=True)
    page.numeric(x+551, mid, effects.sum(skipna=False), 9, f'all:{key}')


def _titles(model_name):
    return ('Holdings', 'Brinson attribution', 'Time-series regression', model_name+' exposures')


def _snapshot(result, groups, native, names, model_name, top_n, horizons):
    p, reg, model = result.periods, result.regression, result.holdings_factor
    date = p.as_of
    flags = p.valuation_flags
    marks = None
    if flags is not None:
        marks = sum(pd.notna(v) and v not in ('', False) for v in flags.iloc[-1])
    status = 'Partial month' if p.partial_month else 'Month-end'
    if reg.diagnostics['Calendar gap'].iloc[-1]:
        status = 'Multi-month interval after missing close'
    if marks is not None:
        status += f'   /   {marks} valuation flags'
    caption = (f'{date:%d %b %Y}    /    {status}    /    Fund and base returns in %'
               '    /    Active effects in basis points')
    page = _ExecutivePage(
        result, 1, 'Monthly attribution', 'Net active return', _bp(p.native['Active net'].iloc[-1]),
        'bp', caption, 'Read the four views separately.    /    Regression minimum history'
        f'   {reg.minimum_history} months.    /    '
        + ('Returns and moves treated as available at close.'
           if pd.DatetimeIndex(reg.diagnostics['Joint release']).equals(p.native.index)
           else 'Regression uses the supplied joint release dates.'))
    top = _summary(page, p, horizons)
    height = (804-top-11)/2
    status = _coverage(result, p.native.index[-1:])
    opening = p.portfolio.opening_weights.index[-1]
    weights = model.active.opening_weights.loc[opening].dot(groups)
    low, high = reg.lower.Intercept.iloc[-1], reg.upper.Intercept.iloc[-1]
    info = (f'Prior alpha 95% CI   [{_bp(low)}, {_bp(high)}] bp' if pd.notna(low)
            else 'No prior fit. The net return stays unattributed.')
    vintage = model.snapshot_cutoffs.iloc[-1]
    cut = 'No released vintage' if pd.isna(vintage) else f'Opening vintage   {vintage:%d %b %Y}'
    notes = [
        'Active weights at the opening. Position totals exclude the ledger.',
        'The net bridge includes the difference in costs and other booked entries.',
        info+f'    /    EWMA {reg.span:g} months    /    HAC {reg.hac_lags} lags',
        cut+'    /    Coverage uses gross weight in fund and benchmark order.']
    for i, key in enumerate(_METHODS):
        values = native[key].iloc[-1]
        y = top + (height+11)*(i//2)
        x = page.panel(i, y, _titles(model_name)[i], status[i], _bp(values.sum()),
                       result.native_gaps[key].iloc[-1], 'bp')
        page.box(x+279, y+63, .7, height-103, _RULE)
        _bars(page, x, y, height, key, values, weights if i == 0 else None)
        if i == 0:
            _positions(page, x, y, height, result, names, top_n)
        elif i == 1:
            _drivers(page, x, y, height, result)
        else:
            _factors(page, x, y, height, result, key)
        page.rule(x, y+height-15, notes[i])
    return page.fig


def _trend(page, x, y, key, paths, raw, target, actual, baseline):
    """Plot linked paths and count positive native effects above reconciliation noise."""
    ax = page.axes(x+46, y+80, 245, 193)
    dates = paths.index.insert(0, baseline)
    if key == 'Regression':
        for k in np.flatnonzero(raw['Prior alpha'].isna()):
            ax.axvspan(dates[k], dates[k+1], color='#e9edf1', lw=0, zorder=0)
    frames = [*paths.items(), ('Net active', target)]
    for j, (label, series) in enumerate(frames):
        headline = j == len(paths.columns)
        color = 'black' if headline else _COLORS[j]
        line, = ax.plot(dates, np.r_[0., 100.*series.to_numpy()], color=color, label=str(label),
                        lw=2.1 if headline else 1.45, zorder=5 if headline else 3)
        line.set_gid(f'{key}:{"net" if headline else label}')
        monthly = raw.iloc[:, j] if not headline else actual
        mid = y+101+j*26 + (5 if headline else 0)
        if headline:
            page.box(x+310, mid-16, 241, .8, _RULE)
        page.box(x+310, mid-1.5, 10, 3, color)
        page.text(x+325, mid, _fit_name(label, 80, 9), 8.8, _INK, bold=headline)
        page.text(x+450, mid, _number(100*series.iloc[-1], 2), 9, _INK, 'right', True,
                  gid=f'linked:{key}:{label}')
        page.text(x+503, mid, _number(10000*monthly.iloc[-1]), 9, _INK, 'right',
                  gid=f'last:{key}:{label}')
        count = f'{int(monthly.gt(1e-12).sum())}/{monthly.count()}'
        page.text(x+551, mid, count, 8.5, _MUTED, 'right', gid=f'count:{key}:{label}')
    for off, label in [(310, 'Source'), (450, 'Total pp'), (503, 'Last bp'), (551, 'Up / n')]:
        page.text(x+off, y+73, label, 8.5, _MUTED, 'left' if off == 310 else 'right', True)
    ticks = dates[np.linspace(0, len(dates)-1, min(4, len(dates)), dtype=int)]
    ax.set_xticks(ticks, [t.strftime('%b %y') for t in ticks])
    ax.set_xlim(dates[0], dates[-1])
    ax.yaxis.set_major_locator(plt.MaxNLocator(6))
    ax.tick_params(axis='both', colors=_MUTED, length=0, labelsize=8.5, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=_RULE, lw=.6)
    ax.grid(axis='x', visible=False)
    ax.axhline(0., color=_MUTED, lw=.7)
    ax.spines[:].set_visible(False)


def _history(result, groups, native, model_name, history):
    p = result.periods
    if (history == '36M' and history not in p.periods and 'inception' in p.periods
            and len(p.native) < 36 and not p.partial_month):
        history = 'inception'
    window = p.periods.get(history)
    if window is None or len(window.cumulative) < 2:
        reason = p.unavailable.get(history, 'Select a horizon with at least two monthly returns.')
        page = _ExecutivePage(result, 2, 'Historical attribution', 'As of',
                              f'{p.as_of:%d %b %Y}', '', 'History unavailable', reason)
        page.text(600, 390, 'History unavailable', 22, _INK, 'center', True)
        page.text(600, 430, 'The snapshot remains available on page 1.', 13, _MUTED, 'center')
        return page.fig
    target = window.cumulative['Active net']
    dates = target.index
    linked = _components(result.linked[history], groups, result.regression.factor_moves.columns)
    status = _coverage(result, dates)
    span = f'{window.baseline:%d %b %Y} to {p.as_of:%d %b %Y}'
    caption = (f'{span}    /    {len(dates)} intervals    /    Cumulative contributions in '
               'percentage points (pp)    /    Black line = fund less benchmark NAV return')
    page = _ExecutivePage(
        result, 2, 'Historical attribution', 'Cumulative net active return',
        _number(target.iloc[-1]*100, 2), 'pp', caption,
        'Last bp = latest monthly effect.    Up / n = positive months over available months'
        ' (zero tolerance 1e-12).    Coverage = fund / benchmark.')
    for i, key in enumerate(_METHODS):
        paths = linked[key]
        y = 108 + (i//2)*350
        x = page.panel(i, y, _titles(model_name)[i], status[i],
                       _number(100*paths.iloc[-1].sum(), 2),
                       result.linked_gaps[history][key].iloc[-1], 'pp')
        _trend(page, x, y, key, paths, native[key].loc[dates], target,
               p.native.loc[dates, 'Active net'], window.baseline)
    return page.fig


class _ResearchPage(_ExecutivePage):
    """Use the executive grid and keep the two executive pages independently reusable."""

    def __init__(self, result, index, title, caption, note):
        p = result.periods
        label = 'Partial month' if p.partial_month else 'Month ended'
        super().__init__(result, index, title, 'Net active return',
                         _bp(p.native['Active net'].iloc[-1]), 'bp',
                         f'{label} {p.as_of:%d %b %Y}    /    '+caption, note)
        self.fig.texts[-1].set_text(f'RESEARCH     /     {index:02}   OF   06')

    def section(self, y, title, detail='', left=30, right=1170):
        self.box(left, y-13, right-left, 26, _LIGHT)
        self.box(left, y-13, 3, 26, _TEAL)
        self.text(left+11, y, title, 12, bold=True)
        self.text(right-10, y, detail, 9.5, _MUTED, 'right')

    def grid(self, y, columns, rows, step, *, left=30, right=1170, size=10, bar=None):
        """Right-align values. A final optional bar uses the signed unrounded contribution."""
        for i, (x, label) in enumerate(columns):
            self.text(x, y, label, size-.5, _MUTED, 'right' if i else 'left', True)
        self.box(left, y+step*.49, right-left, .65, _RULE)
        if bar is not None:
            origin, width, values = bar
            scale = max((abs(v) for v in values if np.isfinite(v)), default=0.) or 1.
            self.box(origin, y+step*.55, .7, len(rows)*step, _MUTED)
        for i, (key, cells, strong) in enumerate(rows):
            cy = y+(i+1)*step
            if strong:
                self.box(left, cy-step*.48, right-left, step*.96, _LIGHT)
            for j, ((x, label), value) in enumerate(zip(columns, cells, strict=True)):
                room = x-columns[j-1][0]-6 if j > 1 else 75
                if j == 0:
                    room = columns[1][0]-left-94
                if j == 1:
                    room = 86
                word = _fit_name(str(value), room, size+int(strong))
                color = _MUTED if word == 'n/a' else _INK
                self.text(x, cy, word, size, color, 'right' if j else 'left', strong,
                          gid=f'{key}:{label}')
            if bar is not None and np.isfinite(values[i]):
                dx = values[i]*width/scale
                self.box(origin+min(dx, 0.), cy-4, abs(dx), 8, _sign(values[i]),
                         gid='bar:'+key)


def _display_rows(series, limit):
    """Group only additive amounts when a large universe would crowd the page."""
    if len(series) <= limit:
        return [(k, [k]) for k in series.index]
    keep = series.abs().nlargest(limit-1).index
    return [(k, [k]) for k in keep] + [('Remaining', series.index.difference(keep).tolist())]


def _pp(value):
    return _number(value*100, 2)


def _holdings_detail(result, window, positions, groups):
    p = result.periods
    page = _ResearchPage(
        result, 3, 'Holdings and booked returns',
        f'Opening weights at {p.portfolio.opening_weights.index[-1]:%d %b %Y}',
        'Gross includes all positions. Signed ledger entries convert gross to net. '
        'Linked effects use the net wealth path. Positive bars favour the fund.')
    cols = [(40, 'Class'), (372, 'Fund w'), (462, 'Base w'), (552, 'Active w'),
            (646, 'Fund bp'), (738, 'Base bp'), (836, 'Active bp'), (932, 'Linked pp')]
    fields = ['Fund weight', 'Base weight', 'Active weight', 'Fund P&L', 'Base P&L', 'Active P&L']
    linked = window.holdings.Instrument.iloc[-1]
    totals = pd.DataFrame({k: groups[k].iloc[-1] for k in fields})
    totals['Linked P&L'] = linked.dot(p.partition)

    def values(label, row):
        return [label, *map(_percent, row.iloc[:3]), *map(_bp, row.iloc[3:6]), _pp(row.iloc[6])]

    def panel(y, data, rows, spacing):
        amounts = [row[1]['Active P&L'] for row in data]
        page.grid(y, rows, [(key, values(name, row), bold) for name, row, key, bold in data],
                  spacing, bar=(1050, 105, amounts))

    page.section(112, 'Opening positions by asset class',
                 f'Monthly bp    /    Linked pp from {window.baseline:%d %b %Y}')
    classes = [(k, totals.loc[keys].sum(), 'class:'+str(k), False) for k, keys in
               _display_rows(totals['Active P&L'], 7)]
    classes.append(('All instruments', totals.sum(), 'gross', True))
    panel(140, classes, cols, min(25, 146/len(classes)))
    page.section(318, 'Largest gains and losses by instrument',
                 'Ranked by active bp    /    Same positions as above')
    leaders, _ = _rank_positions(positions['Active P&L'], 5)
    amounts = positions[fields+['Linked P&L']]
    ranked = [(positions.at[k, 'Name'], amounts.loc[k], 'rank:'+str(k), False)
              for k in leaders.index]
    ranked.append(('Remaining instruments', amounts.drop(leaders.index).sum(), 'remainder', True))
    panel(346, ranked, [(40, 'Instrument'), *cols[1:]], 20)
    page.section(603, 'From gross holdings to net NAV', 'Debits reduce the return of each book')
    ledger = _ledger(result)
    current = ledger.loc[ledger.Close == p.as_of].set_index(['Kind', 'Entry'])
    current['Linked'] = window.holdings.iloc[-1].reindex(current.index)
    gross = totals.sum().iloc[3:]
    rows = [('book', ['Gross holdings', *map(_bp, gross.iloc[:3]), _pp(gross.iloc[3])], False)]
    for name, keys in _display_rows(current.Active, 4):
        v = current.loc[keys, ['Fund', 'Base', 'Active', 'Linked']].sum()
        label = name[1] if isinstance(name, tuple) else 'Remaining ledger entries'
        rows.append(('entry:'+str(name), [label, *map(_bp, v.iloc[:3]), _pp(v.iloc[3])], False))
    target = p.native.iloc[-1][['Portfolio net', 'Benchmark net', 'Active net']]
    net = window.cumulative['Active net'].iloc[-1]
    rows.append(('nav', ['Net NAV', *map(_bp, target), _pp(net)], True))
    page.grid(633, [(40, 'Entry'), (520, 'Fund bp'), (720, 'Base bp'), (930, 'Active bp'),
                    (1158, 'Linked pp')], rows, 22)
    gap = result.native_gaps.Holdings.iloc[-1]
    page.text(40, 793, f'Gap to net active return    {_bp(gap)} bp', 10, _TEAL, bold=True)
    page.text(1158, 793, 'Cash and funding appear where booked. The workbook lists every ID.',
              10, _MUTED, 'right')
    return page.fig


def _brinson_detail(result, window, groups):
    p = result.periods
    page = _ResearchPage(
        result, 4, 'Allocation, selection and interaction',
        'Gross effects use opening group weights and simple returns.',
        'Group returns use zero at zero weight. An asterisk marks nonzero P&L at zero weight. '
        'The net bridge includes the compounding of each book’s ledger.')
    effects = ['Allocation', 'Selection', 'Interaction']
    by_group = _display_rows(groups['Active P&L'].iloc[-1], 8)
    flags = groups['Zero weight with P&L']
    dates = window.cumulative.index
    for monthly in (True, False):
        y, key, fmt, unit = (112, 'month', _bp, 'bp') if monthly else (423, 'period', _pp, 'pp')
        block = p.brinson if monthly else window.brinson
        data = pd.DataFrame({k: block[k].iloc[-1] for k in effects})
        count = flags.loc[dates[-1:] if monthly else dates].sum().sum()
        label = 'Latest month' if monthly else f'Linked from {window.baseline:%d %b %Y}'
        page.section(y, label+'   /   '+unit, f'Group months flagged at zero weight    {count}')
        cols = [(40, 'Group')]
        if monthly:
            cols.extend([(310, 'Fund w'), (395, 'Base w'), (478, 'Fund r'), (561, 'Base r')])
        cols.extend([(659, 'Allocation'), (754, 'Selection'), (849, 'Interaction'), (932, 'Total')])
        rows, bars = [], []
        for name, keys in by_group:
            flagged = flags.loc[dates[-1:] if monthly else dates, keys].any().any()
            cells = [str(name)+(' *' if flagged else '')]
            if monthly:
                for field in ('Fund weight', 'Base weight', 'Fund return', 'Base return'):
                    v = groups[field].iloc[-1][keys]
                    show = len(keys) == 1 or 'weight' in field
                    cells.append(_percent(v.sum()) if show else 'n/a')
            parts = data.loc[keys].sum()
            rows.append((key+':'+str(name), [*cells, *map(fmt, parts), fmt(parts.sum())], False))
            bars.append(parts.sum())
        total = data.sum()
        rows.append((key+':gross', ['Gross active', *(['']*4 if monthly else []),
                                   *map(fmt, total), fmt(total.sum())], True))
        bars.append(total.sum())
        page.grid(y+29, cols, rows, min(31, 188/len(rows)), bar=(1050, 105, bars))
        book = (p.native if monthly else window.cumulative).iloc[-1]
        gap = book['Active net']-book.Bridge-total.sum()
        line = (f"Gross   {fmt(total.sum())} {unit}        +      Net bridge   "
                f"{fmt(book.Bridge)} {unit}        =      Net active   "
                f"{fmt(book['Active net'])} {unit}")
        page.text(40, y+247, line, 12, bold=True, gid=key+':bridge')
        page.text(1158, y+247, f'Gap   {fmt(gap)} {unit}', 11, _TEAL, 'right', True)
    page.section(716, 'How to read the group effects')
    for j, (term, text) in enumerate([
            ('Allocation', 'Active weight × base return'),
            ('Selection', 'Base weight × return difference'),
            ('Interaction', 'Gross effect less allocation and selection')]):
        page.text(40+380*j, 754, term, 11, _TEAL, bold=True)
        page.text(40+380*j, 777, text, 11)
    return page.fig


def _coefficient(x):
    if not np.isfinite(x):
        return 'n/a'
    if x != 0 and (abs(x) < .001 or abs(x) >= 1000):
        return f'{x:+.3g}'
    return _number(x, 4)


def _regression_detail(result, window):
    reg = result.regression
    diag = reg.diagnostics.iloc[-1]
    c = reg.contributions.iloc[-1]
    dates = window.cumulative.index
    page = _ResearchPage(
        result, 5, 'Prior estimates and subsequent returns',
        f'Fit at {diag.Opening:%d %b %Y}    /    EWMA span {reg.span:g} months    /    '
        f'Bartlett HAC with {reg.hac_lags} lags',
        'Alpha is the prior monthly intercept. Slopes are decimal returns per declared unit. '
        'Intervals apply to coefficients. Each trend has its own scale and gaps for missing fits.')
    cutoff = diag['Last included']
    last = f'{cutoff:%d %b %Y}' if pd.notna(cutoff) else 'n/a'
    eff = f'{diag["Effective N"]:.1f}' if pd.notna(diag['Effective N']) else 'n/a'
    page.section(112, 'Prior sample    /    '+_fit_name(diag.Status, 276, 13),
                 f'Last included   {last}      /      N   {int(diag.N)}      /      '
                 f'Effective N   {eff}      /      Weighted R²   {_percent(diag["R squared"])}')
    page.text(40, 151, 'Pointwise 95% intervals and monthly effects', 13, bold=True)
    page.text(1158, 151, f'Rolling estimates over {len(dates)} openings through '
              f'{diag.Opening:%d %b %Y}', 10, _MUTED, 'right')
    factors = reg.factor_moves.columns
    params = [('Intercept', ['Intercept']), *_display_rows(c[factors], 11)]
    cols = [(40, 'Parameter'), (283, 'Unit'), (400, 'Estimate'), (513, 'Lower'),
            (625, 'Upper'), (755, 'Move'), (849, 'Effect bp')]
    rows, bars = [], []
    step = min(45, 394/len(params))
    for i, (k, keys) in enumerate(params):
        alpha = k == 'Intercept'
        fmt = _bp if alpha else _coefficient
        value = c[keys].sum(skipna=False)
        unit, move, ci = '', '', ['']*3
        if len(keys) == 1:
            unit = 'bp / month' if alpha else reg.factor_units[k]
            if not alpha:
                move = _move(reg.factor_moves[k].iloc[-1], unit)
            ci = [fmt(frame[k].iloc[-1]) for frame in (reg.coefficients, reg.lower, reg.upper)]
            trend = reg.coefficients.loc[dates, k]
            ax = page.axes(1010, 182+(i+1)*step-step*.38, 145, step*.76)
            ax.axis('off')
            ax.axhline(0, color=_RULE, lw=.8)
            ax.plot(reg.diagnostics.loc[dates, 'Opening'], trend, color=_BLUE, lw=1.35,
                    marker='.', markersize=2.5, gid='rolling:'+k)
        label = 'Prior alpha' if alpha else k
        rows.append(('reg:'+k, [label, unit, *ci, move, _bp(value)], False))
        bars.append(value)
    page.grid(182, cols, rows, step, bar=(926, 66, bars))
    page.section(615, 'What the prior estimates explained', 'Monthly active contribution in bp')
    net = result.periods.native['Active net'].iloc[-1]
    values = [c.Intercept, c[factors].sum(skipna=False), c.Residual, c.Unattributed, net]
    for i, (label, v) in enumerate(zip(['Prior alpha', 'Systematic', 'Residual', 'Unattributed',
                                       'Net active'], values, strict=True)):
        x = 42+i*228
        page.text(x, 662, label, 11, _MUTED, bold=True)
        page.text(x, 694, _bp(v), 21, _sign(v), bold=True, gid='fit:'+label)
    count = reg.diagnostics.loc[dates, 'Status'].eq('Fitted').sum()
    page.text(40, 742, f'{count} of {len(dates)} fitted months in view. '
              'The residual is the return left after applying the prior fit to this month’s moves.',
              11)
    page.text(40, 777, 'Without an eligible fit or move, the full return is unattributed.', 11)
    page.text(1158, 777, f'Gap    {_bp(net-c.sum())} bp', 11, _TEAL, 'right', True)
    return page.fig


def _model_detail(result, positions, model_name):
    model = result.holdings_factor
    legs = [model.portfolio, model.benchmark, model.active]
    factors = model.factor_returns.columns
    coverage = ' / '.join(_percent(leg.coverage['Covered fraction'].iloc[-1]) for leg in legs[:2])
    cutoff, release = model.snapshot_cutoffs.iloc[-1], model.snapshot_releases.iloc[-1]
    vintage = cutoff.strftime('%d %b %Y') if pd.notna(cutoff) else 'n/a'
    released = release.strftime('%d %b %Y') if pd.notna(release) else 'n/a'
    page = _ResearchPage(
        result, 6, _fit_name(model_name, 325, 26)+'   /   Holdings-based factors',
        f'Vintage {vintage}    /    '
        f'Released {released}    /    '
        f'Gross weight covered, fund / base    {coverage}',
        'Opening exposures apply to subsequent moves. Specific return covers modelled assets. '
        'Outside-model P&L uses actual bookings without rescaling covered weights.')
    page.section(112, 'Opening exposures and monthly effects',
                 'Loadings per unit of factor movement    /    Contributions in bp')
    cols = [(40, 'Factor'), (269, 'Unit'), (376, 'Move'), (475, 'Fund'), (570, 'Base'),
            (664, 'Active'), (759, 'Fund bp'), (852, 'Base bp'), (947, 'Active bp')]
    raw = pd.DataFrame([leg.contributions.iloc[-1] for leg in legs]).fillna(0.)
    rows, bars = [], []
    for k, keys in _display_rows(raw.iloc[2][factors], 11):
        v = raw[keys].sum(axis=1)
        info = ['']*5
        if len(keys) == 1:
            unit = model.factor_units[k]
            info = [unit, _move(model.factor_returns[k].iloc[-1], unit),
                    *[_coefficient(leg.exposures[k].iloc[-1]) for leg in legs]]
        rows.append(('model:'+k, [k, *info, *map(_bp, v)], False))
        bars.append(v.iloc[2])
    page.grid(141, cols, rows, min(34, 268/len(rows)), bar=(1056, 96, bars))
    page.section(451, 'From factors to NAV', 'Contributions in bp', right=595)
    reconciliation = [('Systematic', raw[factors].sum(axis=1))]
    remaining = raw.drop(columns=factors)
    for k, keys in _display_rows(remaining.iloc[2], 8):
        reconciliation.append((k, remaining[keys].sum(axis=1)))
    nav = [leg.returns.iloc[-1] for leg in legs]
    reconciliation += [('Net NAV', nav), ('Gap', nav-raw.sum(axis=1))]
    rows = [('reconcile:'+k, [k, *map(_bp, values)], k == 'Net NAV')
            for k, values in reconciliation]
    page.grid(481, [(40, 'Component'), (348, 'Fund'), (468, 'Base'), (584, 'Active')],
              rows, min(29, 302/len(rows)), right=595)
    outside = positions.loc[positions.Exclusion.ne('')].sort_values(
        'Active weight', key=abs, ascending=False)
    page.section(451, 'Outside the model', f'{len(outside)} positions', left=612)
    if outside.empty:
        page.text(625, 508, 'All held positions are covered.', 11)
    else:
        rows = []
        for k, keys in _display_rows(outside['Active weight'], 9):
            v = outside.loc[keys]
            name = v.Name.iloc[0] if len(keys) == 1 else 'Remaining positions'
            rows.append(('outside:'+str(k), [name, _percent(v['Active weight'].sum()),
                                             _bp(v['Active P&L'].sum())], False))
        page.grid(481, [(624, 'Instrument'), (1040, 'Active w'), (1158, 'Booked bp')],
                  rows, 27, left=612)
        reason = '  /  '.join(outside.Exclusion.unique())
        page.text(624, 750, _fit_name(reason, 532, 11), 10, _RUST, bold=True)
        page.text(624, 779, 'A booked zero can coexist with a missing return.', 10, _MUTED)
    return page.fig


class _MatrixPage(_Page):
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width/72, height/72), facecolor='white', layout='none')


def _matrix_page(result, positions, matrix, model_name):
    """Expand a single appendix page to fit all positions, without shrinking the type."""
    held = positions[positions.Included].sort_values(['Class', 'Name'])
    rows = []
    for label, part in held.groupby('Class', sort=False):
        rows.extend((key, row.Name, [key]) for key, row in part.iterrows())
        rows.append(('class:'+label, label+'   /   subtotal', part.index))
    rows.append(('total', 'Gross holdings', held.index))
    page = _MatrixPage(480+76*len(matrix.columns), 199+17*len(rows))
    p = result.periods
    page.box(0, 0, page.w, 5, _TEAL)
    page.text(30, 25, 'QIS    /    RETURN EXPLAIN     /     INSTRUMENT APPENDIX', 10, _TEAL,
              bold=True)
    page.text(30, 52, model_name+'   /   Active effects by instrument', 19, bold=True)
    pair = f'{p.portfolio.nav.name or "Portfolio"} vs {p.benchmark.nav.name or "Benchmark"}'
    page.text(page.w-30, 52, f'{pair}     /     {p.currency}     /     {p.as_of:%d %b %Y}',
              12, _INK, 'right', True)
    page.text(30, 78, 'Opening active weight and monthly contributions in bp. '
              'Missing model estimates are n/a. Booked P&L remains in Outside. '
              'Class subtotals follow the displayed membership.', 10, _MUTED)
    short = {'Trading and timing': 'Timing', 'Log to simple': 'Log to simple',
             'Outside model': 'Outside', 'Private Equity': 'Priv. equity'}
    labels = ['Active w', *[short.get(k, k) for k in matrix], 'Booked bp']
    page.box(30, 94, page.w-60, 21, _INK)
    page.text(38, 104, 'Instrument', 9, 'white', bold=True)
    for j, label in enumerate(labels):
        page.text(363+76*j, 104, _fit_name(label, 68, 10), 9, 'white', 'right', True)
    for i, (key, name, keys) in enumerate(rows):
        subtotal = not isinstance(keys, list)
        y = 125+17*i
        if subtotal or i % 2 == 0:
            page.box(30, y-8.5, page.w-60, 17, _LIGHT if subtotal else '#F6F9FA')
        page.text(38, y, _fit_name(name, 248, 10), 9, bold=subtotal, gid=f'asset:{key}')
        effects = matrix.loc[keys].sum(min_count=1)
        values = positions.loc[keys, ['Active weight', 'Active P&L']].sum()
        numbers = [values.iloc[0], *effects, values.iloc[1]]
        for j, v in enumerate(numbers):
            text = _bp(v) if j else _percent(v)
            colour = _MUTED if text in ('0.00', '0.0%', 'n/a') else _sign(v)
            page.text(363+76*j, y, text, 9, colour, 'right', subtotal, gid=f'cell:{key}:{j}')
    gross, net = p.native.iloc[-1][['Active gross', 'Active net']]
    ledger = p.holdings.drop(columns='Instrument', level=0).iloc[-1].sum()
    page.text(38, page.h-46, f'Gross   {_bp(gross)} bp      /      Ledger   {_bp(ledger)} bp'
              f'      /      Net   {_bp(net)} bp      /      Gap   {_bp(net-gross-ledger)} bp',
              11, bold=True)
    page.text(38, page.h-23, 'The Matrix and Positions tables retain all identifiers. '
              'Amounts in each column are rounded independently.', 10, _MUTED)
    return page.fig


def generate_return_explain_factsheet(
        result: ReturnExplain, *, history: str = '36M', horizons: Sequence[str] = _DEFAULT_ROWS,
        model_name: str = 'Factor model', top_n: int = 3, use_instrument_names: bool = False,
        instrument_names: Mapping[str, str] | pd.Series | None = None,
        research: bool = False, instrument_matrix: bool = False,
) -> list[plt.Figure]:
    """Render a monthly snapshot and a linked history from a single calculation.

    Choose as_of, horizons and custom_baselines in compute_return_explain_periods.
    Choose span, minimum_history, hac_lags and joint releases in compute_return_explain.
    All pages consume those exact settings and the original MATF vintages. Pass the
    resulting figures to qis.save_figs_to_pdf to install their relative HTML guide.
    For another PDF writer use install_return_explain_guide in the output directory.

    Args:
        result: Monthly ReturnExplain through the selected valuation close.
        history: Precomputed horizon or custom baseline label. For less than 36 months
            use supplied inception history. A single interval gets a history notice.
        horizons: Up to six snapshot labels. Coincident baselines appear only once.
        model_name: Name of the supplied holdings-based model.
        top_n: Number of leading positive and negative positions per side, from 1 to 5.
        use_instrument_names: Display supplied names and disambiguate duplicate names.
        instrument_names: Mapping from identifiers to display names, with ticker fallback.
        research: Append holdings, Brinson, regression and factor detail for a computed
            history. Use inception for a short history or a selected custom baseline.
        instrument_matrix: Also include research and a final instrument-by-factor appendix.

    Returns:
        Two executive figures followed by the requested research pages, six or seven
        figures in total when detail is enabled.

    Raises:
        TypeError: If result is not an aligned ReturnExplain calculation.
        ValueError: If the rank count or horizon selection is invalid, no requested
            snapshot is available or the research period has no computed baseline.
    """
    if not isinstance(result, ReturnExplain):
        raise TypeError('return_explain_report requires compute_return_explain output')
    if isinstance(top_n, bool) or top_n not in range(1, 6) or not isinstance(top_n, int):
        raise ValueError('Choose top_n between 1 and 5')
    if isinstance(horizons, str) or not 1 <= len(horizons) <= 6:
        raise ValueError('Select one to six snapshot horizons')
    p = result.periods
    if p.partial_month and horizons == _DEFAULT_ROWS:
        horizons = ('MTD', 'QTD', 'YTD', 'inception')
    if history not in p.periods and history not in p.unavailable and history != '36M':
        raise ValueError(f'Compute the requested history first: {history}')
    if not any(key in p.periods for key in horizons):
        raise ValueError('Compute at least one requested snapshot horizon')
    names = _name_map(instrument_names) if use_instrument_names else {}
    groups = _groups(result)
    native = _components(result.native, groups, result.regression.factor_moves.columns)
    details = _details(result, history, names) if research or instrument_matrix else None
    pages = [_snapshot(result, groups, native, names, model_name, top_n, horizons),
             _history(result, groups, native, model_name, history)]
    if details is not None:
        label, positions, _, classes, matrix = details
        window = p.periods[label]
        pages.extend([_holdings_detail(result, window, positions, classes),
                      _brinson_detail(result, window, classes),
                      _regression_detail(result, window),
                      _model_detail(result, positions, model_name)])
        if instrument_matrix:
            pages.append(_matrix_page(result, positions, matrix, model_name))
    _link_pages(pages)
    return pages


def take_return_explain(kwargs, portfolios, period):
    """Consume opt-in options, checking both selected NAVs before drawing the report."""
    result = kwargs.pop('return_explain_report')
    if not isinstance(result, ReturnExplain):
        raise TypeError('return_explain_report requires compute_return_explain output')
    if any(kwargs.get(k) is not None for k in ('attribution_report', 'holdings_factor_report')):
        raise ValueError('Select only one attribution appendix')
    HoldingsFactorReport(result.holdings_factor).validate_pair(
        portfolios[0].nav, portfolios[1].nav, period)
    options = dict(kwargs.pop('return_explain_options', {}))
    names = take_instrument_names(kwargs, portfolios)
    if names is not None:
        options.update(instrument_names=names, use_instrument_names=True)
    return result, options
