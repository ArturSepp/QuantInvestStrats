"""Opt-in, native-grid period accounting for a funded portfolio and benchmark."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from qis.portfolio.attribution.brinson import _link_effects, compute_brinson_attribution_table
from qis.portfolio.attribution.group_exposures import resolve_group_partition
from qis.portfolio.attribution.holdings_factor import AttributionBook
from qis.portfolio.attribution.return_attribution import _book, _levels


_TOL = 1e-12
_DEFAULTS = ('1M', '3M', 'YTD', '12M', '36M', 'inception')


@dataclass(frozen=True)
class AttributionPeriod:
    """Paths from one opening NAV, in cumulative decimal return units.

    Attributes:
        baseline: Actual opening timestamp, excluded from the close-dated tables.
        cumulative: Portfolio and benchmark gross and net returns, active differences
            and Bridge (active net less active gross, before allocating to entries).
        holdings: Net active contributions by (Instrument, Cost or Other, identifier).
        brinson: Gross active effects by (effect, group), without duplicate totals.
        portfolio_bridge: Signed portfolio net-minus-gross effects by ledger entry.
        benchmark_bridge: Corresponding benchmark effects, on benchmark wealth.
        bridge: Portfolio bridge less benchmark bridge by entry.
        gaps: Signed target less accounted effects, including the bridged Brinson gap.
    """

    baseline: pd.Timestamp
    cumulative: pd.DataFrame
    holdings: pd.DataFrame
    brinson: pd.DataFrame
    portfolio_bridge: pd.DataFrame
    benchmark_bridge: pd.DataFrame
    bridge: pd.DataFrame
    gaps: pd.DataFrame


@dataclass(frozen=True)
class ReturnExplainPeriods:
    """Original books and matched accounting views through a single valuation date.

    Attributes:
        portfolio: Opening weights, close P&L, positive cost debits and signed other entries.
        benchmark: Same fields for the base. Each book retains its own instrument universe.
        currency: Common currency of the books.
        as_of: Exact common NAV close.
        partial_month: True for an explicitly admitted unfinished month.
        partition: Asset by group fractions applied to both books.
        valuation_flags: Supplied close-by-instrument flags, without imputation.
        zero_weight_with_pnl: Per-leg group flags on closing dates.
        native: Simple returns on the original intervals.
        holdings: Signed native active effects by (kind, identifier).
        brinson: Native gross allocation, selection and interaction by group.
        gaps: Signed native accounting differences before rounding.
        periods: Rebased windows by requested label, including coextensive aliases.
        unavailable: Missing horizons mapped to human-readable reasons.
        summary: Endpoints by available label. Costs and Other are signed bridge effects.
    """

    portfolio: AttributionBook
    benchmark: AttributionBook
    currency: str
    as_of: pd.Timestamp
    partial_month: bool
    partition: pd.DataFrame
    valuation_flags: pd.DataFrame | None
    zero_weight_with_pnl: pd.DataFrame
    native: pd.DataFrame
    holdings: pd.DataFrame
    brinson: pd.DataFrame
    gaps: pd.DataFrame
    periods: dict[str, AttributionPeriod]
    unavailable: dict[str, str]
    summary: pd.DataFrame


def _calendar(dates, month_ends, as_of, allow_partial_month):
    # DatetimeIndex.is_month_end can depend on inferred frequency, even for identical dates.
    ends = (dates[dates.day == dates.days_in_month] if month_ends is None
            else pd.DatetimeIndex(month_ends))
    if not ends.isin(dates).all() or not ends.is_monotonic_increasing:
        raise ValueError('month_ends must be ordered, actual NAV dates')
    by_month = {(d.year, d.month): d for d in ends}
    if len(by_month) != len(ends):
        raise ValueError('Supply at most one valuation close per month')
    if as_of is None:
        if not allow_partial_month and not len(ends):
            raise ValueError('No completed month. Supply month_ends or allow a partial month')
        end = dates[-1] if allow_partial_month else ends[-1]
    else:
        end = pd.Timestamp(as_of)
    if end not in dates or end == dates[0]:
        raise ValueError('as_of must be a common NAV close with an earlier baseline')
    partial = end not in ends
    if partial and not allow_partial_month:
        raise ValueError('A partial month requires allow_partial_month=True')
    return end, partial, by_month


def _baselines(dates, closes, partial, horizons, custom):
    """Locate calendar boundaries, never a nearest prior mark."""
    end = dates[-1]
    selected, missing = {}, {}
    for key in (horizons,) if isinstance(horizons, str) else horizons:
        if key == 'inception':
            selected[key] = dates[0]
            continue
        if key in ('MTD', 'QTD', 'YTD'):
            months = {'MTD': 1, 'QTD': (end.month-1) % 3 + 1, 'YTD': end.month}[key]
        elif re.fullmatch('[1-9][0-9]*M', key):
            if partial:
                missing[key] = 'Requires a completed month. Select MTD for a partial month.'
                continue
            months = int(key[:-1])
        else:
            raise ValueError(f'Unknown horizon {key!r}')
        year, month = divmod(12*end.year + end.month-1 - months, 12)
        opening = closes.get((year, month+1))
        if opening is None:
            missing[key] = f'Missing closing NAV for {year:04d}-{month+1:02d}'
        else:
            selected[key] = opening
    for label, value in custom.items():
        if (not label or label in ('inception', 'MTD', 'QTD', 'YTD')
                or re.fullmatch('[0-9]+M', label)):
            raise ValueError(f'Reserved or empty custom horizon {label!r}')
        opening = pd.Timestamp(value)
        if opening not in dates[:-1]:
            missing[label] = 'Custom baseline must be an observed NAV strictly before as_of'
        else:
            selected[label] = opening
    return selected, missing


def _prepare(book, grid, end):
    weights, pnl, entries = _book(book, grid)
    closes = grid[1:][grid[1:] <= end]
    costs = entries.iloc[:, :0] if book.costs is None else entries[book.costs.columns]
    other = entries.drop(columns=costs.columns)
    # Keep the original debit sign on the book and signed effects in the contribution table.
    sliced = AttributionBook(
        book.nav.loc[:end].copy(), weights.loc[closes].set_axis(grid[:len(closes)]),
        instrument_pnl=pnl.loc[closes],
        costs=None if book.costs is None else -costs.loc[closes],
        other_contributions=None if book.other_contributions is None else other.loc[closes])
    effects = pd.concat({'Instrument': pnl, 'Cost': costs, 'Other': other},
                        axis=1, sort=False).loc[closes]
    return sliced, effects


def _gross_effects(p, b, partition):
    pw = p.opening_weights.set_axis(p.instrument_pnl.index)
    bw = b.opening_weights.set_axis(b.instrument_pnl.index)
    _, _, allocation, selection, interaction = compute_brinson_attribution_table(
        strategy_pnl=p.instrument_pnl, benchmark_pnl=b.instrument_pnl,
        strategy_weights=pw, benchmark_weights=bw, lookthrough_matrix=partition,
        is_exclude_interaction_term=False, is_linked=False)
    effects = pd.concat({'Allocation': allocation, 'Selection': selection,
                         'Interaction': interaction}, axis=1, sort=False)
    effects = effects.drop(columns='Total Sum', level=1)
    flags = {}
    for key, w, pnl in [('Portfolio', pw, p.instrument_pnl), ('Benchmark', bw, b.instrument_pnl)]:
        membership = partition.loc[w.columns]
        flags[key] = w.dot(membership).eq(0.) & pnl.dot(membership).ne(0.)
    return effects, pd.concat(flags, axis=1, sort=False)


def _check(gaps):
    values = gaps.to_numpy()
    bad = np.argwhere(~np.isfinite(values) | (np.abs(values) > _TOL))
    if len(bad):
        i, j = bad[0]
        raise ValueError(f'{gaps.columns[j]} gap at {gaps.index[i]}: {values[i, j]:.12g}')


def _totals(pg, pn, bg, bn):
    return pd.DataFrame({'Portfolio gross': pg, 'Portfolio net': pn, 'Benchmark gross': bg,
                         'Benchmark net': bn, 'Active gross': pg-bg, 'Active net': pn-bn,
                         'Bridge': (pn-bn) - (pg-bg)})


def _bridge(entries, net, gross):
    ledger = entries.loc[net.index].drop(columns='Instrument', level=0)
    if ledger.empty:
        return ledger
    return _link_effects(ledger, net, gross).cumsum()


def _period(start, p, b, pe, be, native, holdings, brinson):
    r = native.loc[native.index > start]
    pg, pn = r['Portfolio gross'], r['Portfolio net']
    bg, bn = r['Benchmark gross'], r['Benchmark net']
    total = _totals((1. + pg).cumprod()-1., p.nav.loc[r.index]/p.nav.at[start]-1.,
                    (1. + bg).cumprod()-1., b.nav.loc[r.index]/b.nav.at[start]-1.)
    h = _link_effects(holdings.loc[r.index], pn, bn).cumsum()
    effects = _link_effects(brinson.loc[r.index], pg, bg).cumsum()
    pb, bb = _bridge(pe, pn, pg), _bridge(be, bn, bg)
    bridge = pb.subtract(bb, fill_value=0.)
    # The active difference of two linked absolute bridges retains the compounding
    # effect of identical dated fee rates on different wealth paths.
    gaps = pd.DataFrame(index=r.index)
    for role, leg in [('Portfolio', pb), ('Benchmark', bb)]:
        gaps[role] = total[role+' net'] - total[role+' gross'] - leg.sum(axis=1, skipna=False)
    explained = effects.sum(axis=1, skipna=False)
    adjustments = bridge.sum(axis=1, skipna=False)
    gaps['Holdings'] = total['Active net'] - h.sum(axis=1, skipna=False)
    gaps['Brinson'] = total['Active gross'] - explained
    gaps['Bridge'] = total['Bridge'] - adjustments
    gaps['Net bridge'] = total['Active net'] - explained - adjustments
    _check(gaps)
    return AttributionPeriod(start, total, h, effects, pb, bb, bridge, gaps)


def _summary(periods):
    rows = {}
    for label, window in periods.items():
        if label == 'MTD' and '1M' in periods:
            continue
        row = window.cumulative.iloc[-1].to_dict()
        ledger = window.bridge.iloc[-1]
        for kind, field in [('Cost', 'Costs'), ('Other', 'Other')]:
            row[field] = ledger[ledger.index.get_level_values(0) == kind].sum()
        row['Gap'] = window.gaps['Bridge'].iloc[-1]
        rows[label] = row
    return pd.DataFrame.from_dict(rows, orient='index')


def compute_return_explain_periods(
        portfolio: AttributionBook, *, benchmark: AttributionBook, currency: str,
        groups: pd.Series | None = None, lookthrough_matrix: pd.DataFrame | None = None,
        valuation_flags: pd.DataFrame | None = None, horizons: Sequence[str] = _DEFAULTS,
        as_of: pd.Timestamp | str | None = None, month_ends: pd.DatetimeIndex | None = None,
        allow_partial_month: bool = False,
        custom_baselines: Mapping[str, pd.Timestamp | str] | None = None,
) -> ReturnExplainPeriods:
    """Rebase native holdings, gross Brinson and signed ledger effects at each opening.

    Simple returns and effects are decimals, without annualisation. Net performance uses
    the observed NAV ratios. Gross is the sum of instrument P&L per opening NAV, before
    all additional entries. Costs are positive inputs with a negative contribution.

    Args:
        portfolio: Funded book including the opening NAV and actual instrument P&L.
        benchmark: Comparison book on the same native dates.
        currency: Shared reporting currency. No FX conversion is performed.
        groups: Static instrument classifications covering both books.
        lookthrough_matrix: Optional fractional overrides for the classifications.
        valuation_flags: Optional close-by-instrument status panel on the native grid.
        horizons: Positive month counts like 1M, 3M or 36M, MTD, QTD, YTD or inception.
        as_of: Exact endpoint. Defaults to the latest completed month unless partial
            reporting is enabled, in which case it defaults to the last NAV.
        month_ends: Actual monthly valuation closes for a non-calendar schedule, such
            as a last trading day. Default uses calendar month-end observations only.
        allow_partial_month: Permit a partial close for to-date, inception or custom views.
        custom_baselines: Labels mapped to exact opening NAV timestamps. Effects begin
            with the first interval after the supplied opening. All views end at as_of.

    Returns:
        Native inputs, linked paths and a summary. Missing baselines are reported
        separately. MTD and 1M share one summary row at a completed month-end.

    Raises:
        ValueError: For invalid books, calendar or group inputs, or any absolute
            reconciliation discrepancy exceeding 1e-12 in decimal returns.
    """
    grid = _levels(portfolio).index
    if not _levels(benchmark).index.equals(grid) or not currency.strip():
        raise ValueError('Require common NAV dates and a reporting currency')
    end, partial, closes = _calendar(grid, month_ends, as_of, allow_partial_month)
    p, pe = _prepare(portfolio, grid, end)
    b, be = _prepare(benchmark, grid, end)
    assets = p.opening_weights.columns.union(b.opening_weights.columns, sort=False)
    partition = resolve_group_partition(groups, assets, lookthrough_matrix)
    if valuation_flags is not None:
        if (not valuation_flags.index.equals(grid[1:]) or not valuation_flags.columns.is_unique
                or not valuation_flags.columns.isin(assets).all()):
            raise ValueError('Valuation flags need matching closes and known unique instruments')
        valuation_flags = valuation_flags.loc[:end].copy()

    holdings = pe.subtract(be, fill_value=0.)
    brinson, zero = _gross_effects(p, b, partition)
    pg = p.instrument_pnl.sum(axis=1)
    bg = b.instrument_pnl.sum(axis=1)
    if pg.le(-1.).any() or bg.le(-1.).any():
        raise ValueError('Gross returns must exceed -100% for linking')
    pn = p.nav.pct_change(fill_method=None).iloc[1:]
    bn = b.nav.pct_change(fill_method=None).iloc[1:]
    native = _totals(pg, pn, bg, bn)
    gaps = pd.DataFrame({'Portfolio': pn-pe.sum(axis=1), 'Benchmark': bn-be.sum(axis=1),
                         'Holdings': pn-bn-holdings.sum(axis=1),
                         'Brinson': pg-bg-brinson.sum(axis=1)})
    _check(gaps)
    selected, missing = _baselines(p.nav.index, closes, partial, horizons,
                                   custom_baselines or {})
    periods, cache = {}, {}
    for label, start in selected.items():
        if start not in cache:
            cache[start] = _period(start, p, b, pe, be, native, holdings, brinson)
        periods[label] = cache[start]
    return ReturnExplainPeriods(p, b, currency, end, partial, partition, valuation_flags, zero,
                                native, holdings, brinson, gaps, periods, missing,
                                _summary(periods))
