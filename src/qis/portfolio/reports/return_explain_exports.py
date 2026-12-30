"""Tabular research views of a monthly ReturnExplain, with optional workbook output."""
from collections.abc import Mapping, Sequence
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from qis.portfolio.attribution.return_explain_alignment import ReturnExplain
from qis.portfolio.reports.attribution_factsheet import _name_map
from qis.portfolio.reports.holdings_factor_factsheet import _instrument_labels


def _horizons(p, horizons):
    """Keep only the first label per baseline, including requested unavailable rows."""
    shown, starts = [], set()
    for key in horizons:
        if key in p.periods:
            start = p.periods[key].baseline
            if start not in starts:
                starts.add(start)
                shown.append(key)
        elif key in p.unavailable:
            shown.append(key)
    return shown


def _details(result, history, names):
    """Use the original return and weight grids. Only the period effects are rebased."""
    p, m = result.periods, result.holdings_factor
    if history == '36M' and history not in p.periods and len(p.native) < 36 and not p.partial_month:
        history = 'inception'
    if history not in p.periods:
        raise ValueError(f'Research history needs a computed horizon: {history}')
    period = p.periods[history]
    dates = p.native.index
    assets = m.active.opening_weights.columns
    labels = _instrument_labels(assets, names)
    partition = p.partition.reindex(assets)
    classes = partition.idxmax(axis=1).where(partition.eq(1.).any(axis=1), 'Multiple classes')
    holdings = pd.DataFrame({'Name': labels, 'Class': classes})
    contributions = {}
    groups = {}
    for role, leg, book in [('Fund', m.portfolio, p.portfolio),
                            ('Base', m.benchmark, p.benchmark)]:
        weights = leg.opening_weights.set_axis(dates)
        pnl = book.instrument_pnl.reindex(columns=assets, fill_value=0.)
        holdings[role+' weight'] = weights.iloc[-1]
        holdings[role+' P&L'] = pnl.iloc[-1]
        contributions[role+' weight'] = weights
        contributions[role+' P&L'] = pnl
        w = weights.dot(partition)
        gross = pnl.dot(partition)
        groups[role+' weight'] = w
        groups[role+' P&L'] = gross
        # Same BHB zero-weight convention as the QIS group attribution calculation.
        groups[role+' return'] = gross.div(w.mask(w.eq(0.))).fillna(0.)
    holdings['Active weight'] = m.active.opening_weights.iloc[-1]
    holdings['Active P&L'] = p.holdings.Instrument.iloc[-1]
    holdings['Linked P&L'] = period.holdings.Instrument.iloc[-1]
    held = (holdings['Fund weight'].ne(0.) | holdings['Base weight'].ne(0.)
            | holdings['Fund P&L'].ne(0.) | holdings['Base P&L'].ne(0.))
    holdings['Included'] = held
    holdings['Exclusion'] = m.exclusions.iloc[-1].where(held, '')
    groups['Active weight'] = groups['Fund weight'] - groups['Base weight']
    groups['Active P&L'] = groups['Fund P&L'] - groups['Base P&L']
    groups['Zero weight with P&L'] = p.zero_weight_with_pnl.T.groupby(level=1).any().T
    for key in ('Allocation', 'Selection', 'Interaction'):
        groups[key] = p.brinson[key]
    matrix = m.active.asset_contributions.iloc[-1].unstack('component').reindex(
        index=assets, columns=m.active.asset_contributions.columns.unique('component'))
    # An uncovered name has actual outside-model P&L but no attributed factor return.
    inside = matrix.columns.difference(['Outside model', 'Trading and timing'])
    matrix.loc[m.exclusions.iloc[-1].ne(''), inside] = np.nan
    return history, holdings, contributions, groups, matrix


def _panel(frames, dates, identifiers, heading):
    """Flatten date by identifier grids without dropping ineligible observations."""
    index = pd.MultiIndex.from_product([dates, identifiers], names=['Close', heading])
    return pd.DataFrame({k: v.reindex(index=dates, columns=identifiers).to_numpy().ravel()
                         for k, v in frames.items()}, index=index).reset_index()


def _ledger(result):
    p = result.periods
    parts = []
    for kind, entry in p.holdings.columns:
        if kind == 'Instrument':
            continue
        frame = pd.DataFrame({'Kind': kind, 'Entry': entry}, index=p.native.index)
        for role, book in [('Fund', p.portfolio), ('Base', p.benchmark)]:
            data = book.costs if kind == 'Cost' else book.other_contributions
            sign = -1 if kind == 'Cost' else 1
            frame[role] = sign*data[entry] if data is not None and entry in data else 0.
        frame['Active'] = p.holdings[kind, entry]
        parts.append(frame.rename_axis('Close').reset_index())
    return (pd.concat(parts, ignore_index=True, sort=False) if parts else
            pd.DataFrame(columns=['Close', 'Kind', 'Entry', 'Fund', 'Base', 'Active']))


def _linked(result, history, tables):
    window = result.periods.periods[history]
    paths = result.linked[history]
    dates = window.cumulative.index
    tables['Linked returns'] = window.cumulative.rename_axis('Close').reset_index()
    tables['Linked holdings'] = _panel(
        {'Active P&L': window.holdings.Instrument}, dates,
        window.holdings.Instrument.columns, 'ID')
    tables['Linked Brinson'] = _panel(
        {k: window.brinson[k] for k in ('Allocation', 'Selection', 'Interaction')},
        dates, result.periods.partition.columns, 'Class')
    ledger = window.holdings.drop(columns='Instrument', level=0)
    pieces = []
    for kind, name in ledger.columns:
        pieces.append(pd.DataFrame({
            'Close': dates, 'Kind': kind, 'Entry': name, 'Holdings': ledger[kind, name],
            'Fund bridge': window.portfolio_bridge.get((kind, name), 0.),
            'Base bridge': window.benchmark_bridge.get((kind, name), 0.),
            'Net bridge': window.bridge[kind, name]}))
    if pieces:
        tables['Linked ledger'] = pd.concat(pieces, ignore_index=True, sort=False)
    for name in ('Regression', 'Factors'):
        tables['Linked '+name] = paths[name].rename_axis('Close').reset_index()
    tables['Linked gaps'] = result.linked_gaps[history].rename_axis('Close').reset_index()


def return_explain_tables(
        result: ReturnExplain, *, history: str = '36M', model_name: str = 'Factor model',
        instrument_names: Mapping[str, str] | pd.Series | None = None,
        horizons: Sequence[str] = ('1M', '3M', 'YTD', '12M'),
        source: str = 'QIS monthly return attribution',
) -> dict[str, pd.DataFrame]:
    """Build the same flat, full-precision tables for CSV and Excel.

    Args:
        result: Aligned calculations from compute_return_explain.
        history: Computed period label for rebased effects. Short samples use inception.
        model_name: Label for the supplied holdings-based model.
        instrument_names: Optional display names keyed by original asset identifier.
        horizons: Executive snapshot horizons in display order, with duplicates removed.
        source: Source description or frozen archive identifier for the Settings tab.

    Returns:
        Ordered tables including a field dictionary. Decimal returns and weights are
        unannualised. Only Summary active effects are scaled to basis points. The monthly
        matrix retains uncovered booked P&L separately from unavailable estimates.

    Raises:
        ValueError: If the linked period is unavailable or the name mapping is invalid.
    """
    p, m, reg = result.periods, result.holdings_factor, result.regression
    history, positions, instruments, groups, matrix = _details(
        result, history, _name_map(instrument_names))
    window = p.periods[history]
    dates, assets = p.native.index, positions.index
    opening = p.portfolio.opening_weights.index
    periods = pd.DataFrame({label: part.cumulative.iloc[-1] for label, part in p.periods.items()}).T
    periods.insert(0, 'Opening', [part.baseline for part in p.periods.values()])
    periods.insert(1, 'Close', p.as_of)
    if p.partial_month and horizons == ('1M', '3M', 'YTD', '12M'):
        horizons = ('MTD', 'QTD', 'YTD', 'inception')
    labels = _horizons(p, horizons)
    lookup = ['1M' if k == 'MTD' and '1M' in p.summary.index else k for k in labels]
    summary = p.summary.reindex(lookup).set_axis(labels)[[
        'Portfolio gross', 'Benchmark gross', 'Active gross', 'Costs', 'Other',
        'Portfolio net', 'Benchmark net', 'Active net']].copy()
    for col in ('Active gross', 'Costs', 'Other', 'Active net'):
        summary[col] *= 10000.
    summary.columns = ['Fund gross', 'Base gross', 'Gross active bp', 'Costs bp', 'Other bp',
                       'Fund net', 'Base net', 'Net active bp']
    settings = {
        'Fund': str(p.portfolio.nav.name or 'Portfolio'),
        'Benchmark': str(p.benchmark.nav.name or 'Benchmark'), 'Currency': p.currency,
        'As of': p.as_of.isoformat(), 'Partial month': str(p.partial_month),
        'Linked period': history, 'Baseline': window.baseline.isoformat(), 'Model': model_name,
        'Asset return convention': m.model_return_type.name, 'EWMA span': str(reg.span),
        'Minimum prior months': str(reg.minimum_history), 'Bartlett lags': str(reg.hac_lags),
        'Interval': 'Pointwise 95% HAC', 'Input': source,
        'Availability': ('At close' if pd.DatetimeIndex(reg.diagnostics['Joint release']).equals(
            dates) else 'See Fit diagnostics for joint releases'),
        'Missing values': 'Blank means unavailable. Recorded zero is numeric.',
        'Signs': 'Fund less benchmark. Positive cost debits enter the ledger negatively.',
        'Timing': 'Opening weights and exposures apply through the subsequent close.',
        **{f'Unavailable {key}': reason for key, reason in p.unavailable.items()}}
    tables = {
        'Summary': summary.rename_axis('Period').reset_index(),
        'Periods': periods.rename_axis('Period').reset_index(),
        'Positions': positions.rename_axis('ID').reset_index(),
        'Matrix': matrix.rename_axis('ID').reset_index(),
        'Settings': pd.DataFrame(list(settings.items()), columns=['Setting', 'Value'])}
    native = p.native.copy()
    native.insert(0, 'Opening', opening)
    native['Fund NAV'] = p.portfolio.nav.loc[dates]
    native['Base NAV'] = p.benchmark.nav.loc[dates]
    tables['Monthly returns'] = native.rename_axis('Close').reset_index()
    tables['Ledger'] = _ledger(result)
    instruments.update({'Active weight': m.active.opening_weights.set_axis(dates),
                        'Active P&L': p.holdings.Instrument, 'Exclusion': m.exclusions})
    if p.valuation_flags is not None:
        instruments['Valuation flag'] = p.valuation_flags
    tables['Holdings'] = _panel(instruments, dates, assets, 'ID')
    tables['Membership'] = p.partition.rename_axis('ID').reset_index()
    tables['Classes'] = _panel(groups, dates, p.partition.columns, 'Class')
    params = reg.coefficients.columns
    estimates = _panel({'Estimate': reg.coefficients, 'HAC SE': reg.hac_se, 'Lower': reg.lower,
                        'Upper': reg.upper, 'Move': reg.factor_moves,
                        'Contribution': reg.contributions}, dates, params, 'Parameter')
    estimates['Unit'] = estimates.Parameter.map({'Intercept': 'monthly return', **m.factor_units})
    tables['Estimates'] = estimates
    tables['Fit diagnostics'] = reg.diagnostics.rename_axis('Close').reset_index()
    tables['Fit samples'] = pd.DataFrame(
        [(k, d) for k, sample in reg.sample_dates.items() for d in sample],
        columns=['Close', 'Prior close'])
    tables['Regression'] = reg.contributions.rename_axis('Close').reset_index()
    tables['Factor effects'] = m.active.contributions.rename_axis('Close').reset_index()
    factors = m.factor_returns.columns
    loadings = {'Move': m.factor_returns}
    coverage = pd.DataFrame({'Opening': opening, 'Cutoff': m.snapshot_cutoffs.to_numpy(),
                             'Released': m.snapshot_releases.to_numpy()}, index=dates)
    for role, leg in [('Fund', m.portfolio), ('Base', m.benchmark), ('Active', m.active)]:
        loadings[role+' exposure'] = leg.exposures.set_axis(dates)
        loadings[role+' contribution'] = leg.contributions[factors]
        for col in leg.coverage:
            coverage[role+' '+col.lower()] = leg.coverage[col].to_numpy()
        coverage[role+' gap'] = leg.nav_gap
    tables['Coverage'] = coverage.rename_axis('Close').reset_index()
    exposures = _panel(loadings, dates, factors, 'Factor')
    exposures['Unit'] = exposures.Factor.map(m.factor_units)
    tables['Exposures'] = exposures
    effects = {col: m.active.asset_contributions[col] for col in matrix}
    for col in matrix.columns.difference(['Outside model', 'Trading and timing']):
        effects[col] = effects[col].mask(m.exclusions.ne(''))
    tables['Asset effects'] = _panel(effects, dates, assets, 'ID')
    tables['Native gaps'] = result.native_gaps.rename_axis('Close').reset_index()
    _linked(result, history, tables)
    tables['Fields'] = pd.DataFrame(
        [(key, field, _unit(key, field, frame[field])) for key, frame in tables.items()
         for field in frame], columns=['Table', 'Field', 'Unit or meaning'])
    return tables


def _unit(table, field, values):
    if pd.api.types.is_datetime64_any_dtype(values):
        return 'Timestamp'
    if table == 'Membership' and field != 'ID':
        return 'Class fraction'
    if field in ('ID', 'Name', 'Class', 'Entry', 'Period', 'Parameter', 'Factor'):
        return 'Original instrument identifier' if field == 'ID' else 'Label'
    if field in ('Move', 'Unit'):
        return 'Declared factor unit'
    if field in ('Estimate', 'HAC SE', 'Lower', 'Upper') or field.endswith(' exposure'):
        return 'Decimal return per move unit, monthly return for intercept'
    if field.endswith(' bp'):
        return 'Basis points'
    if field.endswith(' NAV'):
        return 'NAV level'
    if field.endswith((' weight', ' fraction')) or field == 'R squared':
        return 'Fraction'
    if field in ('N', 'Effective N', 'HAC lags'):
        return 'Observations'
    if pd.api.types.is_bool_dtype(values):
        return 'Flag'
    if not pd.api.types.is_numeric_dtype(values):
        return 'Text'
    if table.startswith('Linked'):
        return 'Cumulative decimal return from selected baseline'
    if field == 'Linked P&L' or table == 'Periods':
        return 'Cumulative decimal return'
    return 'Decimal return'


def save_return_explain_csv(tables: Mapping[str, pd.DataFrame], path: str | Path) -> Path:
    """Write one UTF-8 CSV per table with original identifiers and unrounded numbers.

    Args:
        tables: Output of return_explain_tables.
        path: Destination ZIP file.

    Returns:
        Path of the saved archive. No spreadsheet writer is imported.

    Raises:
        OSError: If the destination cannot be created or written.
    """
    path = Path(path)
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as archive:
        for title, frame in tables.items():
            archive.writestr(title+'.csv', frame.to_csv(index=False, lineterminator='\n'))
    return path


def save_return_explain_workbook(tables: Mapping[str, pd.DataFrame], path: str | Path) -> Path:
    """Stream QIS results into a filterable Excel workbook with Summary first.

    Args:
        tables: Ordered tables from return_explain_tables, including Settings and Fields.
        path: Destination XLSX file.

    Returns:
        Path of the saved workbook. Calculations belong to the original QIS result.

    Raises:
        ImportError: When the Excel writer is unavailable.
        ValueError: If the supplied tables exceed worksheet limits.
    """
    try:
        from openpyxl import Workbook
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise ImportError('Excel export requires openpyxl. CSV and PDF remain available.') from exc
    if any(len(df) > 1048571 or len(df.columns) > 16383 for df in tables.values()):
        raise ValueError('Table exceeds Excel limits. Use the CSV export.')
    workbook = Workbook(write_only=True)
    settings = tables['Settings'].set_index('Setting').Value
    label = f"{settings['Fund']} vs {settings['Benchmark']}   {settings['Currency']}"
    title = label+'   '+settings['As of'][:10]
    navy = '102F46'
    header = PatternFill('solid', fgColor=navy)
    highlight = PatternFill('solid', fgColor='E4F0F3')
    body = Font(name='Helvetica Neue', size=10, color=navy)
    strong = Font(name='Helvetica Neue', size=10, bold=True, color=navy)
    white = Font(name='Helvetica Neue', size=10, bold=True, color='FFFFFF')
    formats = {'Timestamp': 'yyyy-mm-dd', 'Fraction': '0.00%;[Red](0.00%);0.00%',
               'Basis points': '+0.00;[Red]-0.00;0.00', 'Observations': '0.##',
               'NAV level': '#,##0.0000'}
    for name, df in tables.items():
        ws = workbook.create_sheet(name)
        ws.sheet_view.showGridLines = False
        ws.column_dimensions['A'].width = 2
        if name != 'Summary':
            ws.freeze_panes = 'C6'
            ws.auto_filter.ref = f'B5:{get_column_letter(len(df.columns)+1)}{len(df)+5}'
        ws.row_dimensions[2].height = 22
        ws.row_dimensions[5].height = 31
        ws.sheet_format.defaultRowHeight = 15

        def cell(value, font=body):
            obj = WriteOnlyCell(ws, value)
            if isinstance(value, str):
                obj.data_type = 's'
            obj.font = font
            return obj

        headings, codes = [None], []
        for j, col in enumerate(df, 2):
            series = df[col]
            unit = _unit(name, col, series)
            code = formats.get(unit, '0.00000000')
            if name == 'Summary' and col != 'Period' and not col.endswith(' bp'):
                code = '0.0%;[Red](0.0%);0.0%'
            elif unit.startswith('Decimal return per'):
                code = '0.000000'
            codes.append(code)
            width = max(16, len(str(col))+5)
            if unit in ('Text', 'Original instrument identifier', 'Label') and len(df):
                width = max(width, min(115, int(series.fillna('').astype(str).str.len().max())+6))
            ws.column_dimensions[get_column_letter(j)].width = width
            obj = cell(str(col), white)
            obj.fill = header
            obj.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            headings.append(obj)
        ws.append([])
        large = Font(name='Helvetica Neue', size=14, bold=True, color=navy)
        ws.append([None, cell(title, large)])
        ws.append([None, cell(name, strong)])
        ws.append([])
        ws.append(headings)
        for row in df.itertuples(index=False, name=None):
            output = [None]
            for j, value in enumerate(row):
                if pd.isna(value) or value == '':
                    output.append(None)
                    continue
                if isinstance(value, pd.Timestamp) and value.tz is not None:
                    value = value.isoformat()
                accent = name == 'Summary' and j == len(row)-1
                obj = cell(value, strong if accent else body)
                if accent:
                    obj.fill = highlight
                if obj.data_type == 'n':
                    obj.number_format = codes[j]
                elif obj.data_type == 'd':
                    intraday = value != pd.Timestamp(value).normalize()
                    obj.number_format = 'yyyy-mm-dd hh:mm' if intraday else 'yyyy-mm-dd'
                output.append(obj)
            ws.append(output)
    workbook.save(path)
    return Path(path)
