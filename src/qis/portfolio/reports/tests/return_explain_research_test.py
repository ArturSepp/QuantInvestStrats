"""Numerical, layout and export checks for the opt-in return research pages."""
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from qis.portfolio.reports.return_explain_exports import (
    return_explain_tables, save_return_explain_csv, save_return_explain_workbook,
)
from qis.file_utils import save_figs_to_pdf
from qis.portfolio.reports.return_explain_factsheet import (
    generate_return_explain_factsheet, install_return_explain_guide,
)
from qis.portfolio.reports.tests.return_explain_factsheet_test import _example, _values


@pytest.fixture(autouse=True)
def _cleanup():
    before = set(plt.get_fignums())
    yield
    for figure in set(plt.get_fignums())-before:
        plt.close(figure)


@pytest.fixture(scope='module')
def result():
    return _example()[0]


def test_pdf_methods_follow_reordered_pages_and_bytes(tmp_path, result):
    pages = generate_return_explain_factsheet(result, instrument_matrix=True)
    topics = ['month', 'history', 'holdings', 'brinson', 'regression', 'matf', 'instruments']
    ordered = [pages[-1], plt.figure(), *pages[:-1]]
    pdf = save_figs_to_pdf(ordered, 'methods', local_path=str(tmp_path), add_current_date=False)
    guide, = tmp_path.glob('*.html')
    assert install_return_explain_guide(tmp_path) == guide
    content = guide.read_text(encoding='utf-8')
    urls = re.findall(rb'/URI\s*\(([^)]*)\)', Path(pdf).read_bytes())
    assert len(urls) == 14
    for i, topic in enumerate([topics[-1], *topics[:-1]]):
        web, local = [url.decode() for url in urls[2*i:2*i+2]]
        base = 'https://quantinveststrats.readthedocs.io/en/stable/factsheets_and_reporting.html'
        assert web == f'{base}#return-explain-{topic}'
        assert local == f'{guide.name}#return-explain-{topic}'
        section = content.split(f'<section id="return-explain-{topic}">')[1].split('</section>')[0]
        assert f'href="{web}"' in section and '<h2>' in section
    assert len(set(urls)) == 14
    guide.write_text('preserve', encoding='utf-8')
    with pytest.raises(ValueError, match='Unexpected'):
        install_return_explain_guide(tmp_path)
    assert guide.read_text(encoding='utf-8') == 'preserve'


def test_same_executive_and_signed_research(result):
    short = generate_return_explain_factsheet(result)
    pages = generate_return_explain_factsheet(result, research=True)
    assert len(short) == 2 and len(pages) == 6
    for first, second in zip(short, pages[:2], strict=True):
        first.canvas.draw()
        second.canvas.draw()
        np.testing.assert_array_equal(first.canvas.buffer_rgba(), second.canvas.buffer_rgba())
    holdings, brinson = map(_values, pages[2:4])
    gross = 10000*result.periods.native['Active gross'].iloc[-1]
    assert holdings['gross:Active bp'] == brinson['month:gross:Total'] == f'{gross:+.2f}'
    assert holdings['nav:Active bp'] == f'{gross-8:+.2f}'
    linked = result.periods.periods['36M'].cumulative.iloc[-1]
    assert brinson['period:gross:Total'] == f"{100*linked['Active gross']:+.2f}"
    pnl = result.periods.holdings.Instrument.iloc[-1]
    assert next(k for k in holdings if k.startswith('rank:')) == f'rank:{pnl.idxmax()}:Instrument'
    assert _values(pages[5])['reconcile:Net NAV:Active'] == holdings['nav:Active bp']


def test_rolling_coefficients_and_unavailable_history(result):
    pages = generate_return_explain_factsheet(result, history='selected', research=True)
    fit = result.regression
    for key, axis in zip(fit.coefficients, pages[4].axes, strict=True):
        line = axis.lines[-1]
        np.testing.assert_array_equal(line.get_ydata(), fit.coefficients[key].tail(14))
        np.testing.assert_array_equal(line.get_xdata(), fit.diagnostics.Opening.tail(14))
    assert _values(pages[4])['reg:Intercept:Lower'] == f'{fit.lower.Intercept.iloc[-1]*1e4:+.2f}'
    assert _values(pages[4])['reg:Yield:Unit'] == 'bp'
    single = _example(1)[0]
    page = generate_return_explain_factsheet(single, research=True)[4]
    assert _values(page)['fit:Residual'] == 'n/a'
    net = single.periods.native['Active net'].iat[0]
    assert _values(page)['fit:Unattributed'] == f"{net*1e4:+.2f}"


def test_missing_effects_and_duplicate_names():
    case, prices = _example(missing=True)
    a, b = prices.columns[:2]
    names = {a: 'Long name '*10, b: 'Long name '*10}
    tables = return_explain_tables(case, instrument_names=names)
    pages = generate_return_explain_factsheet(case, instrument_matrix=True,
                                             use_instrument_names=True, instrument_names=names)
    assert len(pages) == 7
    cells = _values(pages[-1])
    assert a in cells['asset:'+a] and b in cells['asset:'+b]
    assert cells['cell:'+a+':1'] == 'n/a'
    assert tables['Matrix'].Market.isna().all()
    assert tables['Asset effects'].Specific.tail(len(prices.columns)).isna().all()
    assert _values(pages[4])['reg:Yield:Move'] == 'n/a'
    np.testing.assert_allclose(tables['Matrix']['Outside model'], tables['Positions']['Active P&L'])


def test_tables_rebased_on_requested_opening(result):
    tables = return_explain_tables(result, history='selected', horizons=['MTD', '1M', '12M'])
    assert tables['Summary'].Period.tolist() == ['MTD', '12M']
    np.testing.assert_allclose(tables['Summary']['Net active bp'],
                               1e4*result.periods.summary.loc[['1M', '12M'], 'Active net'])
    assert tables['Linked returns'].shape[0] == 14
    assert tables['Linked Brinson'].Close.min() == result.periods.native.index[-14]
    np.testing.assert_allclose(tables['Ledger'].Active, -.0008)
    pos = tables['Positions']
    actual = pos['Linked P&L'].sum()+tables['Linked ledger'].Holdings.iloc[-1]
    assert actual == pytest.approx(result.periods.summary.at['selected', 'Active net'], abs=1e-12)
    assert len(tables['Fit samples']) == result.regression.diagnostics.N.sum()
    with pytest.raises(ValueError, match='computed horizon'):
        return_explain_tables(result, history='not a period')


def test_csv_and_pdf_without_excel(monkeypatch, tmp_path, result):
    for name in ['openpyxl', 'xlsxwriter']:
        monkeypatch.setitem(sys.modules, name, None)
    tables = return_explain_tables(result)
    with pytest.raises(ImportError, match='openpyxl'):
        save_return_explain_workbook(tables, tmp_path/'unused.xlsx')
    with ZipFile(save_return_explain_csv(tables, tmp_path/'tables.zip')) as archive:
        assert archive.namelist() == [name+'.csv' for name in tables]
        with archive.open('Holdings.csv') as stream:
            saved = pd.read_csv(stream, parse_dates=['Close'], float_precision='round_trip',
                                keep_default_na=False)
        pd.testing.assert_frame_equal(saved, tables['Holdings'])
    pages = generate_return_explain_factsheet(result, research=True)
    pages[-1].savefig(tmp_path/'factors.pdf')
    assert (tmp_path/'factors.pdf').read_bytes().startswith(b'%PDF-')


def test_workbook_readback(tmp_path, result):
    path = tmp_path/'research.xlsx'
    name = '=literal instrument name'
    key = result.periods.partition.index[0]
    tables = return_explain_tables(result, instrument_names={key: name})
    try:
        import openpyxl
    except ImportError:
        with pytest.raises(ImportError, match='openpyxl'):
            save_return_explain_workbook(tables, path)
        return
    workbook = openpyxl.load_workbook(save_return_explain_workbook(tables, path), read_only=True)
    try:
        assert workbook.active.title == 'Summary'
        assert workbook.sheetnames == list(tables)
        assert workbook['Summary']['J6'].value == pytest.approx(tables['Summary'].iloc[0, -1])
        assert workbook['Monthly returns']['B6'].value == result.periods.native.index[0]
        assert workbook['Positions']['B6'].value == key
        assert workbook['Positions']['C6'].data_type == 's'
        assert workbook['Positions']['C6'].value == name
        assert workbook['Estimates']['D6'].value is None
        assert workbook['Ledger']['G6'].value == pytest.approx(-.0008)
    finally:
        workbook.close()
