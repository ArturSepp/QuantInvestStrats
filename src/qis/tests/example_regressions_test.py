"""Execute repaired reader workflows with offline, Yahoo-shaped synthetic inputs."""
import io
import importlib
import re
import runpy
import socket
import sys
from pathlib import Path
from types import ModuleType

import matplotlib
import numpy as np
import pandas as pd
import pytest
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from qis import local_path
from qis.datasets.synthetic import generate_synthetic_prices

ROOT = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(
    not ROOT.joinpath('examples').is_dir(), reason='examples are not shipped in the wheel')


@pytest.fixture
def yahoo_panel(monkeypatch, tmp_path):
    """Replace the download boundary, retaining the single-ticker MultiIndex contract."""
    prices = generate_synthetic_prices(apply_quirks=False)

    def download(tickers, **kwargs):
        names = tickers.split() if isinstance(tickers, str) else list(tickers)
        close = pd.DataFrame({
            name: prices.iloc[:, sum(map(ord, name)) % prices.shape[1]] for name in names
        })
        if '^IRX' in close:
            close['^IRX'] = 4.0
        return pd.concat({'Open': close * 0.999, 'Close': close}, axis=1)

    def refuse(*args, **kwargs):
        raise OSError('example regression tests must run offline')

    vendor = ModuleType('yfinance')
    vendor.download = download
    monkeypatch.setitem(sys.modules, 'yfinance', vendor)
    monkeypatch.setattr(socket.socket, 'connect', refuse)
    monkeypatch.setattr(socket, 'create_connection', refuse)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, 'show', lambda: None)
    yield prices
    plt.close('all')


def test_etf_ic_uses_formation_betas_and_skips_latest_momentum_month(yahoo_panel, monkeypatch):
    """Rebuild both one-year rank ICs from a direct fit ending at the formation close."""
    example = importlib.import_module('examples.perfstats.yahoo_etf_signal_ic')
    monkeypatch.setattr(example, 'FIRST_DECISION', '2024-12-31')
    prices = yahoo_panel.loc['2007-12':].copy()
    prices.columns = example.BENCHMARKS + example.ASSETS
    table, members = example.compare_signals(prices)

    log_prices = np.log(prices.resample('ME').last())
    history = log_prices.diff().dropna().loc[:'2024-12-31']
    weights = np.sqrt((35 / 37) ** np.arange(len(history) - 1, -1, -1))[:, None]
    betas = np.linalg.lstsq(history[example.BENCHMARKS].to_numpy() * weights,
                            history[example.ASSETS].to_numpy() * weights, rcond=None)[0]
    forward = log_prices.loc['2025-12-31'] - log_prices.loc['2024-12-31']
    raw = forward[example.ASSETS]
    residual = raw - forward[example.BENCHMARKS].to_numpy() @ betas
    momentum = log_prices.loc['2024-11-30', example.ASSETS] - log_prices.loc[
        '2023-12-31', example.ASSETS]
    for signal, score in [('low_beta', pd.Series(-betas[0], index=raw.index)),
                          ('momentum', momentum)]:
        row = table.loc[(signal, 12)]
        np.testing.assert_allclose([row.raw_ic, row.residual_ic],
                                   [score.corr(raw, method='spearman'),
                                    score.corr(residual, method='spearman')])
        assert row.n_valid == 1 and row.mean_n_assets == len(example.ASSETS)
    assert list(members.index) == example.ASSETS and members[12].eq(1).all()


@pytest.mark.parametrize('module', [
    'case_studies.vix_beta_to_equities_bonds',
    'models.bootstrap_analysis',
    'models.overnight_intraday_returns',
    'perfstats.miss_best_worst_days_impact',
    'portfolios.constant_notional_short',
    'portfolios.leveraged_etf_strategies',
    'perfstats.quickstart',
])
def test_yahoo_workflow(module, yahoo_panel, monkeypatch, tmp_path):
    """Real calculation/rendering code accepts a one-column Yahoo Close DataFrame."""
    output = tmp_path / 'new' / 'reports'
    config = tmp_path / 'private.yaml'
    config.write_text(yaml.safe_dump({'OUTPUT_PATH': str(output)}), encoding='utf-8')
    monkeypatch.setattr(local_path, '_SETTINGS_PATH', config)
    monkeypatch.setattr(sys, 'argv', [module])
    if module == 'portfolios.leveraged_etf_strategies':
        namespace = runpy.run_module(f'examples.{module}')
        funding_rate = namespace['run_local'](namespace['Locals'].FACTSHEET)
        assert isinstance(funding_rate, pd.Series)
        np.testing.assert_allclose(funding_rate, 0.05)
    else:
        namespace = runpy.run_module(f'examples.{module}', run_name='__main__')
    assert plt.get_fignums(), f'{module} did not produce a figure'
    for number in plt.get_fignums():
        plt.figure(number).canvas.draw()
    if module == 'models.overnight_intraday_returns':
        overnight, intraday, daily = namespace['compute_returns']()
        np.testing.assert_allclose((1 + overnight) * (1 + intraday), 1 + daily,
                                   equal_nan=True, rtol=1e-12)
    if module in ('perfstats.quickstart', 'models.bootstrap_analysis'):
        assert list(output.glob('*')), 'the YAML output directory was not used'


def test_unsmoothing_narrative(yahoo_panel, capsys, monkeypatch):
    """The printed comparison agrees with an independent calculation on frozen synthetic data."""
    weekly = yahoo_panel.iloc[:, :5].resample('W-FRI').last().copy()
    weekly.columns = ['OCSL', 'Oaktree GCF', 'SPX', 'US HY', 'US Agg']
    monkeypatch.setattr(pd, 'read_parquet', lambda *args, **kwargs: weekly)
    namespace = runpy.run_module('examples.perfstats.unsmoothing_and_delevering')
    summary = namespace['run_local'](local=namespace['Locals'].UNSMOOTHING_AND_DELEVERING)
    output = capsys.readouterr().out
    assert 'Common quarterly evaluation window:' in output
    sharpes = [float(value) for value in re.findall(r'Sharpe = ([+-]\d+\.\d+)', output)]
    years = (summary.index[-1] - summary.index[0]).days / 365.25
    compound_return = (summary.iloc[-1] / summary.iloc[0]) ** (1.0 / years) - 1.0
    quarterly_log_returns = np.log(summary / summary.shift(1)).iloc[1:]
    expected = compound_return / (2.0 * quarterly_log_returns.std(ddof=1))
    np.testing.assert_allclose(sharpes, expected.to_numpy(), atol=0.005)
    raw = expected.loc[['OCSL (levered)', 'GCF (observed)']]
    adjusted = expected.loc[['OCSL de-levered', 'GCF unsm. EWMA AR(1)', 'GCF unsm. GLM AR(3)']]
    assert (f'Raw Sharpe range: {raw.max() - raw.min():.2f}; '
            f'adjusted range: {adjusted.max() - adjusted.min():.2f}') in output
    assert (f'{summary.index[0]:%Y-%m-%d} to {summary.index[-1]:%Y-%m-%d} '
            f'({len(summary)} NAVs)') in output


@pytest.mark.parametrize('days', [5, 22, 63])
def test_short_history_factsheet(yahoo_panel, days):
    """Short samples omit unavailable panels; longer samples render daily rolling statistics."""
    namespace = runpy.run_module('examples.discrete_portfolio.discrete_trend_backtest')
    daily = yahoo_panel.iloc[-days:, :2].copy()
    daily.columns = ['Momentum', 'SPY buy-and-hold']
    fig = namespace['generate_nav_factsheet'](daily)
    fig.canvas.draw()
    beta_axes = [ax for ax in fig.axes if 'rolling Beta' in ax.get_title()]
    if days < 63:
        assert not beta_axes
        assert len(fig.axes) == 3
        assert any('short-history' in text.get_text() for text in fig.texts)
    else:
        assert beta_axes and 'B-freq' in beta_axes[0].get_title()
        rolling_axes = [ax for ax in fig.axes if ax.get_title().startswith('Rolling ')
                        and ('Sharpe' in ax.get_title() or 'Vol' in ax.get_title())]
        assert len(rolling_axes) == 2
        for ax in [*beta_axes, *rolling_axes]:
            assert any(np.isfinite(line.get_ydata()).sum() > 1 for line in ax.lines)
            assert 'nan' not in ' '.join(text.get_text() for text in ax.get_legend().get_texts())


def test_cboe_public_csv(yahoo_panel, monkeypatch):
    """The documented public CSV is used without an undistributed resource file."""
    original_read_csv = pd.read_csv
    csv = yahoo_panel.iloc[:, :1].rename(columns={yahoo_panel.columns[0]: 'SVRPO'})
    csv.index.name = 'DATE'
    urls = []

    def read_csv(path, *args, **kwargs):
        if str(path).startswith('https://cdn.cboe.com/'):
            urls.append(path)
            path = io.StringIO(csv.to_csv(date_format='%m/%d/%Y'))
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, 'read_csv', read_csv)
    monkeypatch.setattr(sys, 'argv', ['cboe_vol_strats_perf'])
    runpy.run_module('examples.perfstats.cboe_vol_strats_perf', run_name='__main__')
    assert len(urls) == 1
    for number in plt.get_fignums():
        plt.figure(number).canvas.draw()


def test_fx_example_public_default(yahoo_panel, monkeypatch):
    """The default local-rate workflow needs no production CSV universe."""
    monkeypatch.setattr(sys, 'argv', ['fx_hedging_example'])
    runpy.run_module('examples.fx.fx_hedging_example', run_name='__main__')


@pytest.mark.parametrize('missing_ticker', ['USDCAD=X', '^IRX', 'SPY'])
def test_fx_example_rejects_missing_inputs(missing_ticker, yahoo_panel, monkeypatch):
    """A partial vendor response cannot silently become an incomplete teaching panel."""
    vendor = sys.modules['yfinance']
    download = vendor.download

    def partial_download(*args, **kwargs):
        frame = download(*args, **kwargs)
        if ('Close', missing_ticker) in frame:
            frame[('Close', missing_ticker)] = np.nan
        return frame

    monkeypatch.setattr(vendor, 'download', partial_download)
    fx_module = importlib.import_module('examples.fx.fx_rates_data_yahoo_example')
    monkeypatch.setattr(fx_module, 'yf', vendor)
    from examples.fx.fx_hedging_example import load_example_inputs

    with pytest.raises(ValueError, match=re.escape(missing_ticker)):
        load_example_inputs()


@pytest.mark.parametrize('module', [
    'multi_assets', 'strategy', 'strategy_benchmark', 'multi_strategy',
    'multi_assets_reporting_frequencies', 'strategy_reporting_frequencies',
    'strategy_benchmark_reporting_frequencies', 'multi_strategy_reporting_frequencies',
])
@pytest.mark.parametrize('explicit', [False, True])
def test_factsheet_output_directory(module, explicit, yahoo_panel, monkeypatch, tmp_path):
    """Exercise entry-point/save plumbing; full report layouts have separate rendering tests."""
    import qis

    def figure(**kwargs):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        return fig

    def figures(**kwargs):
        # Examples export the default inference appendix by title or page position.
        inference = figure()
        inference.suptitle('Performance confidence and stability')
        return [figure(), inference]

    generators = [
        ('multi_assets_factsheet', 'generate_multi_asset_factsheet', figure),
        ('strategy_factsheet', 'generate_strategy_factsheet', figures),
        ('strategy_benchmark_factsheet', 'generate_strategy_benchmark_factsheet_plt', figures),
        ('multi_strategy_factsheet', 'generate_multi_portfolio_factsheet', figures),
    ]
    for owner, name, replacement in generators:
        module_object = importlib.import_module(f'qis.portfolio.reports.{owner}')
        monkeypatch.setattr(module_object, name, replacement)
        monkeypatch.setattr(qis, name, replacement)
    output = tmp_path / 'new' / 'reports'
    configured = tmp_path / 'configured' if explicit else output
    config = tmp_path / 'private.yaml'
    config.write_text(yaml.safe_dump({'OUTPUT_PATH': str(configured)}), encoding='utf-8')
    monkeypatch.setattr(local_path, '_SETTINGS_PATH', config)
    monkeypatch.setattr(sys, 'argv', [module])
    if explicit:
        namespace = runpy.run_module(f'examples.factsheets.{module}')
        local = next(iter(namespace['Locals']))
        namespace['run_local'](local=local, output_path=str(output))
        assert not configured.exists()
    else:
        runpy.run_module(f'examples.factsheets.{module}', run_name='__main__')
    pdfs = list(output.glob('*.pdf'))
    assert pdfs and all(path.stat().st_size > 100 for path in pdfs)
    if module.endswith('_reporting_frequencies'):
        # The default batch puts every frequency and both time windows into the combined PDF.
        assert len(pdfs) == 9
        pages = 0
        for freq in qis.ReportingFrequency:
            for window in ('long', 'short'):
                report, = output.glob(f'*_{freq.name.lower()}_{window}_*.pdf')
                count = len(re.findall(rb'/Type\s*/Page\b', report.read_bytes()))
                assert count == (1 if module.startswith('multi_assets') else 2)
                pages += count
        combined, = output.glob('*_all_reporting_frequencies_*.pdf')
        assert len(re.findall(rb'/Type\s*/Page\b', combined.read_bytes())) == pages
