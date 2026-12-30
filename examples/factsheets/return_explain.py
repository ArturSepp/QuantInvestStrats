"""Offline Return Explain example with a synthetic history and two hand-checkable months."""
from enum import Enum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import qis
from qis.datasets.synthetic import generate_synthetic_prices
from qis.perfstats.config import ReturnTypes
from qis.portfolio.attribution.holdings_factor import (
    AttributionBook, compute_holdings_factor_attribution,
)
from qis.portfolio.attribution.return_explain import compute_return_explain_periods
from qis.portfolio.attribution.return_explain_alignment import compute_return_explain
from qis.portfolio.reports.return_explain_exports import (
    return_explain_tables, save_return_explain_csv, save_return_explain_workbook,
)
from qis.portfolio.reports.return_explain_factsheet import generate_return_explain_factsheet


def run_example(output: Path | None = None, *, excel: bool = False):
    """Compute all seven pages, optionally writing a report bundle.

    Args:
        output: Existing destination directory. Omit for in-memory figures only.
        excel: Also write the workbook if an output directory is supplied.

    Returns:
        Aligned results, figures and full-precision tables.
    """
    prices = generate_synthetic_prices(
        start='2018-12-03', end='2024-12-31', apply_quirks=False,
    )[['SEQ_US', 'SBD_TSY']].resample('ME').last()
    dates = prices.index
    returns = prices.pct_change(fill_method=None).iloc[1:].copy()
    # Two stipulated simple-return scenarios after the synthetic estimation history.
    returns.iloc[-2:] = [[.02, 0.], [-.01, .01]]

    def book(label, equity, fee):
        weights = pd.DataFrame([[equity, 1.-equity]]*len(returns), index=dates[:-1],
                               columns=returns.columns)
        pnl = returns*weights.set_axis(returns.index)
        nav = pd.Series(np.r_[1., (1.+pnl.sum(axis=1)-fee).cumprod()], index=dates, name=label)
        return AttributionBook(nav, weights, instrument_pnl=pnl,
                               costs=pd.DataFrame({'Fee': fee}, index=returns.index))

    fund, base = book('Fund', .70, .0005), book('Base', .40, 0.)
    groups = pd.Series(['Equities', 'Bonds'], index=prices.columns)
    periods = compute_return_explain_periods(
        fund, benchmark=base, currency='USD', groups=groups,
        horizons=('1M', '2M', '3M', 'YTD', '12M', '36M', 'inception'))
    load = pd.DataFrame({'Market': [1., 0.]}, index=prices.columns)
    model = compute_holdings_factor_attribution(
        fund, benchmark=base, currency='USD', asset_returns=returns,
        loadings={dates[0]: load}, available_at={dates[0]: dates[0]},
        factor_returns=returns[['SEQ_US']].rename(columns={'SEQ_US': 'Market'}),
        factor_units={'Market': 'simple return'}, model_return_type=ReturnTypes.RELATIVE)
    result = compute_return_explain(periods, holdings_factor=model)
    np.testing.assert_allclose(periods.native['Active net'].tail(2), [.0055, -.0065], atol=1e-12)
    expected = 1.0135*.9955 - 1.008*1.002
    for path in result.linked['2M'].values():
        np.testing.assert_allclose(path.sum(axis=1), [.0055, expected], rtol=0., atol=1e-12)
    names = dict(zip(prices.columns, ['US equity', 'Treasuries'], strict=True))
    pages = generate_return_explain_factsheet(
        result, instrument_matrix=True, use_instrument_names=True, instrument_names=names)
    tables = return_explain_tables(result, instrument_names=names, source='Synthetic pair')
    if output is not None:
        qis.save_figs_to_pdf(pages, 'return_explain', local_path=str(output),
                             add_current_date=False)
        save_return_explain_csv(tables, output/'return_explain.zip')
        if excel:
            save_return_explain_workbook(tables, output/'return_explain.xlsx')
    return result, pages, tables


class Locals(Enum):
    SYNTHETIC = 'synthetic'


def run_local(local: Locals, *, output: Path | None = None, excel: bool = False):
    """Display the example or save it to an explicit output directory."""
    if local is not Locals.SYNTHETIC:
        raise ValueError(local)
    result, figures, tables = run_example(output, excel=excel)
    if output is None:
        plt.show()
    else:
        for figure in figures:
            plt.close(figure)
    return result, tables


if __name__ == '__main__':
    run_local(local=Locals.SYNTHETIC)
