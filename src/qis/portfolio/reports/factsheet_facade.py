"""
qis.factsheet - a one-call facade over the four factsheet generators.

This is *additive* convenience sugar: it wraps generate_strategy_factsheet,
generate_strategy_benchmark_factsheet_plt, generate_multi_portfolio_factsheet and
generate_multi_asset_factsheet without changing any of them. All of those remain available and
unchanged for full control; this entry point only removes boilerplate for the common case.

It picks the report archetype from the input type, calibrates every window / regression / regime /
annualisation for the requested reporting frequency via fetch_default_report_kwargs (long vs short
horizon is auto-selected from the reporting span), renders, and optionally writes a PDF.

    import qis
    # one strategy vs benchmark, monthly reporting, full history -> PDF
    qis.factsheet(prices, benchmark_prices=spy, reporting_frequency='monthly', file_name='book')

All qis imports are deferred into the function bodies so importing this module never depends on
qis being fully initialised (keeps the top-level `qis.factsheet` export circular-import safe).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qis.utils._pandas_compat import infer_freq as _infer_freq
from typing import TYPE_CHECKING, List, Optional, Union

if TYPE_CHECKING:  # resolved by typing.get_type_hints and by sphinx autodoc, never at runtime
    from qis.portfolio.reports.config import ReportingFrequency
    from qis.portfolio.multi_portfolio_data import MultiPortfolioData
    from qis.portfolio.portfolio_data import PortfolioData
    from qis.utils.dates import TimePeriod

# report-archetype identifiers (also accepted via the `kind=` override)
KIND_STRATEGY = 'strategy'
KIND_STRATEGY_BENCHMARK = 'strategy_benchmark'
KIND_MULTI_STRATEGY = 'multi_strategy'
KIND_MULTI_ASSET = 'multi_asset'

# keys the facade passes explicitly to the generators - popped from the spread kwargs so that a
# caller-supplied value can never collide into a duplicate keyword argument
_RESERVED_KWARGS = ('portfolio_data', 'multi_portfolio_data', 'prices', 'benchmark',
                    'benchmark_prices', 'time_period', 'factsheet_name', 'backtest_name')


def _parse_reporting_frequency(reporting_frequency):
    """accept a ReportingFrequency or a friendly string ('daily'/'weekly'/'monthly'/'quarterly')."""
    from qis.portfolio.reports.config import ReportingFrequency
    if isinstance(reporting_frequency, ReportingFrequency):
        return reporting_frequency
    aliases = {
        **dict.fromkeys(('daily', 'b', 'd'), ReportingFrequency.DAILY),
        **dict.fromkeys(('weekly', 'w', 'w-wed'), ReportingFrequency.WEEKLY),
        **dict.fromkeys(('monthly', 'm', 'me'), ReportingFrequency.MONTHLY),
        **dict.fromkeys(('quarterly', 'q', 'qe'), ReportingFrequency.QUARTERLY),
    }
    key = str(reporting_frequency).strip().lower()
    if key in aliases:
        return aliases[key]
    raise ValueError(f"unsupported reporting_frequency={reporting_frequency!r}; use one of "
                     f"daily/weekly/monthly/quarterly or a ReportingFrequency member")


def _as_fig_list(result) -> List[plt.Figure]:
    """normalise a generator return (single Figure or list) to a list of figures."""
    if result is None:
        return []
    if isinstance(result, (list, tuple)):
        return [f for f in result if f is not None]
    return [result]


def _infer_time_period(data, prices):
    """full-history reporting span when the caller does not pass time_period."""
    import qis as qis
    from qis import PortfolioData, MultiPortfolioData
    if prices is not None:
        return qis.get_time_period(df=prices)
    if isinstance(data, PortfolioData):
        return qis.get_time_period(df=data.get_portfolio_nav())
    if isinstance(data, MultiPortfolioData):
        return qis.get_time_period(df=data.get_navs())
    if isinstance(data, (pd.Series, pd.DataFrame)):
        return qis.get_time_period(df=data)
    raise TypeError(f"cannot infer time_period from {type(data)!r}; pass time_period explicitly")


def _returns_to_navs(returns: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """
    compound simple returns to navs that start from a base level of 1.0 before the first return.

    qis.returns_to_nav keeps the returns index, so a non-zero return on the first row would become
    the first nav level and drop out of every statistic in the report. Such columns get a base
    level of 1.0 one native period before the first row. A missing or zero first return is
    already a base, as from pct_change() or pct_change().fillna(0), and is left unchanged.
    """
    import qis as qis
    from qis.utils.annualisation import infer_data_frequency_label
    navs = qis.returns_to_nav(returns)
    if len(returns.index) == 0:
        return navs
    first_row = np.atleast_1d(returns.iloc[0:1].to_numpy(dtype=float, na_value=np.nan)[0])
    needs_base = ~np.isnan(first_row) & (first_row != 0.0)
    if not needs_base.any():
        return navs

    # the exact pandas frequency keeps its anchor ('W-FRI', 'QE-NOV'); an irregular index, such as
    # exchange trading days, falls back to its median-spacing tier
    try:
        freq = _infer_freq(returns.index) if len(returns.index) >= 3 else None
    except (TypeError, ValueError):
        freq = None
    freq = freq or infer_data_frequency_label(returns.index) or 'B'
    base_date = returns.index[0] - pd.tseries.frequencies.to_offset(freq)
    base_index = pd.DatetimeIndex([base_date], name=returns.index.name)
    if isinstance(navs, pd.Series):
        base = pd.Series(1.0, index=base_index, name=navs.name)
    else:
        base = pd.DataFrame(np.where(needs_base, 1.0, np.nan)[np.newaxis, :],
                            index=base_index, columns=navs.columns)
    return pd.concat([base, navs])


def factsheet(
    data: Union[pd.Series, pd.DataFrame, "PortfolioData", "MultiPortfolioData"],
    benchmark_prices: Optional[Union[pd.Series, pd.DataFrame]] = None,
    benchmark: Optional[str] = None,
    reporting_frequency: Union[str, "ReportingFrequency"] = "monthly",
    time_period: Optional["TimePeriod"] = None,
    kind: Optional[str] = None,
    data_is_returns: bool = False,
    long_threshold_years: float = 5.0,
    add_rates_data: bool = False,
    file_name: Optional[str] = None,
    local_path: Optional[str] = None,
    factsheet_name: Optional[str] = None,
    *,
    group_data: Optional[pd.Series] = None,
    lookthrough_matrix: Optional[pd.DataFrame] = None,
    **kwargs,
) -> Union[str, List[plt.Figure]]:
    """
    Render the appropriate qis factsheet across a chosen reporting frequency in a single call.

    Archetype is auto-detected from `data` (override with `kind=`):
      - pd.Series / pd.DataFrame of prices (or returns, if data_is_returns=True) -> multi-asset
      - PortfolioData                                                            -> strategy
      - MultiPortfolioData                                                       -> multi-strategy
        (pass kind='strategy_benchmark' to render the strategy-vs-benchmark report instead)

    The reporting frequency ('daily'/'weekly'/'monthly'/'quarterly' or a ReportingFrequency)
    calibrates every rolling window, regression frequency, regime-classification frequency and
    annualisation consistently, via fetch_default_report_kwargs; long vs short horizon is selected
    automatically from the reporting span against long_threshold_years.

    This is additive: the underlying ``generate_*_factsheet`` functions are unchanged and remain
    the full-control API.

    Args:
        lookthrough_matrix: Optional static instrument-by-sleeve fractions. Supplied rows
            are finite, nonnegative and sum to one; omitted rows use group_data.
            None preserves categorical reporting. This is an accounting split.
        group_data: Ordinary instrument labels as a Series; defaults to portfolio metadata
            where available. Fractional memberships belong in lookthrough_matrix.
        data: prices or returns, PortfolioData, or MultiPortfolioData; drives archetype
            selection
        benchmark_prices: reference prices; required for the strategy (PortfolioData) report
        benchmark: reference column name on the multi-asset path; defaults to the first column
            of ``data``
        reporting_frequency: 'daily', 'weekly', 'monthly', 'quarterly', or a ReportingFrequency
        time_period: reporting span; defaults to the full history of ``data``
        kind: force an archetype identifier; None auto-detects from the type of ``data``
        data_is_returns: treat ``data`` and ``benchmark_prices`` as simple returns and compound
            them to navs. A column whose first return is non-zero starts from a base level of 1.0
            one native period earlier, so that return enters every statistic; a missing or zero
            first return is already the base
        long_threshold_years: spans of at least this length use the long-horizon preset
        add_rates_data: download the risk-free rate for the excess-return statistics; needs the
            [data] extra
        file_name: write the report to a PDF of this name and return its path; without it the
            figures are returned
        local_path: directory for the PDF; ignored when ``file_name`` is None
        factsheet_name: report title, mapped to ``backtest_name`` for the multi-portfolio
            reports
        **kwargs: forwarded to the underlying generator. Caller values override the preset.
            Pass a computed ``attribution_report`` to append the selected return explanations.
            Use ``use_instrument_names=True`` to label holdings using ``instrument_names``
            or the selected portfolios' name mappings. The default displays tickers.
            PDF output installs the companion HTML guides beside the file.
            ``asset_tail_count=10`` (default) or ``20`` selects the bottom/top assets per
            detailed panel. Ranking is labelled; full portfolio calculations are preserved

    Returns:
        the PDF path when ``file_name`` is given, otherwise the list of figures
    """
    import qis as qis
    from qis import PortfolioData, MultiPortfolioData
    from qis.portfolio.reports.config import fetch_default_report_kwargs
    from qis.portfolio.reports.strategy_factsheet import generate_strategy_factsheet
    from qis.portfolio.reports.strategy_benchmark_factsheet import (
        generate_strategy_benchmark_factsheet_plt,
    )
    from qis.portfolio.reports.multi_strategy_factsheet import generate_multi_portfolio_factsheet
    from qis.portfolio.reports.multi_assets_factsheet import generate_multi_asset_factsheet

    rf = _parse_reporting_frequency(reporting_frequency)

    # resolve the archetype from the input type unless explicitly forced
    if kind is None:
        if isinstance(data, MultiPortfolioData):
            kind = KIND_MULTI_STRATEGY
        elif isinstance(data, PortfolioData):
            kind = KIND_STRATEGY
        elif isinstance(data, (pd.Series, pd.DataFrame)):
            kind = KIND_MULTI_ASSET
        else:
            raise TypeError(f"unsupported data type {type(data)!r}; pass prices/returns, "
                            f"PortfolioData or MultiPortfolioData (or set kind=)")

    if kind == KIND_MULTI_ASSET and lookthrough_matrix is not None:
        raise ValueError("lookthrough_matrix requires PortfolioData or MultiPortfolioData")
    if group_data is not None and not isinstance(group_data, pd.Series):
        raise TypeError("group_data must be a pandas Series; use lookthrough_matrix")
    # normalise raw price/return input for the multi-asset path
    prices = None
    if kind == KIND_MULTI_ASSET:
        if not isinstance(data, (pd.Series, pd.DataFrame)):
            raise TypeError(f"kind='{KIND_MULTI_ASSET}' expects prices/returns, got {type(data)!r}")
        prices = _returns_to_navs(data) if data_is_returns else data
        if isinstance(prices, pd.Series):
            prices = prices.to_frame()
        if data_is_returns and benchmark_prices is not None:
            benchmark_prices = _returns_to_navs(benchmark_prices)
        # default the regime/beta reference to the first column when none is supplied
        if benchmark is None and benchmark_prices is None and prices.shape[1] >= 1:
            benchmark = str(prices.columns[0])

    if time_period is None:
        time_period = _infer_time_period(data, prices)

    # frequency-calibrated preset kwargs; caller-supplied kwargs win, then drop any keys the facade
    # passes explicitly so they cannot collide into duplicate keyword arguments
    report_kwargs = fetch_default_report_kwargs(time_period=time_period,
                                                reporting_frequency=rf,
                                                long_threshold_years=long_threshold_years,
                                                add_rates_data=add_rates_data)
    report_kwargs = qis.update_kwargs(report_kwargs, kwargs)
    report_kwargs = {k: v for k, v in report_kwargs.items() if k not in _RESERVED_KWARGS}

    appendix = None
    if report_kwargs.get('attribution_report') is not None and file_name is not None:
        if local_path is None:
            local_path = qis.local_path.get_output_path()
        report_kwargs['attribution_directory'] = local_path

    if kind == KIND_STRATEGY:
        if benchmark_prices is None:
            raise ValueError("kind='strategy' (PortfolioData) requires benchmark_prices")
        result = generate_strategy_factsheet(
            portfolio_data=data,
            benchmark_prices=benchmark_prices,
            time_period=time_period,
            factsheet_name=factsheet_name,
            **report_kwargs,
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )
    elif kind == KIND_STRATEGY_BENCHMARK:
        if not isinstance(data, MultiPortfolioData):
            raise TypeError("kind='strategy_benchmark' requires a MultiPortfolioData "
                            "(strategy + benchmark)")
        result = generate_strategy_benchmark_factsheet_plt(
            multi_portfolio_data=data,
            time_period=time_period,
            backtest_name=factsheet_name,
            **report_kwargs,
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )
    elif kind == KIND_MULTI_STRATEGY:
        if not isinstance(data, MultiPortfolioData):
            raise TypeError("kind='multi_strategy' requires a MultiPortfolioData")
        result = generate_multi_portfolio_factsheet(
            multi_portfolio_data=data,
            time_period=time_period,
            backtest_name=factsheet_name,
            **report_kwargs,
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )
    elif kind == KIND_MULTI_ASSET:
        # The low-level price generator always returns a single Figure.
        if report_kwargs.get('attribution_report') is not None:
            from qis.portfolio.reports.attribution_factsheet import (
                append_attribution, take_attribution,
            )
            appendix, options = take_attribution(report_kwargs, prices, time_period)
        result = generate_multi_asset_factsheet(prices=prices, group_data=group_data,
                                                benchmark_prices=benchmark_prices,
                                                benchmark=benchmark,
                                                time_period=time_period,
                                                factsheet_name=factsheet_name,
                                                **report_kwargs)
    else:
        kinds = (KIND_STRATEGY, KIND_STRATEGY_BENCHMARK, KIND_MULTI_STRATEGY, KIND_MULTI_ASSET)
        raise ValueError(f"unsupported kind={kind!r}; use one of {kinds}")

    figs = _as_fig_list(result)
    if appendix is not None:
        append_attribution(figs, appendix, options)

    if file_name is not None:
        if local_path is None:
            local_path = qis.local_path.get_output_path()
        return qis.save_figs_to_pdf(figs=figs, file_name=file_name, local_path=local_path)
    return figs
