"""
the one-strategy factsheet: a ``PortfolioData`` and its benchmarks in, a list of pages out.

``generate_strategy_factsheet`` is the flagship report and the archetype the other factsheets
follow. It takes a portfolio - simulated by ``qis.backtest_model_portfolio`` or assembled from a
live track record, the report does not care which - plus one or more benchmark series, and
returns one ``plt.Figure`` per page for ``qis.save_figs_to_pdf``.

Page one always renders: cumulative performance with regime
shading, the risk-adjusted performance tables, rolling volatility, Sharpe and beta, drawdowns
and time under water, exposures, turnover and costs. Each ``add_*`` flag appends a further page
- current positions and VaR, grouped weights, the current signal state, weight changes,
performance and risk attribution, per-instrument history. The performance-inference appendix
is on by default, after the full-history monthly-returns page when one is needed; other
optional risk/holdings pages remain off by default. Drawdown analysis is the final default page.

The panels do not share one sampling grid, which is why the signature carries a frequency and a
window per panel rather than a single ``freq``. Drawdowns are read on the nav's native path
while betas are read weekly, and every panel prints the frequency it was computed at in its own
title. Setting them by hand is possible but not the intended route:

    **qis.fetch_default_report_kwargs(time_period=time_period)

supplies a mutually consistent set, chosen from the data's reporting frequency and the length of
the reported span. Reaching more than ten instruments without ``is_grouped`` is switched to
grouped with a warning, since the per-instrument tables stop being legible.

Panels come from ``PortfolioData``'s own ``plot_*`` methods and from the ``qis.plots`` layer;
this module only lays them out on a gridspec. Comparing two portfolios is
``strategy_benchmark_factsheet.py``, several is ``multi_strategy_factsheet.py``, and the facade
that picks between them by input shape is ``factsheet_facade.py``.
"""

# packages
import warnings
import pandas as pd

from qis.portfolio.attribution.group_exposures import (
    resolve_group_partition,
    resolve_reporting_inputs,
)
from qis.utils._pandas_compat import infer_freq as _infer_freq
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Optional, List, Union
import qis as qis
from qis import TimePeriod, PerfParams, BenchmarkReturnsQuantilesRegime
from qis.portfolio.portfolio_data import PortfolioData
from qis.portfolio._asset_display import (
    compact_groups,
    factsheet_kwargs,
    first_estimate_label,
    plot_asset_bars,
    plot_asset_stack,
    plot_asset_time_series,
    price_tails,
)
from qis.portfolio.reports.config import (
    DEFAULT_RECENT_RA_PERF_TABLE_START_DATE,
    PERF_PARAMS,
    _get_recent_ra_perf_table_time_period,
    infer_data_frequency_label,
    validate_reporting_frequency,
)
from qis.perfstats.significance import InterceptInference
from qis.portfolio.reports._drawdown_analysis import plot_drawdown_analysis
from qis.portfolio.reports.alpha_coverage import HoldingsAlphaCoverage, validate_alpha_coverage
from qis.portfolio.reports._alpha_coverage_report import plot_alpha_coverage
from qis.portfolio.reports._performance_inference import (
    compute_performance_inference,
    plot_performance_inference,
)
from qis.plots.utils import TrendLine, align_y_limits_axs, set_spines


MAX_GROUPS_FOR_SUMMARY_TABLES = 10
_MONTHLY_RETURNS_APPENDIX_MAX_WIDTH = 0.80
_MONTHLY_RETURNS_APPENDIX_MAX_HEIGHT = 0.72
_MONTHLY_RETURNS_HEATMAP_CELL_ASPECT = 1.50


def _get_monthly_returns_appendix_bounds(
    num_years: int, num_columns: int, figsize: Tuple[float, float]
) -> Tuple[float, float, float, float]:
    """Return centered axes bounds that preserve readable monthly-return cell proportions."""
    if num_years <= 0 or num_columns <= 0:
        raise ValueError("num_years and num_columns must be positive")

    page_width, page_height = figsize
    max_width = page_width * _MONTHLY_RETURNS_APPENDIX_MAX_WIDTH
    max_height = page_height * _MONTHLY_RETURNS_APPENDIX_MAX_HEIGHT
    width = min(
        max_width,
        max_height * num_columns * _MONTHLY_RETURNS_HEATMAP_CELL_ASPECT / num_years,
    )
    height = width * num_years / (num_columns * _MONTHLY_RETURNS_HEATMAP_CELL_ASPECT)
    left = 0.5 * (1.0 - width / page_width)
    bottom = 0.5 * (1.0 - height / page_height)
    return left, bottom, width / page_width, height / page_height


def _use_grouped_summary_tables(
    portfolio_data: PortfolioData,
    is_grouped: bool,
    panel_names: str = "RA performance, YE-returns, and Sharpe-ratio panels",
    *,
    group_data: Optional[pd.Series] = None,
    lookthrough_matrix: Optional[pd.DataFrame] = None,
) -> bool:
    """Limit dense summary tables while leaving other grouped report panels unchanged.

    Args:
        lookthrough_matrix: Optional static instrument-by-sleeve fractions. Supplied rows
            are finite, nonnegative and sum to one; omitted rows use group_data.
            None preserves categorical reporting. This is an accounting split.
        group_data: Ordinary instrument labels as a Series; defaults to portfolio metadata
            where available. Fractional memberships belong in lookthrough_matrix.
    """
    if group_data is None:
        group_data = portfolio_data.group_data
    if not is_grouped or (group_data is None and lookthrough_matrix is None):
        return is_grouped

    num_groups = (
        int(group_data.nunique(dropna=True))
        if lookthrough_matrix is None
        else len(
            resolve_group_partition(
                group_data, portfolio_data.weights.columns, lookthrough_matrix
            ).columns
        )
    )
    if num_groups <= MAX_GROUPS_FOR_SUMMARY_TABLES:
        return True

    warnings.warn(
        f"The portfolio contains {num_groups} portfolio groups, exceeding the maximum of "
        f"{MAX_GROUPS_FOR_SUMMARY_TABLES} for readable summary tables; rendering "
        f"{panel_names} without portfolio groups.",
        UserWarning,
    )
    return False


def generate_strategy_factsheet(
    portfolio_data: PortfolioData,
    benchmark_prices: Union[pd.DataFrame, pd.Series],
    time_period: TimePeriod = None,
    ytd_attribution_time_period: TimePeriod = qis.get_ytd_time_period(),
    weight_report_time_period: TimePeriod = None,
    perf_params: PerfParams = PERF_PARAMS,
    regime_classifier: BenchmarkReturnsQuantilesRegime = BenchmarkReturnsQuantilesRegime(),
    regime_benchmark: str = None,  # default is set to benchmark_prices.columns[0]
    weights_freq: Optional[str] = "W-WED",  #'W-WED',
    turnover_rolling_period: int = 260,
    freq_turnover: str = "B",
    freq_cost: str = "B",
    cost_rolling_period: int = 260,
    factor_beta_span: int = 52,
    freq_beta: str = "W-WED",
    vol_rolling_window: int = 13,
    freq_sharpe: str = "B",
    freq_var: str = "B",
    var_span: float = 33,
    sharpe_rolling_window: int = 260,
    add_benchmarks_to_navs: bool = False,
    figsize: Tuple[float, float] = (8.5, 11.7),  # A4 for portrait
    fontsize: int = 5,
    weights_change_lag: int = 20,
    add_current_position_var_risk_sheet: bool = False,
    add_grouped_weights_sheet: bool = False,
    add_current_signal_report: bool = False,
    add_weight_change_report: bool = False,
    add_performance_risk_attribution_sheet: bool = False,
    add_grouped_exposures: bool = False,
    add_grouped_cum_pnl: bool = False,
    add_instrument_history_report: bool = False,
    y_limits_signal: Tuple[Optional[float], Optional[float]] = (-1.0, 1.0),
    is_1y_exposures: bool = False,
    is_grouped: bool = False,
    dd_legend_type: qis.DdLegendType = qis.DdLegendType.SIMPLE,
    is_unit_based_traded_volume: Optional[bool] = None,
    df_to_add: pd.DataFrame = None,
    factsheet_name: str = None,
    monthly_returns_heatmap_max_years: Optional[int] = 10,
    recent_ra_perf_table_start_date: Optional[pd.Timestamp] = (
        DEFAULT_RECENT_RA_PERF_TABLE_START_DATE
    ),
    turnover_computation_type: Optional[qis.TurnoverComputationType] = None,
    turnover_vols: Optional[pd.DataFrame] = None,
    *,
    add_drawdown_analysis_sheet: bool = True,
    benchmark_drawdown_min_depth: float = 0.10,
    benchmark_drawdown_windows: Optional[dict[str, TimePeriod]] = None,
    add_performance_inference_sheet: bool = True,
    alpha_inference: InterceptInference = InterceptInference.BARTLETT_HAC,
    alpha_coverage: Optional[HoldingsAlphaCoverage] = None,
    group_data: Optional[pd.Series] = None,
    lookthrough_matrix: Optional[pd.DataFrame] = None,
    **kwargs,
) -> List[plt.Figure]:
    """
    multi-page factsheet for one strategy against a benchmark.

    The strategy archetype behind :func:`qis.factsheet`. Page one always renders: cumulative
    performance with regime shading, risk-adjusted performance tables, rolling volatility,
    Sharpe and beta, drawdowns, exposures, turnover and costs. The ``add_*`` flags each append
    a further page. The inference appendix and the final drawdown analysis page are on
    by default. Each has its own opt-out.

    The parameters group as: data; reporting windows; statistics configuration; per-panel
    frequencies and rolling windows; optional extra sheets; layout; naming. The per-panel
    frequencies exist because the panels do not share a grid — drawdowns are read on the native
    business-day path while betas are read weekly — and each panel states the frequency it was
    computed at.

    Args:
        alpha_coverage: Optional explicit tiny-weight/proxy policy for holdings alpha. None keeps
            strict coverage. Enabled policies append coverage/excluded-date audit pages without
            changing beta warm-up, Sharpe, page one or portfolio NAV.
        alpha_inference: Primary alpha uncertainty method. Bartlett HAC remains the default;
            PREWHITENED_AR1 is opt-in. Both use the same eligible sample and lag count, with the
            alternate shown as unadjusted sensitivity only. Does not change Sharpe or page one.
        add_drawdown_analysis_sheet: Append the strategy and benchmark drawdown page last.
        benchmark_drawdown_min_depth: Absolute benchmark loss cutoff; default strictly over 10%.
        benchmark_drawdown_windows: Optional named observed benchmark peak/trough date pairs
            expressed as TimePeriod objects within the report span.
        add_performance_inference_sheet: Append two-column arithmetic-Sharpe and holdings-alpha
            diagnostics after the monthly full-history appendix, if present. Defaults to True.
            Sharpe uses perf_params.freq_vol; alpha uses freq_beta/factor_beta_span and only
            the first benchmark, lagged holdings betas and existing cash rates. Windows need
            >=24 returns and two observation-equivalent years; HAC also needs N>=5(L+1).
            Quarterly rolling history uses six years; other grids use five years with a
            three/two-year fallback warning. Missing, short or undefined samples stay unavailable.
        lookthrough_matrix: Optional static instrument-by-sleeve fractions. Supplied rows
            are finite, nonnegative and sum to one; omitted rows use group_data.
            None preserves categorical reporting. This is an accounting split.
        group_data: Ordinary instrument labels as a Series; defaults to portfolio metadata
            where available. Fractional memberships belong in lookthrough_matrix.
        portfolio_data: the strategy; must carry weights and instrument pnl for the attribution
            panels, and ``covar_dict`` for the risk panels
        benchmark_prices: benchmark panel for the regressions and regime classification
        time_period: reporting span; defaults to the full nav history
        recent_ra_perf_table_start_date: start of the second risk-adjusted performance table.
            Defaults to 31 December 2020; None uses the trailing year
        ytd_attribution_time_period: span of the year-to-date attribution panel
        weight_report_time_period: span of the weights panel, when it should differ from the
            report span
        perf_params: sampling frequencies and Sharpe convention for the performance tables
        regime_classifier: how the benchmark history is cut into regimes
        regime_benchmark: which benchmark column drives the regimes; defaults to the first
        weights_freq: sampling of the exposures panel
        turnover_rolling_period: window of the rolling turnover panel, in periods of
            ``freq_turnover``
        freq_turnover: grid the turnover panel is computed on
        freq_cost: grid the realised-cost panel is computed on
        cost_rolling_period: window of the rolling cost panel
        factor_beta_span: EWM span of the rolling beta, in periods of ``freq_beta``
        freq_beta: grid the rolling beta is computed on
        vol_rolling_window: window of the rolling volatility panel
        freq_sharpe: grid the rolling Sharpe is computed on
        freq_var: grid the value-at-risk panel is computed on
        var_span: EWM span for the value-at-risk estimate
        sharpe_rolling_window: window of the rolling Sharpe panel
        add_benchmarks_to_navs: show the benchmarks alongside the strategy in the performance
            panels rather than only as the regression reference
        figsize: page size in inches; the default is A4 portrait
        fontsize: base font size
        monthly_returns_heatmap_max_years: maximum calendar-year rows shown on the summary
            page. Longer histories emit a warning and add an adaptive full-history portrait
            page. None keeps the complete history on the summary page and disables the appendix
        weights_change_lag: lookback for the weight-change report, in periods
        add_current_position_var_risk_sheet: append current positions with their value-at-risk
        add_grouped_weights_sheet: append weights aggregated by ``group_data``
        add_current_signal_report: append the current signal state; needs
            ``strategy_signal_data``
        add_weight_change_report: append weight changes over ``weights_change_lag``
        add_performance_risk_attribution_sheet: append performance and risk attribution
        add_grouped_exposures: append exposures aggregated by group
        add_grouped_cum_pnl: append cumulative pnl aggregated by group
        add_instrument_history_report: append per-instrument history
        y_limits_signal: y limits of the signal panel
        is_1y_exposures: restrict the exposures panel to the trailing year
        is_grouped: aggregate the panels by ``group_data`` where the panel supports it
        dd_legend_type: how much detail the drawdown legend carries
        turnover_computation_type: turnover convention; None uses the portfolio default
        turnover_vols: annualized volatility panel for volatility-normalized weight turnover
        is_unit_based_traded_volume: deprecated turnover selector retained for compatibility;
            it still controls whether costs are normalized by NAV
        df_to_add: extra frame appended as a table
        factsheet_name: report title
        **kwargs: forwarded to the underlying plot functions. ``asset_tail_count`` is 10
            (default) or 20 per side. Large asset panels show both tails by the displayed
            metric; additive panels retain an Other remainder and full portfolio totals

    Returns:
        one figure per page, in page order
    """
    if kwargs.get('attribution_report') is not None:
        from qis.portfolio.reports.attribution_factsheet import (
            append_attribution, take_attribution,
        )
        appendix, options = take_attribution(
            kwargs, [portfolio_data.nav], time_period, portfolios=[portfolio_data])
    else:
        appendix = None
    group_data, lookthrough_matrix = resolve_reporting_inputs(
        [portfolio_data], group_data, lookthrough_matrix
    )
    kwargs = factsheet_kwargs(kwargs)
    if "heatmap_fontsize" in kwargs:
        raise TypeError("heatmap_fontsize was removed; use fontsize")
    if monthly_returns_heatmap_max_years is not None and monthly_returns_heatmap_max_years <= 0:
        raise ValueError(
            "monthly_returns_heatmap_max_years must be positive or None, "
            f"got {monthly_returns_heatmap_max_years}"
        )

    # align
    if isinstance(benchmark_prices, pd.Series):
        benchmark_prices = benchmark_prices.to_frame()

    inference_benchmarks = benchmark_prices
    benchmark_prices = benchmark_prices.sort_index().reindex(
        index=portfolio_data.nav.index, method="ffill"
    )
    if regime_benchmark is None:
        regime_benchmark = benchmark_prices.columns[0]

    if not is_grouped:
        if (
            len(
                portfolio_data.get_weights(
                    lookthrough_matrix=lookthrough_matrix, group_data=group_data
                ).columns
            )
            >= 10
        ):  # otherwise tables look too bad
            warnings.warn(
                "Using portfolio groups for a report with at least 10 assets; "
                "oversized asset panels show bottom/top selections."
            )
            is_grouped = True
    is_grouped_for_summary_tables = _use_grouped_summary_tables(
        portfolio_data=portfolio_data,
        is_grouped=is_grouped,
        lookthrough_matrix=lookthrough_matrix,
        group_data=group_data,
    )

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(nrows=14, ncols=4, wspace=0.0, hspace=0.0)

    plot_kwargs = dict(
        fontsize=fontsize,
        linewidth=0.5,
        digits_to_show=1,
        sharpe_digits=2,
        weight="normal",
        markersize=1,
        framealpha=0.75,
    )
    kwargs = qis.update_kwargs(kwargs, plot_kwargs)
    if factsheet_name is None:
        factsheet_name = f"{portfolio_data.nav.name} factsheet"
    fig.suptitle(factsheet_name, fontweight="bold", fontsize=8, color="blue")

    # prices
    portfolio_nav = portfolio_data.get_portfolio_nav(time_period=time_period)
    # set reporting time period here
    if time_period is None:
        time_period = qis.get_time_period(portfolio_nav)

    monthly_returns_table = qis.compute_periodic_returns_table(
        prices=portfolio_nav,
        heatmap_freq="YE",
        column_period="ME",
        row_date_format="%Y",
        is_inverse_order=True,
        is_add_annual_column=True,
    )
    num_monthly_returns_years = len(monthly_returns_table.index)
    is_add_monthly_returns_appendix = (
        monthly_returns_heatmap_max_years is not None
        and num_monthly_returns_years > monthly_returns_heatmap_max_years
    )
    if is_add_monthly_returns_appendix:
        warnings.warn(
            f"Monthly returns history contains {num_monthly_returns_years} calendar years; "
            f"displaying the latest {monthly_returns_heatmap_max_years} calendar years on the "
            "summary page and appending a full-history heatmap.",
            UserWarning,
        )

    # guard: the requested reporting frequency must not be finer than the NAV's own sampling
    # frequency (e.g. weekly/daily reporting on monthly data would up-sample to nonsense)
    validate_reporting_frequency(portfolio_nav, perf_params.freq)

    if add_benchmarks_to_navs:
        benchmark_prices_ = benchmark_prices
        joint_prices = pd.concat([portfolio_nav, benchmark_prices_], axis=1, sort=True).dropna()
        pivot_prices = joint_prices[regime_benchmark]
    else:
        if regime_benchmark != portfolio_nav.name:
            benchmark_prices_ = benchmark_prices[regime_benchmark]
            joint_prices = pd.concat([portfolio_nav, benchmark_prices_], axis=1, sort=True).dropna()
            pivot_prices = joint_prices[regime_benchmark]
            joint_prices = joint_prices[portfolio_nav.name]
        else:
            pivot_prices = portfolio_nav.dropna()
            joint_prices = portfolio_nav.dropna()

    # drawdowns / under-water / cumulative are computed directly on joint_prices (the series passed,
    # on its native grid - never resampled to the reporting frequency), so their titles carry the
    # frequency of that series. Inferred from joint_prices itself, robust to holiday gaps.
    nav_freq = infer_data_frequency_label(joint_prices)
    nav_freq_label = f" ({nav_freq}-freq)" if nav_freq else ""

    ax = fig.add_subplot(gs[0:2, :2])
    qis.plot_prices(
        prices=joint_prices,
        perf_params=perf_params,
        title=f"Cumulative performance ({perf_params.freq}-freq stats) with "
        f"bear/normal/bull regimes of {regime_benchmark} {regime_classifier.freq}-returns",
        ax=ax,
        **kwargs,
    )
    qis.add_bnb_regime_shadows(
        ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
    )
    set_spines(ax=ax, bottom_spine=False, left_spine=False)

    # dd
    ax = fig.add_subplot(gs[2:4, :2])
    qis.plot_rolling_drawdowns(
        prices=joint_prices,
        title=f"Running Drawdowns{nav_freq_label}",
        dd_legend_type=dd_legend_type,
        ax=ax,
        **kwargs,
    )
    qis.add_bnb_regime_shadows(
        ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
    )
    set_spines(ax=ax, bottom_spine=False, left_spine=False)

    # under water
    ax = fig.add_subplot(gs[4:6, :2])
    qis.plot_rolling_time_under_water(
        prices=joint_prices,
        title=f"Running Time under Water{nav_freq_label}",
        dd_legend_type=dd_legend_type,
        ax=ax,
        **kwargs,
    )
    qis.add_bnb_regime_shadows(
        ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
    )
    set_spines(ax=ax, bottom_spine=False, left_spine=False)

    # rolling performance
    ax = fig.add_subplot(gs[6:8, :2])
    portfolio_data.plot_rolling_perf(
        rolling_perf_stat=qis.RollingPerfStat.TOTAL_RETURNS,
        add_benchmarks=add_benchmarks_to_navs,
        roll_freq=freq_sharpe,
        rolling_window=sharpe_rolling_window,
        time_period=time_period,
        ax=ax,
        **qis.update_kwargs(kwargs, dict(trend_line=TrendLine.ZERO_SHADOWS)),
    )
    qis.add_bnb_regime_shadows(
        ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
    )
    set_spines(ax=ax, bottom_spine=False, left_spine=False)

    # exposures
    exposures = portfolio_data.get_weights(
        is_grouped=is_grouped,
        time_period=time_period,
        add_total=False,
        lookthrough_matrix=lookthrough_matrix,
        group_data=group_data,
    )
    ax = fig.add_subplot(gs[8:10, :2])
    if weights_freq is not None:
        exposures = exposures.resample(weights_freq).last()
    plot_asset_stack(
        df=exposures,
        use_bar_plot=True,
        title=f"Exposures ({weights_freq}-freq)" if weights_freq is not None else "Exposures",
        legend_stats=qis.LegendStats.AVG_NONNAN_LAST,
        var_format="{:.1%}",
        ax=ax,
        **qis.update_kwargs(kwargs, dict(bbox_to_anchor=(0.5, 1.05), ncols=2)),
    )
    set_spines(ax=ax, bottom_spine=False, left_spine=False)

    # turnover
    ax = fig.add_subplot(gs[10:12, :2])
    turnover = portfolio_data.get_turnover(
        time_period=time_period,
        roll_period=turnover_rolling_period,
        freq=freq_turnover,
        is_grouped=is_grouped,
        turnover_computation_type=turnover_computation_type,
        is_unit_based_traded_volume=is_unit_based_traded_volume,
        vols=turnover_vols,
        lookthrough_matrix=lookthrough_matrix,
        group_data=group_data,
    )
    freq = freq_turnover or _infer_freq(turnover.index)
    is_volatility_normalized = (
        turnover_computation_type == qis.TurnoverComputationType.VOLATILITY_NORMALIZED_WEIGHTS
        or (
            turnover_computation_type is None
            and is_unit_based_traded_volume is None
            and portfolio_data.turnover_computation_type
            == qis.TurnoverComputationType.VOLATILITY_NORMALIZED_WEIGHTS
        )
    )
    turnover_label = (
        "Volatility-Normalized Weight Turnover"
        if is_volatility_normalized
        else "Two-sided Turnover"
    )
    turnover_title = f"{turnover_rolling_period}-period rolling {freq}-freq {turnover_label}"
    plot_asset_time_series(
        df=turnover,
        asset_additive=True,
        asset_totals=(portfolio_data.nav.name,),
        var_format="{:,.2%}",
        # y_limits=(0.0, None),
        legend_stats=qis.LegendStats.AVG_NONNAN_LAST,
        title=turnover_title,
        ax=ax,
        **kwargs,
    )
    qis.add_bnb_regime_shadows(
        ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
    )
    set_spines(ax=ax, bottom_spine=False, left_spine=False)

    # costs
    ax = fig.add_subplot(gs[12:14, :2])
    is_unit_based_costs = (
        True if is_unit_based_traded_volume is None else is_unit_based_traded_volume
    )
    costs = portfolio_data.get_costs(
        time_period=time_period,
        roll_period=cost_rolling_period,
        freq=freq_cost,
        is_grouped=is_grouped,
        is_unit_based_traded_volume=is_unit_based_costs,
        lookthrough_matrix=lookthrough_matrix,
        group_data=group_data,
    )
    freq = freq_cost or _infer_freq(costs.index)
    costs_title = f"{cost_rolling_period}-period rolling {freq}-freq Costs"
    plot_asset_time_series(
        df=costs,
        asset_additive=True,
        asset_totals=(portfolio_data.nav.name,),
        var_format="{:,.2%}",
        # y_limits=(0.0, None),
        legend_stats=qis.LegendStats.AVG_NONNAN_LAST,
        title=costs_title,
        ax=ax,
        **kwargs,
    )
    qis.add_bnb_regime_shadows(
        ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
    )
    set_spines(ax=ax, bottom_spine=False, left_spine=False)

    # ra perf table
    if add_benchmarks_to_navs:
        benchmark_price1 = benchmark_prices
    else:
        benchmark_price1 = benchmark_prices[regime_benchmark]
    if is_grouped:
        ax = fig.add_subplot(gs[:2, 2:])
        portfolio_data.plot_ra_perf_table(
            ax=ax,
            benchmark_price=benchmark_price1,
            time_period=time_period,
            perf_params=perf_params,
            is_grouped=is_grouped_for_summary_tables,
            **qis.update_kwargs(kwargs, dict(fontsize=fontsize)),
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )
    else:  # plot two tables
        ax = fig.add_subplot(gs[0, 2:])
        portfolio_data.plot_ra_perf_table(
            ax=ax,
            benchmark_price=benchmark_price1,
            time_period=time_period,
            perf_params=perf_params,
            is_grouped=is_grouped,
            **qis.update_kwargs(kwargs, dict(fontsize=fontsize)),
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )
        ax = fig.add_subplot(gs[1, 2:])
        # change regression to weekly
        time_period1 = _get_recent_ra_perf_table_time_period(
            time_period=time_period,
            recent_ra_perf_table_start_date=recent_ra_perf_table_start_date,
        )
        if _infer_freq(benchmark_prices.index) in ["B", "D"]:
            local_kwargs = qis.update_kwargs(
                kwargs, dict(time_period=time_period1, freq_reg="W-WED", fontsize=fontsize)
            )
        else:
            local_kwargs = qis.update_kwargs(
                kwargs, dict(time_period=time_period1, fontsize=fontsize)
            )
        portfolio_data.plot_ra_perf_table(
            ax=ax,
            benchmark_price=benchmark_price1,
            perf_params=perf_params,
            is_grouped=is_grouped,
            **local_kwargs,
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )

    # heatmap
    ax = fig.add_subplot(gs[2:4, 2:])
    if is_add_monthly_returns_appendix:
        monthly_returns_title = (
            f"Monthly Returns - Last {monthly_returns_heatmap_max_years} Calendar Years"
        )
    else:
        monthly_returns_title = "Monthly Returns"
    portfolio_data.plot_monthly_returns_heatmap(
        ax=ax,
        time_period=time_period,
        title=monthly_returns_title,
        **qis.update_kwargs(
            kwargs,
            dict(
                fontsize=fontsize,
                date_format="%Y",
                max_years=monthly_returns_heatmap_max_years,
                is_ytd_color_scale_independent=True,
            ),
        ),
    )

    # periodic returns
    ax = fig.add_subplot(gs[4:6, 2:])
    local_kwargs = qis.update_kwargs(
        kwargs=kwargs,
        new_kwargs=dict(fontsize=fontsize, square=False, x_rotation=90, transpose=True),
    )
    portfolio_data.plot_periodic_returns(
        benchmark_prices=benchmark_price1,
        is_grouped=is_grouped_for_summary_tables,
        time_period=time_period,
        ax=ax,
        **local_kwargs,
        lookthrough_matrix=lookthrough_matrix,
        group_data=group_data,
    )

    # regime data
    portfolio_data.plot_regime_data(
        is_grouped=is_grouped_for_summary_tables,
        benchmark_price=benchmark_prices[regime_benchmark],
        time_period=time_period,
        perf_params=perf_params,
        regime_classifier=regime_classifier,
        ax=fig.add_subplot(gs[6:8, 2:]),
        **kwargs,
        lookthrough_matrix=lookthrough_matrix,
        group_data=group_data,
    )

    # perf attribution
    local_kwargs = qis.update_kwargs(kwargs=kwargs, new_kwargs=dict(legend_loc=None))
    with sns.axes_style("whitegrid"):
        portfolio_data.plot_performance_attribution(
            time_period=time_period,
            attribution_metric=qis.AttributionMetric.PNL,
            ax=fig.add_subplot(gs[8:10, 2:]),
            **local_kwargs,
        )
        portfolio_data.plot_performance_attribution(
            time_period=time_period,
            attribution_metric=qis.AttributionMetric.PNL_RISK,
            ax=fig.add_subplot(gs[10:12, 2:]),
            **local_kwargs,
        )

    # constituents
    ax = fig.add_subplot(gs[12:, 2:])
    num_investable_instruments = portfolio_data.get_num_investable_instruments(
        time_period=time_period
    )
    qis.plot_time_series(
        df=num_investable_instruments,
        var_format="{:,.0f}",
        legend_stats=qis.LegendStats.FIRST_AVG_LAST,
        title="Number of investable and invested instruments",
        ax=ax,
        **kwargs,
    )
    qis.add_bnb_regime_shadows(
        ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
    )
    set_spines(ax=ax, bottom_spine=False, left_spine=False)

    figs = [fig]

    if is_add_monthly_returns_appendix:
        appendix_figsize = (min(figsize), max(figsize))
        appendix_bounds = _get_monthly_returns_appendix_bounds(
            num_years=num_monthly_returns_years,
            num_columns=len(monthly_returns_table.columns),
            figsize=appendix_figsize,
        )
        appendix_fig = plt.figure(figsize=appendix_figsize)
        appendix_ax = appendix_fig.add_axes(appendix_bounds)
        portfolio_data.plot_monthly_returns_heatmap(
            ax=appendix_ax,
            time_period=time_period,
            title="Monthly Returns - Full History",
            **qis.update_kwargs(
                kwargs,
                dict(
                    fontsize=fontsize,
                    date_format="%Y",
                    max_years=None,
                    is_ytd_color_scale_independent=True,
                ),
            ),
        )
        figs.append(appendix_fig)

    if add_performance_inference_sheet:
        validate_alpha_coverage(alpha_coverage, portfolio_data.weights.columns
                                if portfolio_data.weights is not None else [])
        inference = compute_performance_inference(
            portfolio_data.get_portfolio_nav(),
            inference_benchmarks,
            time_period,
            freq=perf_params.freq_vol,
            rates_data=perf_params.rates_data,
            instrument_prices=portfolio_data.prices,
            weights=portfolio_data.get_weights(freq=None),
            freq_beta=freq_beta,
            factor_beta_span=factor_beta_span,
            alpha_inference=alpha_inference,
            alpha_coverage=alpha_coverage,
        )
        figs.append(plot_performance_inference(inference, portfolio_data.nav.name, figsize=figsize))
        figs.extend(plot_alpha_coverage(inference, portfolio_data.nav.name, figsize=figsize))

    if add_current_position_var_risk_sheet:
        # qqq
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        fig.suptitle(
            f"{portfolio_data.nav.name} 99%-Var and risk profile",
            fontweight="bold",
            fontsize=8,
            color="blue",
        )
        figs.append(fig)
        gs = fig.add_gridspec(nrows=7, ncols=4, wspace=0.0, hspace=0.0)

        # current var grouped
        with sns.axes_style("whitegrid"):
            axs = [
                fig.add_subplot(gs[0, 0]),
                fig.add_subplot(gs[0, 1]),
                fig.add_subplot(gs[0, 2]),
                fig.add_subplot(gs[0, 3]),
            ]
            portfolio_data.plot_current_var(
                snapshot_period=qis.SnapshotPeriod.LAST,
                is_grouped=True,
                is_correlated=False,
                time_period=time_period,
                freq=freq_var,
                vol_span=var_span,
                ax=axs[0],
                **kwargs,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )
            portfolio_data.plot_current_var(
                snapshot_period=qis.SnapshotPeriod.MAX,
                is_grouped=True,
                is_correlated=False,
                time_period=time_period,
                freq=freq_var,
                vol_span=var_span,
                ax=axs[1],
                **kwargs,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )

            portfolio_data.plot_current_var(
                snapshot_period=qis.SnapshotPeriod.LAST,
                is_grouped=True,
                is_correlated=True,
                time_period=time_period,
                freq=freq_var,
                vol_span=var_span,
                ax=axs[2],
                **kwargs,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )
            portfolio_data.plot_current_var(
                snapshot_period=qis.SnapshotPeriod.MAX,
                is_grouped=True,
                is_correlated=True,
                time_period=time_period,
                freq=freq_var,
                vol_span=var_span,
                ax=axs[3],
                **kwargs,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )
            align_y_limits_axs(axs=axs)

        # last / max var by instrument
        with sns.axes_style("whitegrid"):
            axs = [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4])]
            portfolio_data.plot_current_var(
                snapshot_period=qis.SnapshotPeriod.LAST,
                is_grouped=False,
                is_correlated=False,
                time_period=time_period,
                freq=freq_var,
                vol_span=var_span,
                ax=axs[0],
                **kwargs,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )
            portfolio_data.plot_current_var(
                snapshot_period=qis.SnapshotPeriod.MAX,
                is_grouped=False,
                is_correlated=False,
                time_period=time_period,
                freq=freq_var,
                vol_span=var_span,
                ax=axs[1],
                **kwargs,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )
            align_y_limits_axs(axs=axs)

        # best worst returns
        with sns.axes_style("whitegrid"):
            portfolio_data.plot_best_worst_returns(
                ax=fig.add_subplot(gs[2, 0:2]),
                num_returns=kwargs["asset_tail_count"],
                time_period=time_period,
                title=(f"Portfolio Worst/Best returns for {time_period.to_str()}"),
                **qis.update_kwargs(kwargs, dict(date_format="%d%b%Y")),
            )
            num_assets = kwargs["asset_tail_count"]
            num_investable_assets = len(portfolio_data.prices.columns)
            if num_investable_assets > 2 * num_assets:
                pre_title = f"-{num_assets}"
            else:
                pre_title = ""
            portfolio_data.plot_contributors(
                ax=fig.add_subplot(gs[2, 2]),
                time_period=time_period,
                title=(f"Bottom/Top{pre_title} contributors\n{time_period.to_str()}"),
                **kwargs,
            )
            time_period_1y = qis.get_time_period_shifted_by_years(time_period=time_period)
            portfolio_data.plot_contributors(
                ax=fig.add_subplot(gs[2, 3]),
                time_period=time_period_1y,
                title=(f"Bottom/Top-{num_assets} contributors\n{time_period_1y.to_str()}"),
                **kwargs,
            )

        # var attribution
        with sns.axes_style("whitegrid"):
            portfolio_data.plot_var_stack(
                is_grouped=True,
                is_correlated=False,
                time_period=time_period,
                ax=fig.add_subplot(gs[3, :2]),
                **kwargs,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )
            portfolio_data.plot_var_stack(
                is_grouped=True,
                is_correlated=True,
                time_period=time_period,
                ax=fig.add_subplot(gs[3, 2:]),
                **kwargs,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )

        # var time series - independent
        ax = fig.add_subplot(gs[4, :2])
        portfolio_data.plot_portfolio_grouped_var(
            ax=ax,
            is_correlated=False,
            time_period=time_period,
            **kwargs,
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )
        qis.add_bnb_regime_shadows(
            ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
        )
        set_spines(ax=ax, bottom_spine=False, left_spine=False)

        # var time series - correlted
        ax = fig.add_subplot(gs[4, 2:])
        portfolio_data.plot_portfolio_grouped_var(
            ax=ax,
            is_correlated=True,
            time_period=time_period,
            **kwargs,
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )
        qis.add_bnb_regime_shadows(
            ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
        )
        set_spines(ax=ax, bottom_spine=False, left_spine=False)

        # vol time series
        ax = fig.add_subplot(gs[5, 2:])
        portfolio_data.plot_portfolio_vols(
            freq=perf_params.freq_vol,
            span=vol_rolling_window,
            time_period=time_period,
            ax=ax,
            **kwargs,
        )
        qis.add_bnb_regime_shadows(
            ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
        )
        set_spines(ax=ax, bottom_spine=False, left_spine=False)

        # benchmark betas
        ax = fig.add_subplot(gs[5, :2])
        factor_exposures = portfolio_data.compute_portfolio_benchmark_betas(
            benchmark_prices=benchmark_prices,
            time_period=None,
            freq_beta=freq_beta,
            factor_beta_span=factor_beta_span,
        )
        factor_exposures = time_period.locate(factor_exposures)
        factor_beta_title = (
            f"Rolling {factor_beta_span}-span holdings-weighted beta ({freq_beta}-freq),\n"
            f"{factor_beta_span}-return warm-up, {first_estimate_label(factor_exposures)}"
        )
        qis.plot_time_series(
            df=factor_exposures,
            var_format="{:,.2f}",
            legend_stats=qis.LegendStats.AVG_NONNAN_LAST,
            title=factor_beta_title,
            ax=ax,
            **{**kwargs, "preserve_gaps": True},
        )
        if factor_exposures.isna().all().all():
            ax.text(
                0.5,
                0.5,
                f"Insufficient history: {factor_beta_span}-return warm-up",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=fontsize,
            )
        qis.add_bnb_regime_shadows(
            ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
        )
        set_spines(ax=ax, bottom_spine=False, left_spine=False)

        # beta attribution
        ax = fig.add_subplot(gs[6, :2])
        factor_attribution = portfolio_data.compute_portfolio_benchmark_attribution(
            benchmark_prices=benchmark_prices,
            freq_beta=freq_beta,
            factor_beta_span=factor_beta_span,
            time_period=time_period,
        )
        factor_attribution_title = (
            f"Cumulative return attribution using rolling "
            f"{factor_beta_span}-span beta of {freq_beta}-freq returns"
        )
        qis.plot_time_series(
            df=factor_attribution.cumsum(axis=0),
            var_format="{:,.0%}",
            legend_stats=qis.LegendStats.LAST_NONNAN,
            title=factor_attribution_title,
            ax=ax,
            **kwargs,
        )
        qis.add_bnb_regime_shadows(
            ax=ax, pivot_prices=pivot_prices, regime_classifier=regime_classifier
        )
        set_spines(ax=ax, bottom_spine=False, left_spine=False)
        """
        # returns scatter
        with sns.axes_style("whitegrid"):
            portfolio_data.plot_returns_scatter(ax=fig.add_subplot(gs[6, 2:]),
                                                benchmark_price=benchmark_prices[regime_benchmark],
                                                time_period=time_period,
                                                freq=perf_params.freq_reg,
                                                is_grouped=is_grouped,
                                                **kwargs)

        """
        # vol regime data
        ax = fig.add_subplot(gs[6, 2:])
        portfolio_data.plot_vol_regimes(
            ax=ax,
            benchmark_price=benchmark_prices[regime_benchmark],
            is_grouped=is_grouped,
            time_period=time_period,
            freq=regime_classifier.freq,
            regime_classifier=regime_classifier,
            **kwargs,
            lookthrough_matrix=lookthrough_matrix,
            group_data=group_data,
        )
        """
        if len(benchmark_prices.columns) > 1:
            ax = fig.add_subplot(gs[12:14, 2:])
            portfolio_data.plot_vol_regimes(ax=ax,
                                            benchmark_price=benchmark_prices.iloc[:, 1],
                                            is_grouped=is_grouped,
                                            time_period=time_period,
                                            freq=regime_classifier.freq,
                                            regime_classifier=regime_classifier,
                                            **kwargs)
        """

    if add_grouped_weights_sheet:
        if portfolio_data.group_data is None:
            raise ValueError("need group data")

        total_column = "Total"
        grouped_weights_agg, grouped_weights_by_inst = (
            portfolio_data.get_grouped_long_short_weights(
                time_period=time_period,
                total_column=total_column,
                weights_freq=None,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )
        )

        grouped_weights_agg, grouped_weights_by_inst = compact_groups(
            grouped_weights_agg, grouped_weights_by_inst
        )
        lead_index = next(iter(grouped_weights_agg.values())).index
        current_date = lead_index[-1]
        past_date = qis.find_upto_date_from_datetime_index(
            index=lead_index, date=current_date - pd.Timedelta(days=weights_change_lag)
        )

        grouped_weights_agg_current = {}
        grouped_weights_agg_last = {}
        for key, weights in grouped_weights_agg.items():
            grouped_weights_agg_current[key] = weights.loc[current_date, :]
            grouped_weights_agg_last[key] = weights.loc[past_date, :]
        grouped_weights_agg_current = pd.DataFrame.from_dict(
            grouped_weights_agg_current, orient="columns"
        )
        grouped_weights_agg_last = pd.DataFrame.from_dict(
            grouped_weights_agg_last, orient="columns"
        )

        with sns.axes_style("darkgrid"):
            fig1 = plt.figure(figsize=figsize, constrained_layout=True)
            figs.append(fig1)
            fig1.suptitle(
                f"{portfolio_data.nav.name} Weights by groups for past date "
                f"{past_date.strftime('%d%b%Y')} "
                f" and current date {current_date.strftime('%d%b%Y')}",
                fontweight="bold",
                fontsize=8,
                color="blue",
            )
            instrument_groups = {
                key: value for key, value in grouped_weights_by_inst.items() if key != total_column
            }
            nrows = 1 + (len(instrument_groups) + 1) // 2
            gs = fig1.add_gridspec(nrows=nrows, ncols=2, wspace=0.0, hspace=0.0)
            local_kwargs = qis.update_kwargs(kwargs=kwargs, new_kwargs=dict(framealpha=0.9))

            local_kwargs_ = qis.update_kwargs(
                local_kwargs,
                new_kwargs=dict(
                    yvar_format="{:,.1%}",
                    stacked=False,
                    ncols=3,
                    add_bar_values=True,
                    total_rotation=90,
                    alpha=0.75,
                ),
            )
            ax = fig1.add_subplot(gs[0, 0])
            plot_asset_bars(
                df=grouped_weights_agg_last.T,
                title=f"Aggregated by groups on past date {past_date.strftime('%d%b%Y')}",
                ax=ax,
                **local_kwargs_,
            )

            ax = fig1.add_subplot(gs[0, 1])
            plot_asset_bars(
                df=grouped_weights_agg_current.T,
                title=f"Weights by groups on current date {current_date.strftime('%d%b%Y')}",
                ax=ax,
                **local_kwargs_,
            )

            for idx, (key, weights) in enumerate(instrument_groups.items()):
                df = pd.concat(
                    [
                        weights.loc[past_date, :].rename(past_date.strftime("%d%b%Y")),
                        weights.loc[current_date, :].rename(current_date.strftime("%d%b%Y")),
                    ],
                    axis=1,
                    sort=True,
                )
                ax = fig1.add_subplot(gs[1 + idx // 2, idx % 2])  # shift row by one
                plot_asset_bars(
                    df=df, asset_additive=True, title=f"{key} by instrument", ax=ax, **local_kwargs_
                )

    if add_current_signal_report and portfolio_data.strategy_signal_data is not None:
        fig = qis.generate_current_signal_report(
            portfolio_data=portfolio_data,
            **qis.update_kwargs(
                kwargs, dict(fontsize=5, figsize=figsize, y_limits=y_limits_signal)
            ),
        )
        figs.append(fig)

    if add_weight_change_report and portfolio_data.strategy_signal_data is not None:
        fig = qis.generate_weight_change_report(
            portfolio_data=portfolio_data,
            time_period=weight_report_time_period or time_period,
            sample_size=weights_change_lag,
            is_grouped=True,
            **qis.update_kwargs(kwargs, dict(fontsize=5, figsize=figsize)),
        )
        figs.append(fig)

    if add_performance_risk_attribution_sheet:
        # qqq
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        fig.suptitle(
            f"{portfolio_data.nav.name} P&L and risk attribution by instrument",
            fontweight="bold",
            fontsize=8,
            color="blue",
        )
        figs.append(fig)
        gs = fig.add_gridspec(nrows=5, ncols=4, wspace=0.0, hspace=0.0)

        """
        # current position
        with sns.axes_style("whitegrid"):
            portfolio_data.plot_current_weights(is_grouped=False,
                                                ax=fig.add_subplot(gs[0, :2]), **kwargs)
            portfolio_data.plot_current_weights(is_grouped=True,
                                                ax=fig.add_subplot(gs[0, 2:]), **kwargs)

        # change in position
        with sns.axes_style("whitegrid"):
            portfolio_data.plot_last_weights_change(is_grouped=False,
                                                    ax=fig.add_subplot(gs[1, :2]), **kwargs)
            portfolio_data.plot_last_weights_change(is_grouped=True,
                                                    ax=fig.add_subplot(gs[1, 2:]), **kwargs)

        # weights for ytd performance attribution
        with sns.axes_style("whitegrid"):
            portfolio_data.plot_current_weights(is_grouped=False,
                                                time_period=ytd_attribution_time_period,
                                                ax=fig.add_subplot(gs[2, :2]),
                                                **kwargs)
            portfolio_data.plot_current_weights(is_grouped=True,
                                                time_period=ytd_attribution_time_period,
                                                ax=fig.add_subplot(gs[2, 2:]),
                                                **kwargs)
        """
        # total and ytd performance attribution
        with sns.axes_style("whitegrid"):
            local_kwargs = qis.update_kwargs(kwargs=kwargs, new_kwargs=dict(legend_loc=None))
            portfolio_data.plot_performance_attribution(
                time_period=time_period,
                attribution_metric=qis.AttributionMetric.PNL,
                ax=fig.add_subplot(gs[0, :2]),
                **local_kwargs,
            )
            portfolio_data.plot_performance_attribution(
                time_period=ytd_attribution_time_period,
                attribution_metric=qis.AttributionMetric.PNL,
                ax=fig.add_subplot(gs[0, 2:]),
                **local_kwargs,
            )

        # total and ytd risk attribution
        with sns.axes_style("whitegrid"):
            local_kwargs = qis.update_kwargs(kwargs=kwargs, new_kwargs=dict(legend_loc=None))
            portfolio_data.plot_performance_attribution(
                time_period=time_period,
                attribution_metric=qis.AttributionMetric.PNL_RISK,
                ax=fig.add_subplot(gs[1, :2]),
                **local_kwargs,
            )
            portfolio_data.plot_performance_attribution(
                time_period=ytd_attribution_time_period,
                attribution_metric=qis.AttributionMetric.PNL_RISK,
                ax=fig.add_subplot(gs[1, 2:]),
                **local_kwargs,
            )

        # turnover
        with sns.axes_style("whitegrid"):
            local_kwargs = qis.update_kwargs(
                kwargs=kwargs,
                new_kwargs=dict(
                    legend_loc=None,
                    turnover_computation_type=turnover_computation_type,
                    is_unit_based_traded_volume=is_unit_based_traded_volume,
                    vols=turnover_vols,
                ),
            )
            portfolio_data.plot_performance_attribution(
                time_period=time_period,
                attribution_metric=qis.AttributionMetric.TURNOVER,
                ax=fig.add_subplot(gs[2, :2]),
                **local_kwargs,
            )
            portfolio_data.plot_performance_attribution(
                time_period=ytd_attribution_time_period,
                attribution_metric=qis.AttributionMetric.TURNOVER,
                ax=fig.add_subplot(gs[2, 2:]),
                **local_kwargs,
            )

        # vol adjusted turnover
        with sns.axes_style("whitegrid"):
            local_kwargs = qis.update_kwargs(
                kwargs=kwargs,
                new_kwargs=dict(
                    legend_loc=None,
                    turnover_computation_type=turnover_computation_type,
                    is_unit_based_traded_volume=is_unit_based_traded_volume,
                    vols=turnover_vols,
                ),
            )
            portfolio_data.plot_performance_attribution(
                time_period=time_period,
                attribution_metric=qis.AttributionMetric.VOL_ADJUSTED_TURNOVER,
                ax=fig.add_subplot(gs[3, :2]),
                **local_kwargs,
            )
            portfolio_data.plot_performance_attribution(
                time_period=ytd_attribution_time_period,
                attribution_metric=qis.AttributionMetric.VOL_ADJUSTED_TURNOVER,
                ax=fig.add_subplot(gs[3, 2:]),
                **local_kwargs,
            )

        # costs
        with sns.axes_style("whitegrid"):
            local_kwargs = qis.update_kwargs(
                kwargs=kwargs,
                new_kwargs=dict(
                    legend_loc=None,
                    is_unit_based_traded_volume=is_unit_based_costs,
                ),
            )
            portfolio_data.plot_performance_attribution(
                time_period=time_period,
                attribution_metric=qis.AttributionMetric.COSTS,
                ax=fig.add_subplot(gs[4, :2]),
                **local_kwargs,
            )
            portfolio_data.plot_performance_attribution(
                time_period=ytd_attribution_time_period,
                attribution_metric=qis.AttributionMetric.COSTS,
                ax=fig.add_subplot(gs[4, 2:]),
                **local_kwargs,
            )

    # set 1y time period for exposures
    if is_1y_exposures:
        time_period1 = qis.get_time_period_shifted_by_years(time_period=time_period)
        regime_classifier1 = BenchmarkReturnsQuantilesRegime(freq="ME")
    else:
        time_period1 = weight_report_time_period or time_period
        regime_classifier1 = regime_classifier

    if add_grouped_exposures:
        grouped_weights_agg, grouped_weights_by_inst = (
            portfolio_data.get_grouped_long_short_weights(
                time_period=time_period1,
                lookthrough_matrix=lookthrough_matrix,
                group_data=group_data,
            )
        )
        grouped_weights_agg, grouped_weights_by_inst = compact_groups(
            grouped_weights_agg, grouped_weights_by_inst
        )
        nrows = len(grouped_weights_agg.keys())
        fig1 = plt.figure(figsize=figsize, constrained_layout=True)
        figs.append(fig1)
        fig1.suptitle(
            f"{portfolio_data.nav.name} Exposures by groups for period {time_period1.to_str()}",
            fontweight="bold",
            fontsize=8,
            color="blue",
        )
        gs = fig1.add_gridspec(nrows=nrows, ncols=2, wspace=0.0, hspace=0.0)
        local_kwargs = qis.update_kwargs(kwargs=kwargs, new_kwargs=dict(framealpha=0.9))
        for idx, (group, exposures_agg) in enumerate(grouped_weights_agg.items()):
            datas = {
                f"{group} aggregated": grouped_weights_agg[group],
                f"{group} by instrument": grouped_weights_by_inst[group],
            }
            for idx_, (key, df) in enumerate(datas.items()):
                ax = fig1.add_subplot(gs[idx, idx_])
                plot_asset_time_series(
                    df=df,
                    var_format="{:,.0%}",
                    legend_stats=qis.LegendStats.AVG_MIN_MAX_LAST,
                    title=f"{key}",
                    ax=ax,
                    **local_kwargs,
                )
                qis.add_bnb_regime_shadows(
                    ax=ax,
                    pivot_prices=time_period1.locate(pivot_prices),
                    regime_classifier=regime_classifier1,
                )
                set_spines(ax=ax, bottom_spine=False, left_spine=False)
                ax.axhline(0, color="black", linewidth=0.5)

    if add_grouped_cum_pnl:
        grouped_pnls_agg, grouped_pnls_by_inst = portfolio_data.get_grouped_cum_pnls(
            time_period=time_period1, lookthrough_matrix=lookthrough_matrix, group_data=group_data
        )
        grouped_pnls_agg, grouped_pnls_by_inst = compact_groups(
            grouped_pnls_agg, grouped_pnls_by_inst
        )
        nrows = len(grouped_pnls_agg.keys())
        fig1 = plt.figure(figsize=figsize, constrained_layout=True)
        figs.append(fig1)
        fig1.suptitle(
            f"{portfolio_data.nav.name} P&L by groups for period {time_period1.to_str()}",
            fontweight="bold",
            fontsize=8,
            color="blue",
        )
        gs = fig1.add_gridspec(nrows=nrows, ncols=2, wspace=0.0, hspace=0.0)
        local_kwargs = qis.update_kwargs(kwargs=kwargs, new_kwargs=dict(framealpha=0.9))
        for idx, (group, pnls_agg) in enumerate(grouped_pnls_agg.items()):
            datas = {
                f"{group} aggregated": grouped_pnls_agg[group],
                f"{group} by instrument": grouped_pnls_by_inst[group],
            }
            for idx_, (key, df) in enumerate(datas.items()):
                ax = fig1.add_subplot(gs[idx, idx_])
                plot_asset_time_series(
                    df=df,
                    var_format="{:,.0%}",
                    legend_stats=qis.LegendStats.LAST_NONNAN,
                    title=f"{key}",
                    ax=ax,
                    **local_kwargs,
                )
                qis.add_bnb_regime_shadows(
                    ax=ax,
                    pivot_prices=time_period1.locate(pivot_prices),
                    regime_classifier=regime_classifier1,
                )
                set_spines(ax=ax, bottom_spine=False, left_spine=False)

    if add_instrument_history_report:
        if df_to_add is None:
            ac_data = portfolio_data.group_data.to_frame(name="AC")
            if portfolio_data.instrument_names is not None:
                df_to_add = pd.concat(
                    [portfolio_data.instrument_names.rename("Name"), ac_data], axis=1, sort=True
                )
            else:
                df_to_add = ac_data

        perf_columns = (
            qis.PerfStat.START_DATE,
            qis.PerfStat.END_DATE,
            qis.PerfStat.PA_RETURN,
            qis.PerfStat.VOL,
            qis.PerfStat.SHARPE_RF0,
            qis.PerfStat.MAX_DD,
            qis.PerfStat.MAX_DD_VOL,
            qis.PerfStat.SKEWNESS,
        )

        history_prices, history_title = price_tails(
            time_period.locate(portfolio_data.prices),
            kwargs["asset_tail_count"],
            "Program Instrument Universe",
        )
        fig = qis.generate_price_history_report(
            prices=history_prices,
            **qis.update_kwargs(
                kwargs, dict(fontsize=4, figsize=figsize, perf_columns=perf_columns)
            ),
        )
        fig.suptitle(history_title, fontweight="bold", fontsize=8, color="blue")
        figs.append(fig)

    if add_drawdown_analysis_sheet:
        figs.append(plot_drawdown_analysis(
            portfolio_nav, time_period.locate(inference_benchmarks[regime_benchmark]),
            benchmark_drawdown_min_depth, benchmark_drawdown_windows, figsize))
    if appendix is not None:
        append_attribution(figs, appendix, options)
    return figs
