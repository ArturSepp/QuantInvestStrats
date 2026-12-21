"""
the risk-adjusted performance table: one price panel in, one row of statistics per asset out.

``compute_ra_perf_table`` is the entry point and assembles two halves -
``compute_performance_table`` for the return metrics and ``compute_risk_table`` for volatility,
drawdowns and higher moments - then derives the ratio family from them. Every column is a
``PerfStat`` member, and the ``*_TABLE_COLUMNS`` tuples at the top of the module are the
presets that reporting functions select from; downstream code depends on their order.

Nothing here is frequency-free. ``PerfParams`` carries the sampling grid for each statistic
separately - ``freq_vol`` for the Sharpe denominator, ``freq_reg`` for the regressions,
``freq_drawdown`` at 'D' so the peak-to-trough path is not smoothed onto the reporting grid -
and volatility computed on monthly returns is a different number from volatility computed on
daily returns, not a rescaling of it. State the frequency wherever a number is quoted.

Sharpe is not one statistic. The table emits the conventions side by side as distinct columns,
so the choice is made by picking a column rather than by a flag: ``SHARPE_RF0`` over p.a.
return, ``SHARPE_EXCESS`` over p.a. excess return, ``SHARPE_LOG_AN`` and ``SHARPE_LOG_EXCESS``
on annualised log returns, with those ratio-only numerators sampled on the same complete
``freq_vol`` boundaries as risk and bounded by each asset's final sampled observation. Visible
return columns retain native observed endpoints. The arithmetic pair ``SHARPE_ARITH`` and
``SHARPE_ARITH_EXCESS``,

    SR = sqrt(af) E[r] / sqrt(Var[r])

on simple returns, is computed inline in ``compute_risk_table`` so numerator and denominator
share one return series. ``compute_sharpe_arithmetic`` is a standalone helper with the same
formula for callers holding returns; the table does not call it.
Every excess variant uses ``PerfParams.rates_data``; without it each equals its zero-rate column.
``PerfParams.sharpe_convention`` labels which object a *regime* Sharpe reports and is read in
``qis/perfstats/regime_classifier.py``, not here. Summary in ``qis/docs/sharpe_conventions.md``;
derivations in the handbook chapter on Sharpe ratios.

Drawdowns live here too - ``compute_rolling_drawdowns``, ``compute_max_current_drawdown``,
``compute_drawdowns_stats_table`` for the episode table. Regime-conditional versions of these
statistics belong in ``qis/perfstats/regime_classifier.py``.
"""
# packages
import numpy as np
import pandas as pd
from qis.utils._pandas_compat import infer_freq as _infer_freq
from scipy.stats import kurtosis, skew
from typing import Callable, List, Union, Tuple, Optional, Literal, cast

# qis
import qis.utils.regression as ols
import qis.perfstats.returns as ret
from qis.perfstats.config import PerfStat, PerfParams, ReturnTypes
from qis.utils.annualisation import get_annualization_factor, infer_annualisation_factor_from_df

# =============================================================================
# COLUMN PRESET DEFINITIONS
# =============================================================================
# These tuples define the standard column orderings used by reporting functions
# downstream. Do not reorder or remove without checking dependents.

STANDARD_TABLE_COLUMNS = (PerfStat.START_DATE,
                          PerfStat.END_DATE,
                          PerfStat.PA_RETURN,
                          PerfStat.VOL,
                          PerfStat.SHARPE_RF0,
                          PerfStat.MAX_DD,
                          PerfStat.MAX_DD_VOL,
                          PerfStat.SKEWNESS,
                          PerfStat.KURTOSIS)

LN_TABLE_COLUMNS = (PerfStat.START_DATE,
                    PerfStat.END_DATE,
                    PerfStat.TOTAL_RETURN,
                    PerfStat.PA_RETURN,
                    PerfStat.AN_LOG_RETURN,
                    PerfStat.VOL,
                    PerfStat.SHARPE_RF0,
                    PerfStat.SHARPE_LOG_AN,
                    PerfStat.MAX_DD,
                    PerfStat.MAX_DD_VOL,
                    PerfStat.SKEWNESS,
                    PerfStat.KURTOSIS)

LN_BENCHMARK_TABLE_COLUMNS = (PerfStat.START_DATE,
                              PerfStat.END_DATE,
                              PerfStat.TOTAL_RETURN,
                              PerfStat.PA_RETURN,
                              PerfStat.AN_LOG_RETURN,
                              PerfStat.VOL,
                              PerfStat.SHARPE_RF0,
                              PerfStat.SHARPE_LOG_AN,
                              PerfStat.MAX_DD,
                              PerfStat.MAX_DD_VOL,
                              PerfStat.SKEWNESS,
                              PerfStat.KURTOSIS,
                              PerfStat.EX_POST_TRE,
                              PerfStat.ALPHA,
                              PerfStat.BETA,
                              PerfStat.R2)

LN_BENCHMARK_TABLE_COLUMNS_SHORT = (PerfStat.TOTAL_RETURN,
                                    PerfStat.PA_RETURN,
                                    PerfStat.AN_LOG_RETURN,
                                    PerfStat.VOL,
                                    PerfStat.SHARPE_RF0,
                                    PerfStat.SHARPE_LOG_AN,
                                    PerfStat.MAX_DD,
                                    PerfStat.MAX_DD_VOL,
                                    PerfStat.SKEWNESS,
                                    PerfStat.EX_POST_TRE,
                                    PerfStat.ALPHA,
                                    PerfStat.BETA,
                                    PerfStat.R2)

EXTENDED_TABLE_COLUMNS = (PerfStat.START_DATE,
                          PerfStat.END_DATE,
                          PerfStat.START_PRICE,
                          PerfStat.END_PRICE,
                          PerfStat.TOTAL_RETURN,
                          PerfStat.PA_RETURN,
                          PerfStat.VOL,
                          PerfStat.SHARPE_RF0,
                          PerfStat.SHARPE_EXCESS,
                          PerfStat.MAX_DD,
                          PerfStat.MAX_DD_VOL,
                          PerfStat.SKEWNESS,
                          PerfStat.KURTOSIS)

COMPACT_TABLE_COLUMNS = (PerfStat.TOTAL_RETURN,
                         PerfStat.PA_RETURN,
                         PerfStat.VOL,
                         PerfStat.SHARPE_RF0,
                         PerfStat.MAX_DD,
                         PerfStat.MAX_DD_VOL,
                         PerfStat.SKEWNESS)

SMALL_TABLE_COLUMNS = (PerfStat.TOTAL_RETURN,
                       PerfStat.PA_RETURN,
                       PerfStat.VOL,
                       PerfStat.SHARPE_EXCESS,
                       PerfStat.MAX_DD)

BENCHMARK_TABLE_COLUMNS = (PerfStat.PA_RETURN,
                           PerfStat.VOL,
                           PerfStat.SHARPE_RF0,
                           PerfStat.MAX_DD,
                           PerfStat.SKEWNESS,
                           PerfStat.EX_POST_TRE,
                           PerfStat.ALPHA_AN,
                           PerfStat.BETA,
                           PerfStat.R2,
                           PerfStat.ALPHA_PVALUE)

BENCHMARK_TABLE_COLUMNS2 = (PerfStat.TOTAL_RETURN,
                            PerfStat.PA_RETURN,
                            PerfStat.VOL,
                            PerfStat.SHARPE_EXCESS,
                            PerfStat.MAX_DD,
                            PerfStat.MAX_DD_VOL,
                            PerfStat.SKEWNESS,
                            PerfStat.EX_POST_TRE,
                            PerfStat.ALPHA_AN,
                            PerfStat.BETA,
                            PerfStat.R2)


# =============================================================================
# INTERNAL HELPERS
# =============================================================================

def _safe_downside_vol(returns_array: np.ndarray, vol_dt: float) -> float:
    """Compute annualised downside volatility with safe handling of empty/sparse arrays.

    The downside vol here is the annualised sample standard deviation (``ddof=1``) of the
    strictly negative returns about their own mean. With 0 or 1 negative observations it is
    undefined; np.std would warn and return NaN, so this helper returns NaN without the warning.

    Args:
        returns_array: 1-D array of returns (any sign).
        vol_dt: Square-root annualisation factor (e.g. sqrt(252) for daily).

    Returns:
        Annualised downside volatility, or NaN if fewer than 2 negative observations.
    """
    neg_returns = returns_array[returns_array < 0.0]
    if len(neg_returns) < 2:
        # ddof=1 with N<2 is undefined: report a missing value, not a zero that would make the
        # Sortino ratio infinite
        return np.nan
    return vol_dt * float(np.std(neg_returns, ddof=1))


def _prices_at_freq_with_terminal_support(prices: pd.DataFrame,
                                          freq: Optional[str]
                                          ) -> pd.DataFrame:
    """Sample prices without extending a column beyond its final observation.

    Args:
        prices: Price panel whose columns may have different observed endpoints.
        freq: Target sampling frequency, or None to retain the input grid.

    Returns:
        Sampled price panel preserving the existing leading/interior fill behavior while leaving
        every column missing after its own final observed timestamp.
    """
    sampled_prices = cast(
        pd.DataFrame,
        ret.prices_at_freq(prices=prices, freq=freq),
    ).copy()

    # A shared sampling grid may continue after one asset terminates. Restore each column's own
    # endpoint so later panel dates cannot manufacture flat returns or observations for that asset.
    for position in range(prices.shape[1]):
        observed_prices = prices.iloc[:, position].dropna()
        if observed_prices.empty:
            sampled_prices.iloc[:, position] = np.nan
        else:
            terminal_date = observed_prices.index.max()
            sampled_prices.iloc[sampled_prices.index > terminal_date, position] = np.nan
    return sampled_prices


def _drawdown_paths_with_terminal_observation(prices: pd.DataFrame,
                                              sampled_prices: pd.DataFrame
                                              ) -> List[pd.Series]:
    """Per-asset drawdown paths on the sampled grid, ending at each asset's final observation.

    Calendar sampling keeps complete boundaries only, so on a coarse drawdown grid the trailing
    incomplete period would be dropped and a fall inside it would be invisible to the maximum and
    current drawdowns. Each asset's own final observed level is appended when it falls after its
    last sampled boundary. Assets are handled separately, so one asset's final date never adds a
    point to another asset's path.

    Args:
        prices: Unsampled price panel.
        sampled_prices: The same panel sampled on the drawdown grid by
            ``_prices_at_freq_with_terminal_support``, in the same column order.

    Returns:
        One float Series per column, in column order: the sampled levels from the first to the
        last valid one, with any interior missing values kept, followed by the final observed
        level when it lies between boundaries. A column without observations gives an empty
        Series.
    """
    paths = []
    for position in range(prices.shape[1]):
        sampled = sampled_prices.iloc[:, position]
        # trim leading and trailing gaps only: an interior gap stays missing, so no return spans
        # it, as on the panel grid
        valid_positions = np.flatnonzero(sampled.notna().to_numpy(dtype=bool))
        if valid_positions.size == 0:
            sampled = sampled.iloc[0:0]
        else:
            sampled = sampled.iloc[valid_positions[0]:valid_positions[-1] + 1]
        path = pd.Series(sampled.to_numpy(dtype=float, na_value=np.nan), index=sampled.index,
                         dtype=float)
        observed = prices.iloc[:, position].dropna().sort_index()
        if not observed.empty:
            terminal_date = observed.index[-1]
            if path.empty or terminal_date > path.index[-1]:
                terminal_level = float(observed.to_numpy(dtype=float, na_value=np.nan)[-1])
                terminal = pd.Series([terminal_level], index=[terminal_date], dtype=float)
                path = terminal if path.empty else pd.concat([path, terminal])
        paths.append(path)
    return paths


def resolve_benchmark_source(prices: pd.DataFrame,
                             benchmark: Optional[str],
                             benchmark_price: Optional[pd.Series]
                             ) -> Tuple[pd.DataFrame, str]:
    """Normalise the three input modes for benchmark specification.

    The benchmark can be supplied in three ways:
      Case 1: ``benchmark`` is a column name already in ``prices``, ``benchmark_price`` is None.
      Case 2: ``benchmark_price`` is a Series, ``benchmark`` is None — the Series name is used
              and the Series is reindexed/concatenated into ``prices``.
      Case 3: Both supplied — ``benchmark_price`` is concatenated into ``prices`` under the
              name given by ``benchmark`` (Series name is ignored). If the column is already
              present in ``prices`` it is left as-is.

    Args:
        prices: Asset price DataFrame.
        benchmark: Optional non-empty benchmark column name.
        benchmark_price: Optional benchmark price Series. Its name must be a non-empty string
            when ``benchmark`` is omitted.

    Returns:
        Tuple of (prices DataFrame possibly augmented with benchmark column, benchmark name).

    Raises:
        ValueError: If neither benchmark source is supplied, the resolved name is not a non-empty
            string, the selected name occurs more than once in prices, a name-only source is
            absent from prices, or benchmark_price is not a Series.
    """
    # Require one usable logical label before selecting or adding a physical benchmark column.
    if benchmark is not None and (not isinstance(benchmark, str) or not benchmark):
        raise ValueError("benchmark must be a non-empty string")

    # benchmark_price was supplied — type check
    if benchmark_price is not None and not isinstance(benchmark_price, pd.Series):
        raise ValueError(f"benchmark_price must be pd.Series not {type(benchmark_price)}")

    if benchmark is None:
        if benchmark_price is None:
            raise ValueError("provide either benchmark name in prices or benchmark_price")
        series_name = benchmark_price.name
        if not isinstance(series_name, str) or not series_name:
            raise ValueError(
                "benchmark_price must have a non-empty string name when benchmark is not supplied"
            )
        name = series_name
    else:
        name = benchmark

    # A logical benchmark must never select an ambiguous two-dimensional price source.
    # ``Index.__eq__`` can return a nullable BooleanArray when another column label is
    # ``pd.NA``; counting that array asks for the truth value of NA and raises. Restrict
    # equality to string labels because ``name`` has already been validated as a string.
    matches = sum(isinstance(label, str) and label == name for label in prices.columns)
    if matches > 1:
        raise ValueError(
            f"benchmark {name!r} must identify one unique prices column; found {matches}"
        )
    if matches == 1:
        # Existing in-panel data remains authoritative over a supplied Series.
        return prices, name
    if benchmark_price is None:
        raise ValueError(f"{name} is not in {prices.columns.to_list()}")

    # Add a zero-match Series only after label and source cardinality are unambiguous.
    aligned = benchmark_price.reindex(index=prices.index, method='ffill').ffill()
    prices_out = pd.concat([aligned.rename(name), prices], axis=1, sort=True)
    return prices_out, name


# =============================================================================
# PERFORMANCE TABLE
# =============================================================================

def compute_performance_table(prices: Union[pd.DataFrame, pd.Series],
                              perf_params: PerfParams,
                              ) -> pd.DataFrame:
    """Compute return-based performance metrics per asset.

    Iterates per asset and delegates to ``ret.compute_returns_dict``, which produces
    total return, p.a. return, log returns and related statistics. Per-asset iteration
    is required because each column is dropped of NaNs independently to handle assets
    with different inception dates.

    Args:
        prices: DataFrame of asset price levels (dates × assets). A Series is treated as one
            column named after it.
        perf_params: Performance parameter object specifying frequencies and conventions. None
            uses ``PerfParams()``, without inferring a frequency.

    Returns:
        DataFrame indexed by asset with columns from the returns dict.

    Raises:
        TypeError: If ``prices`` is neither a DataFrame nor a Series.

    Note:
        ``compute_ra_perf_table`` calls this once on the native history for its visible return
        columns and once on ``freq_vol`` boundaries for ratio-only numerators. This duplication
        keeps both public contracts explicit and could be cached for unusually large panels.
    """
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
    if not isinstance(prices, pd.DataFrame):
        raise TypeError(f"prices must be pd.DataFrame or pd.Series, not {type(prices)}")

    if perf_params is None:
        perf_params = PerfParams()

    # Build per-asset return dict — each asset is dropna'd separately to respect
    # heterogeneous inception dates across the panel.
    dict_data = {}
    for asset in prices:
        asset_data = prices[asset].dropna()  # force drop na
        return_dict = ret.compute_returns_dict(prices=asset_data, perf_params=perf_params)
        dict_data[asset] = return_dict
        # keys will be rows = asset, column = keys in return_dict
    data = pd.DataFrame.from_dict(data=dict_data, orient='index')
    return data


# =============================================================================
# RISK TABLE
# =============================================================================

def compute_risk_table(prices: pd.DataFrame,
                       perf_params: PerfParams = None
                       ) -> pd.DataFrame:
    """Compute risk metrics (vol, drawdown, skew/kurtosis) per asset using vectorised ops.

    Resamples prices at the configured frequencies for vol, drawdown and skewness, then
    computes the return-based risk metrics column-wise on the full DataFrame and the drawdown
    metrics per asset. Interior gaps retain the established fill policy, while every reduction
    stops at the corresponding asset's final observed price.

    Grids: ``VOL``, ``DOWNSIDE_VOL``, ``NUM_OBS`` and the arithmetic family use complete
    ``freq_vol`` boundaries; ``SKEWNESS`` and ``KURTOSIS`` use ``freq_skewness``; ``MAX_DD``,
    ``CURRENT_DD``, ``WORST`` and ``BEST`` use ``freq_drawdown`` (calendar days by default)
    followed by each asset's final observation when that falls between boundaries, so on a
    coarse grid a trailing incomplete period is included and ``CURRENT_DD`` is the drawdown at
    the last observation.

    Args:
        prices: DataFrame of asset price levels (dates × assets).
        perf_params: Performance parameter object. If None, a default PerfParams() is used,
            without inferring a frequency.

    Returns:
        DataFrame indexed by asset with risk metric columns including:
        VOL, DOWNSIDE_VOL, AVG_LOG_RETURN, AVG_ARITH_RETURN, AN_ARITH_RETURN,
        AVG_ARITH_EXCESS_RETURN, AN_ARITH_EXCESS_RETURN, SHARPE_ARITH,
        SHARPE_ARITH_EXCESS, START_DATE, END_DATE, NUM_OBS,
        MAX_DD, CURRENT_DD, MAX_DD_VOL, WORST, BEST, SKEWNESS, KURTOSIS.
        Undefined values are missing rather than zero: ``DOWNSIDE_VOL`` with fewer than two
        negative returns, and ``MAX_DD_VOL`` when ``VOL`` is missing or zero.

    Raises:
        TypeError: If ``prices`` is not a DataFrame.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError(f"prices must be dataframe.")

    if perf_params is None:
        perf_params = PerfParams()

    # ── Resample to the three configured frequencies (vol, drawdown, skewness) ──
    sampled_prices_vol = _prices_at_freq_with_terminal_support(
        prices=prices,
        freq=perf_params.freq_vol,
    )

    # drawdowns are computed using its own freq
    if perf_params.freq_vol == perf_params.freq_drawdown:
        dd_sampled_prices = sampled_prices_vol
    else:
        dd_sampled_prices = _prices_at_freq_with_terminal_support(
            prices=prices,
            freq=perf_params.freq_drawdown,
        )

    # skeweness computed at own frequency
    if perf_params.freq_vol == perf_params.freq_skewness:
        sampled_prices_skew = sampled_prices_vol
    else:
        sampled_prices_skew = _prices_at_freq_with_terminal_support(
            prices=prices,
            freq=perf_params.freq_skewness,
        )

    an_factor = infer_annualisation_factor_from_df(data=sampled_prices_vol)
    vol_dt = np.sqrt(an_factor)

    # ── Compute returns once at the vol and skewness frequencies ──
    # Sampling above has already retained the established interior fill. Disable the second,
    # unbounded fill so to_returns cannot recreate the terminal tail that sampling restored.
    returns_vol = ret.to_returns(prices=sampled_prices_vol,
                                 return_type=perf_params.return_type,
                                 ffill_nans=False,
                                 drop_first=True)
    returns_skew = ret.to_returns(prices=sampled_prices_skew,
                                  return_type=perf_params.return_type,
                                  ffill_nans=False,
                                  drop_first=True)
    # Drawdown paths are per asset: the sampled boundaries plus the asset's own final
    # observation, so a trailing incomplete period on a coarse grid is not dropped.
    dd_paths = _drawdown_paths_with_terminal_observation(prices=prices,
                                                         sampled_prices=dd_sampled_prices)

    # ── Bulk vectorised metrics across all assets ──
    # std uses ddof=1 to match the original per-asset numpy call.
    vol_series = returns_vol.std(ddof=1) * vol_dt
    avg_log_return = returns_vol.mean()  # nanmean equivalent for pandas

    # ── Arithmetic Sharpe family ──
    # SR_arith = sqrt(af) * mean(r_m) / std(r_m) on simple returns at freq_vol
    # (Sharpe 1994 plug-in estimator). Numerator and denominator are paired on the
    # same simple-return series and do not reuse the table vol, which follows
    # perf_params.return_type (LOG by default). The std(r) vs std(l) gap is first order in
    # the periodic volatility relative to the vol itself, s(l)/s(r) ~ 1 - skew*s(r)/2 - mean(r)
    # (0.993 for monthly gold in the Sharpe chapter), so the two vols are not interchangeable.
    # Note SR_arith is an estimate at the sampling frequency freq_vol.
    if perf_params.return_type == ReturnTypes.RELATIVE:
        returns_arith = returns_vol
    else:
        returns_arith = ret.to_returns(
            prices=sampled_prices_vol,
            return_type=ReturnTypes.RELATIVE,
            ffill_nans=False,
            drop_first=True,
        )
    avg_arith_return = returns_arith.mean()  # periodic mean of simple returns
    sharpe_arith = vol_dt * avg_arith_return.divide(returns_arith.std(ddof=1))
    if perf_params.rates_data is not None:
        # periodic excess simple returns r_m - rf_{m-1}*dt_m, lag=1 rate convention
        # consistent with the compounded excess-nav path in returns.py
        # Restore the price boundary removed by drop_first so the first realized return has an
        # elapsed funding interval. The boundary remains NaN and is discarded after alignment.
        returns_arith_with_boundary = returns_arith.reindex(sampled_prices_vol.index)
        excess_returns_arith = ret.compute_excess_returns(
            returns=returns_arith_with_boundary,
            rates_data=perf_params.rates_data,
        ).loc[returns_arith.index]
        avg_arith_excess_return = excess_returns_arith.mean()
        sharpe_arith_excess = vol_dt * avg_arith_excess_return.divide(excess_returns_arith.std(ddof=1))
    else:  # rf = 0: excess objects collapse to plain, mirroring the pa excess convention
        avg_arith_excess_return = avg_arith_return
        sharpe_arith_excess = sharpe_arith

    # max / current drawdown and extreme returns on each asset's drawdown path
    max_dd_values, current_dd_values, worst_values, best_values = [], [], [], []
    for path in dd_paths:
        if path.empty:
            max_dd_values.append(np.nan)
            current_dd_values.append(np.nan)
            worst_values.append(np.nan)
            best_values.append(np.nan)
            continue
        path_max_dd, path_current_dd = compute_max_current_drawdown(prices=path)
        # Preserve missing price gaps rather than letting pandas choose an implicit fill policy.
        path_returns = path.pct_change(fill_method=None).iloc[1:]
        max_dd_values.append(path_max_dd)
        current_dd_values.append(path_current_dd)
        worst_values.append(path_returns.min() if not path_returns.empty else np.nan)
        best_values.append(path_returns.max() if not path_returns.empty else np.nan)
    # Wrap in Series for O(1) by-name lookup in the asset loop below.
    max_dds = pd.Series(max_dd_values, index=prices.columns, dtype=float)
    current_dds = pd.Series(current_dd_values, index=prices.columns, dtype=float)
    worst_series = pd.Series(worst_values, index=prices.columns, dtype=float)
    best_series = pd.Series(best_values, index=prices.columns, dtype=float)

    # skew/kurtosis via scipy on dropna'd numpy arrays per column (scipy's pandas
    # methods don't expose bias=False consistently across versions).
    skew_series = returns_skew.apply(
        lambda s: skew(s.dropna().to_numpy(), bias=False) if s.dropna().size > 2 else np.nan
    )
    kurt_series = returns_skew.apply(
        lambda s: kurtosis(s.dropna().to_numpy(), bias=False) if s.dropna().size > 3 else np.nan
    )

    # downside vol — missing with fewer than two negative returns
    downside_vol_series = returns_vol.apply(
        lambda s: _safe_downside_vol(s.dropna().to_numpy(), vol_dt)
    )

    # ── Assemble per-asset rows ──
    # Per-asset metadata (start/end dates, obs count) still needs the dropna trick.
    def as_float(value) -> float:
        # Nullable reductions can return pd.NA, which float() cannot convert.
        return np.nan if value is pd.NA else float(value)

    dict_data = {}
    for asset in sampled_prices_vol:
        sampled_price = sampled_prices_vol[asset].dropna()
        n_obs = len(sampled_price.index) - 1 if len(sampled_price.index) > 1 else 0

        if n_obs > 0:
            vol = as_float(vol_series[asset])
            max_dd_val = float(max_dds[asset])
            asset_dict = {
                PerfStat.VOL.to_str(): vol,
                PerfStat.DOWNSIDE_VOL.to_str(): float(downside_vol_series[asset]),
                PerfStat.AVG_LOG_RETURN.to_str(): as_float(avg_log_return[asset]),
                PerfStat.AVG_ARITH_RETURN.to_str(): as_float(avg_arith_return[asset]),
                PerfStat.AN_ARITH_RETURN.to_str(): as_float(an_factor * avg_arith_return[asset]),
                PerfStat.AVG_ARITH_EXCESS_RETURN.to_str(): as_float(avg_arith_excess_return[asset]),
                PerfStat.AN_ARITH_EXCESS_RETURN.to_str(): as_float(
                    an_factor * avg_arith_excess_return[asset]),
                PerfStat.SHARPE_ARITH.to_str(): as_float(sharpe_arith[asset]),
                PerfStat.SHARPE_ARITH_EXCESS.to_str(): as_float(sharpe_arith_excess[asset]),
                PerfStat.START_DATE.to_str(): sampled_price.index[0],
                PerfStat.END_DATE.to_str(): sampled_price.index[-1],
                PerfStat.NUM_OBS.to_str(): n_obs,
                PerfStat.MAX_DD.to_str(): max_dd_val,
                PerfStat.CURRENT_DD.to_str(): float(current_dds[asset]),
                # undefined, not zero, when the volatility is missing (one return) or zero
                PerfStat.MAX_DD_VOL.to_str(): max_dd_val / vol if vol > 0.0 else np.nan,
                PerfStat.WORST.to_str(): float(worst_series[asset]),
                PerfStat.BEST.to_str(): float(best_series[asset]),
                PerfStat.SKEWNESS.to_str(): float(skew_series[asset]) if pd.notna(skew_series[asset]) else np.nan,
                PerfStat.KURTOSIS.to_str(): float(kurt_series[asset]) if pd.notna(kurt_series[asset]) else np.nan,
            }
        else:
            # not enough data for any metric
            asset_dict = {PerfStat.VOL.to_str(): np.nan,
                          PerfStat.AVG_LOG_RETURN.to_str(): np.nan,
                          PerfStat.START_DATE.to_str(): np.nan,
                          PerfStat.END_DATE.to_str(): np.nan,
                          PerfStat.NUM_OBS.to_str(): 0
                          }
        dict_data[asset] = asset_dict

    data = pd.DataFrame.from_dict(data=dict_data, orient='index')
    return data


# =============================================================================
# RISK-ADJUSTED PERFORMANCE TABLE
# =============================================================================

def compute_ra_perf_table(prices: Union[pd.DataFrame, pd.Series],
                          perf_params: PerfParams = None
                          ) -> pd.DataFrame:
    """Compute the full risk-adjusted performance table.

    Combines outputs from ``compute_performance_table`` (return metrics) and
    ``compute_risk_table`` (volatility, drawdowns, higher moments) and derives
    the standard ratio family: Sharpe (rf=0, excess, log-annualised, log-excess,
    arithmetic, arithmetic-excess), Sortino, Calmar.

    Args:
        prices: DataFrame or Series of asset price levels.
        perf_params: Performance parameter object. If None, the frequency is inferred from the
            index: ``PerfParams(freq=pd.infer_freq(prices.index))``. A regular business-day
            index then gives ``freq_vol``, ``freq_reg`` and ``freq_excess_return`` of 'B'
            (volatility annualised with 252), while ``freq_drawdown`` stays 'D' and
            ``freq_skewness`` 'ME'; an irregular index, for which ``pd.infer_freq`` returns
            None, gives the ``PerfParams()`` defaults. Pass an explicit ``PerfParams`` for
            reproducible grids.

    Returns:
        DataFrame indexed by asset with all performance and risk columns merged.
        Overlapping columns (e.g. START_DATE, END_DATE) are present once, taken
        from the performance table. Visible return columns retain each asset's native observed
        endpoints. The p.a., log, excess, and Sortino ratio numerators instead use complete
        ``freq_vol`` boundaries within each asset's observed support, so they describe the same
        sample as their volatility denominators without extending terminated histories. The
        Calmar numerator is the native-endpoint ``PA_EXCESS_RETURN``, because its denominator
        ``MAX_DD`` is measured on ``freq_drawdown`` up to each asset's final observation.
        Undefined ratios are missing rather than infinite: ``SORTINO_RATIO`` with fewer than
        two negative ``freq_vol`` returns and ``CALMAR_RATIO`` for a history that is never
        under water.
    """
    if perf_params is None:
        perf_params = PerfParams(freq=_infer_freq(prices.index))

    if isinstance(prices, pd.Series):
        prices = prices.to_frame()

    perf_table = compute_performance_table(prices=prices, perf_params=perf_params)
    risk_table = compute_risk_table(prices=prices, perf_params=perf_params)

    # Pair ratio-only returns with the sampled risk boundaries while preserving the visible
    # performance columns above on their native observed endpoints.
    sampled_prices_vol = cast(
        pd.DataFrame,
        _prices_at_freq_with_terminal_support(prices=prices, freq=perf_params.freq_vol),
    )
    ratio_perf_table = compute_performance_table(
        prices=sampled_prices_vol,
        perf_params=perf_params,
    )

    # ── Derive ratio metrics from vol ──
    vol = risk_table[PerfStat.VOL.to_str()]
    perf_table[PerfStat.SHARPE_RF0.to_str()] = (
        ratio_perf_table[PerfStat.PA_RETURN.to_str()] / vol
    )
    perf_table[PerfStat.SHARPE_EXCESS.to_str()] = (
        ratio_perf_table[PerfStat.PA_EXCESS_RETURN.to_str()] / vol
    )
    perf_table[PerfStat.SHARPE_LOG_AN.to_str()] = (
        ratio_perf_table[PerfStat.AN_LOG_RETURN.to_str()] / vol
    )
    perf_table[PerfStat.SHARPE_LOG_EXCESS.to_str()] = (
        ratio_perf_table[PerfStat.AN_LOG_EXCESS_RETURN.to_str()] / vol
    )
    # SHARPE_ARITH / SHARPE_ARITH_EXCESS arrive via risk_table: they are computed in
    # compute_risk_table where numerator and denominator share the simple-return series

    if PerfStat.DOWNSIDE_VOL.to_str() in risk_table.columns:
        # undefined (missing), not infinite, when the downside vol is missing or zero
        downside_vol = risk_table[PerfStat.DOWNSIDE_VOL.to_str()]
        perf_table[PerfStat.SORTINO_RATIO.to_str()] = (
            ratio_perf_table[PerfStat.PA_EXCESS_RETURN.to_str()]
            / downside_vol.where(downside_vol > 0.0)
        )
    if PerfStat.MAX_DD.to_str() in risk_table.columns:
        # Calmar = excess p.a. return / |MAX_DD|. The numerator is the native-endpoint
        # PA_EXCESS_RETURN because its denominator, MAX_DD on freq_drawdown, covers each asset's
        # history up to its final observation rather than the complete freq_vol boundaries.
        # A history that is never under water has MAX_DD = 0 and an undefined (missing) ratio.
        max_dd = risk_table[PerfStat.MAX_DD.to_str()]
        perf_table[PerfStat.CALMAR_RATIO.to_str()] = (
            perf_table[PerfStat.PA_EXCESS_RETURN.to_str()] / -max_dd.where(max_dd < 0.0)
        )

    # ── Merge perf and risk tables, dropping duplicates ──
    # Both tables produce START_DATE / END_DATE; we keep the perf_table version
    # (added first) and drop the duplicates from risk_table to avoid the historical
    # "_y" suffixed columns that polluted downstream output.
    overlap = risk_table.columns.intersection(perf_table.columns)
    risk_table_clean = risk_table.drop(columns=overlap)
    ra_perf_table = pd.concat([perf_table, risk_table_clean], axis=1, sort=False)
    return ra_perf_table


def compute_ra_perf_table_with_benchmark(prices: pd.DataFrame,
                                         benchmark: str = None,
                                         benchmark_price: pd.Series = None,
                                         perf_params: PerfParams = None,
                                         is_log_returns: bool = False,
                                         drop_benchmark: bool = False,
                                         **kwargs
                                         ) -> pd.DataFrame:
    """Compute the risk-adjusted performance table augmented with alpha/beta to a benchmark.

    Extends ``compute_ra_perf_table`` with whole-sample tracking error and a regression
    of each asset's returns on the benchmark.

    Args:
        prices: DataFrame of asset price levels.
        benchmark: Non-empty benchmark column name. Optional if a named ``benchmark_price`` is
            supplied. The resolved name must occur at most once in ``prices``.
        benchmark_price: Stand-alone benchmark price Series. Optional if ``benchmark``
            is in ``prices``. Its name must be a non-empty string when ``benchmark`` is omitted.
            See ``resolve_benchmark_source`` for the three-way branching.
        perf_params: Performance parameter object. If None, it is
            ``PerfParams(freq=pd.infer_freq(prices.index))``, which sets ``freq_reg`` as well as
            ``freq_vol`` to the inferred index frequency: a regular business-day index regresses
            daily returns (``freq_reg='B'``), not the quarterly ``PerfParams()`` default
            ``freq_reg='QE'``; an irregular index falls back to the defaults.
        is_log_returns: If True, compute log returns instead of arithmetic returns
            for the regression.
        drop_benchmark: If True, exclude the benchmark row from the output table.
        **kwargs: Reserved for forward compatibility; currently unused.

    Returns:
        DataFrame indexed by asset with all base RA metrics plus EX_POST_TRE, ALPHA, ALPHA_AN,
        BETA, R2 and ALPHA_PVALUE. TRE is the sample standard deviation of active returns
        annualised from ``freq_reg``, with at least two paired observations. TRE and regression
        use the asset and benchmark's joint sampled support.

    Raises:
        ValueError: If the benchmark source has no non-empty string label, the selected label is
            duplicated in prices, or no usable benchmark source is available.
    """
    # Import at call time because the portfolio package also imports perfstats.
    from qis.portfolio.risk.ex_post_tracking_error import _compute_te_ir_errors

    # Resolve the three input modes (name only / price only / both) into a
    # consistent (prices_with_benchmark, benchmark_name) pair.
    prices, benchmark = resolve_benchmark_source(prices=prices,
                                                 benchmark=benchmark,
                                                 benchmark_price=benchmark_price)

    if perf_params is None:
        perf_params = PerfParams(freq=_infer_freq(prices.index))

    ra_perf_table = compute_ra_perf_table(prices=prices, perf_params=perf_params)

    # ── Run benchmark regression at the configured regression frequency ──
    sampled_prices_reg = _prices_at_freq_with_terminal_support(
        prices=prices,
        freq=perf_params.freq_reg,
    )
    returns = ret.to_returns(
        prices=sampled_prices_reg,
        is_log_returns=is_log_returns,
        ffill_nans=False,
    )

    # use excess returns if rates data is given
    if perf_params.rates_data is not None:
        returns = ret.compute_excess_returns(returns=returns, rates_data=perf_params.rates_data)

    # Estimate OLS alpha/beta per asset against the benchmark column
    alphas, betas, r2, alpha_pvalue = {}, {}, {}, {}
    for column in returns.columns:
        joint_data = returns[[benchmark, column]].dropna()
        if joint_data.empty or len(joint_data.index) < 2:
            alphas[column], betas[column], r2[column], alpha_pvalue[column] = np.nan, np.nan, np.nan, np.nan
        else:
            alphas[column], betas[column], r2[column], alpha_pvalue[column] = ols.estimate_ols_alpha_beta(x=joint_data.iloc[:, 0],
                                                                                                          y=joint_data.iloc[:, 1])

    alpha_an_factor = get_annualization_factor(freq=perf_params.freq_reg)
    finite_returns = returns.where(np.isfinite(returns))
    active_returns = finite_returns.sub(finite_returns[benchmark], axis='index')
    # Omit undersized columns from the reduction and align them back as missing in the table.
    active_returns = active_returns.loc[:, active_returns.count().ge(2)]
    te, _ = _compute_te_ir_errors(active_returns, annualisation_factor=alpha_an_factor)
    ra_perf_table[PerfStat.EX_POST_TRE.to_str()] = te
    ra_perf_table[PerfStat.ALPHA.to_str()] = pd.Series(alphas)
    ra_perf_table[PerfStat.ALPHA_AN.to_str()] = alpha_an_factor * pd.Series(alphas)
    ra_perf_table[PerfStat.BETA.to_str()] = pd.Series(betas)
    ra_perf_table[PerfStat.R2.to_str()] = pd.Series(r2)
    ra_perf_table[PerfStat.ALPHA_PVALUE.to_str()] = pd.Series(alpha_pvalue)

    if drop_benchmark:
        ra_perf_table = ra_perf_table.drop([benchmark], axis=0)
    elif np.isfinite(betas.get(benchmark, np.nan)):
        # the benchmark regressed on itself has alpha 0 and an undefined t-statistic: report a
        # p-value of 1.0, unless the self-regression is itself undefined (a constant benchmark),
        # when the row stays NaN like its alpha, beta and R2
        ra_perf_table.loc[benchmark, PerfStat.ALPHA_PVALUE.to_str()] = 1.0
    return ra_perf_table


# =============================================================================
# DESCRIPTIVE FREQUENCY TABLE
# =============================================================================

def compute_desc_freq_table(df: pd.DataFrame,
                            freq: str = 'YE',
                            agg_func: Callable = np.sum
                            ) -> pd.DataFrame:
    """Aggregate a time series at a given frequency and compute descriptive statistics.

    Useful for producing tables of period-aggregate statistics — e.g. yearly returns
    summaries with mean, stdev, ±1σ quantiles and median.

    Args:
        df: Time series DataFrame to aggregate.
        freq: Pandas resample frequency (default 'YE' = year-end).
        agg_func: Aggregation function applied to each period (default sum).

    Returns:
        DataFrame indexed by original column with descriptive statistic columns:
        AVG, STD, QUANT_M_1STD (16th percentile), MEDIAN, QUANT_P1_STD (84th percentile).
    """
    # Pandas 2.3 warns that a callable ``np.sum`` will stop dispatching to Resampler.sum in
    # Pandas 3.  Keep the documented, historical period-sum semantics explicit across versions.
    if agg_func is np.sum:
        freq_data = df.resample(freq).sum()
    else:
        freq_data = df.resample(freq).agg(agg_func)

    # drop na rows for all
    freq_data = freq_data.dropna(axis=0, how='any')

    data_values = freq_data.to_numpy()
    data_table = pd.DataFrame(index=freq_data.columns)
    data_table[PerfStat.AVG.to_str()] = np.nanmean(data_values, axis=0)
    data_table[PerfStat.STD.to_str()] = np.nanstd(data_values, ddof=1, axis=0)
    data_table[PerfStat.QUANT_M_1STD.to_str()] = np.nanquantile(data_values, q=0.16, axis=0)
    # Bug fix: previously used np.mean which gave the mean, not the median.
    data_table[PerfStat.MEDIAN.to_str()] = np.nanmedian(data_values, axis=0)
    data_table[PerfStat.QUANT_P1_STD.to_str()] = np.nanquantile(data_values, q=0.84, axis=0)

    return data_table


# =============================================================================
# DRAWDOWN COMPUTATIONS
# =============================================================================

def _compute_rolling_drawdowns_in_time_order(
    prices: Union[pd.DataFrame, pd.Series], min_periods: int = 1,
) -> Union[pd.DataFrame, pd.Series]:
    """Calculate the native-grid path with valid dated prices in time order."""
    if not isinstance(prices, (pd.Series, pd.DataFrame)):
        raise ValueError(f"unsuported type {type(prices)}")
    prices = ret._chronological_prices(prices)
    peak = prices.expanding(min_periods=min_periods).max()
    return (prices.divide(peak) - 1.0).ffill()


def compute_rolling_drawdowns(prices: Union[pd.DataFrame, pd.Series],
                              min_periods: int = 1
                              ) -> Union[pd.DataFrame, pd.Series]:
    """Compute the running drawdown series from peak.

    Drawdown at time t is defined as price_t / max(price_0..t) - 1, always ≤ 0.

    Args:
        prices: Price level Series or DataFrame. Unique, non-missing datetime labels are
            evaluated chronologically.
        min_periods: Minimum observations required by the expanding peak. The default
            of 1 means the peak starts from the first valid price; for daily series
            with leading NaNs after reindexing, this means the first valid value
            becomes the initial peak immediately. Increase this if you want the
            drawdown to remain NaN until a longer warm-up window has elapsed.

    Returns:
        Drawdown Series or DataFrame matching the input shape and row order, with values
        in (-1, 0].

    Raises:
        ValueError: If ``prices`` is neither Series nor DataFrame.
    """
    drawdown = _compute_rolling_drawdowns_in_time_order(prices, min_periods)
    return drawdown if drawdown.index.equals(prices.index) else drawdown.reindex(prices.index)


def compute_rolling_drawdown_time_under_water(prices: Union[pd.DataFrame, pd.Series],
                                              sampling_freq: Literal['B', 'D'] = 'D'
                                              ) -> Tuple[Union[pd.DataFrame, pd.Series], Union[pd.DataFrame, pd.Series]]:
    """Compute joint drawdown and time-under-water series.

    The levels are first rebased to ``sampling_freq`` with forward filling. Time under water
    then counts the consecutive grid points, up to and including each date, at which the level
    is below its running peak, resetting to zero at every new high. On 'D' it is the number of
    calendar days since the last day at the running peak: a Friday peak followed by a Monday
    fall counts from Sunday, the last forward-filled day at the peak.

    Args:
        prices: Price level Series or DataFrame. Unique, non-missing datetime labels are
            ordered chronologically before rebasing.
        sampling_freq: 'D' for calendar days, 'B' for business days. Calendar days
            are recommended for most reporting use cases as they reflect investor
            wall-clock recovery time.

    Returns:
        Tuple of (drawdown, time_under_water) of the input type (Series or DataFrame) and
        columns, both on the chronological ``sampling_freq`` grid. A
        business-day input returns more rows on 'D'. Leading missing levels count as zero time
        under water.

    Raises:
        ValueError: If ``prices`` is neither Series nor DataFrame.
    """
    if not isinstance(prices, pd.Series) and not isinstance(prices, pd.DataFrame):
        raise ValueError(f"unsuported type {type(prices)}")
    prices = ret._chronological_prices(prices).asfreq(freq=sampling_freq, method='ffill').ffill()
    # find expanding peak
    peak = prices.expanding(min_periods=1).max()
    drawdown = (prices.divide(peak)-1.0).ffill()  # ffill nans
    if isinstance(prices, pd.DataFrame):
        is_in_dd = pd.DataFrame(np.where(prices < peak, 1.0, np.nan), index=prices.index, columns=prices.columns)
    else:
        is_in_dd = pd.Series(np.where(prices < peak, 1.0, np.nan), index=prices.index, name=prices.name)

    # cumsum until first nan — groups by NaN-separated runs.
    # The apply(axis=0) pattern only works on DataFrames; for Series we apply
    # the groupby directly.
    if isinstance(is_in_dd, pd.DataFrame):
        time_under_water = is_in_dd.apply(lambda x: x.groupby(x.isna().cumsum()).cumsum(), axis=0)
    else:
        time_under_water = is_in_dd.groupby(is_in_dd.isna().cumsum()).cumsum()
    time_under_water = time_under_water.fillna(0.0)
    return drawdown, time_under_water


def compute_max_current_drawdown(prices: Union[pd.DataFrame, pd.Series]
                                 ) -> Tuple[Union[np.ndarray, float], Union[np.ndarray, float]]:
    """Compute the realised maximum drawdown and the current drawdown.

    Args:
        prices: Price level Series or DataFrame. With unique, non-missing datetime labels,
            current drawdown refers to the latest date. Ordinary and nullable floating
            missing values follow the same drawdown semantics.

    Returns:
        Tuple of (max_drawdowns, current_drawdowns). For a DataFrame input, both
        elements are 1-D floating ndarrays indexed by column. For a Series input,
        both elements are scalar floats.
    """
    max_dd_data = _compute_rolling_drawdowns_in_time_order(prices)
    # Normalize pd.NA before NumPy reduction while retaining warning-free all-NaN semantics.
    max_dd_values = max_dd_data.to_numpy(dtype=float, na_value=np.nan)
    if isinstance(prices, pd.DataFrame):
        max_dds = np.fmin.reduce(max_dd_values, axis=0)
        current_dds = max_dd_values[-1, :]
    else:
        # Series case: return scalars (not arrays) to match the actual return shape.
        max_dds = float(np.fmin.reduce(max_dd_values))
        current_dds = float(max_dd_values[-1])
    return max_dds, current_dds


def compute_avg_max_dd(ds: pd.Series,
                       is_max: bool = True,
                       q: float = 0.1
                       ) -> (float, float, float, float):
    """Compute summary statistics of a drawdown (or run-up) series.

    Args:
        ds: Drawdown, time-under-water or run-up Series.
        is_max: If True, keep only the non-negative values (``>= 0``: time under water or
            run-ups); if False, only the non-positive values (``<= 0``: drawdowns). Zeros are
            kept in both cases, and missing values are ignored. The default True suits time
            under water; applied to a drawdown series it keeps only the zeros at the peaks and
            returns ``(0, 0, 0, last)``, so pass ``is_max=False`` for drawdowns.
        q: Quantile for the tail statistic (default 0.1 = 10th/90th percentile).

    Returns:
        Tuple of (avg, quantile, extreme, last) over the kept values, except ``last``, which is
        the final value of ``ds`` unfiltered. For ``is_max=True`` quantile is the upper (1-q)
        quantile and extreme is the max; for ``is_max=False`` quantile is the lower q quantile
        and extreme is the min. Quantiles use NumPy's linear interpolation.
    """
    if is_max:
        nan_data = np.where(ds.to_numpy() >= 0, ds.to_numpy(), np.nan)
    else:
        nan_data = np.where(ds.to_numpy() <= 0, ds.to_numpy(), np.nan)

    avg = np.nanmean(nan_data)
    if is_max:
        quant = np.nanquantile(nan_data, 1.0 - q)
        nmax = np.nanmax(nan_data)
    else:
        quant = np.nanquantile(nan_data, q)
        nmax = np.nanmin(nan_data)

    last = ds.iloc[-1]

    return avg, quant, nmax, last


def compute_drawdowns_stats_table(price: pd.Series,
                                  max_num: Optional[int] = None,
                                  freq: Optional[str] = 'D'  # need to rebase to calendar days
                                  ) -> pd.DataFrame:
    """Compute a sorted table of drawdown episodes and their statistics.

    The series is first rebased to ``freq`` with forward filling (kept on its own grid for
    ``freq=None``). An episode is a maximal run of consecutive grid points below the running
    peak. Its ``start`` is the *first* grid point of the plateau at the peak level immediately
    before the fall, that is the date the peak was first reached, not the last date at the
    peak. Its ``trough`` is the earliest deepest point of the run, and its ``end`` is the first
    point back at or above the peak, or the final grid point for an episode still under water
    (``is_recovered=False``, and its durations are right-censored lower bounds). Episodes are
    sorted by maximum drawdown depth, then by start date to resolve equal depths.

    Durations are measured from ``start``, so on the calendar-day grid a Friday peak followed
    by a Monday fall starts on Friday, while ``compute_rolling_drawdown_time_under_water``
    counts time under water from Sunday, the last forward-filled day at the peak; ``days_dd``
    exceeds the time under water by that plateau and, for a recovered episode, by the recovery
    day.

    Args:
        price: Price level Series. Unique, non-missing datetime labels are ordered
            chronologically before detecting episodes or rebasing to ``freq``.
        max_num: Maximum number of drawdown episodes to return (worst N).
        freq: Frequency to rebase to before block detection. Any non-None frequency gives
            durations in calendar days between grid dates (``freq='B'`` also gives calendar
            days); the default 'D' makes them wall-clock days on a daily grid. Pass None to
            count durations in observations of the original grid.

    Returns:
        DataFrame sorted by max_dd ascending, with columns:
        start, trough, end, max_dd, days_dd, days_to_trough, days_recovery,
        peak, bottom, recovery, is_recovered.
    """
    columns = ['start', 'trough', 'end', 'max_dd', 'days_dd', 'days_to_trough',
               'days_recovery', 'peak', 'bottom', 'recovery', 'is_recovered']
    sampled_price = ret._chronological_prices(price)
    if freq is not None:
        sampled_price = sampled_price.asfreq(freq, method='ffill')
    sampled_price = sampled_price.ffill()
    drawdown = compute_rolling_drawdowns(prices=sampled_price)
    underwater_positions = np.flatnonzero(drawdown.lt(0.0).to_numpy())
    if underwater_positions.size == 0:
        return pd.DataFrame(columns=columns)

    def get_duration(start_position: int, end_position: int) -> float:
        """Return observation periods for native data and elapsed days after rebasing."""
        if freq is None:
            return float(end_position - start_position)
        elapsed = sampled_price.index[end_position] - sampled_price.index[start_position]
        return float(elapsed / pd.Timedelta(days=1))

    split_points = np.flatnonzero(np.diff(underwater_positions) > 1) + 1
    episodes = np.split(underwater_positions, split_points)
    outputs = []
    for episode in episodes:
        first_underwater = int(episode[0])
        prior_peaks = np.flatnonzero(drawdown.iloc[:first_underwater].eq(0.0).to_numpy())
        if prior_peaks.size == 0:
            continue
        peak_position = int(prior_peaks[-1])
        peak_value = sampled_price.iloc[peak_position]
        while (peak_position > 0
               and sampled_price.iloc[peak_position - 1] == peak_value
               and drawdown.iloc[peak_position - 1] == 0.0):
            peak_position -= 1
        last_underwater = int(episode[-1])
        recovery_position = last_underwater + 1
        is_recovered = recovery_position < len(drawdown) and bool(
            drawdown.iloc[recovery_position] >= 0.0
        )
        end_position = recovery_position if is_recovered else last_underwater
        trough_position = int(episode[np.argmin(drawdown.iloc[episode].to_numpy())])
        outputs.append(dict(start=sampled_price.index[peak_position],
                            trough=sampled_price.index[trough_position],
                            end=sampled_price.index[end_position],
                            max_dd=drawdown.iloc[trough_position],
                            days_dd=get_duration(peak_position, end_position),
                            days_to_trough=get_duration(peak_position, trough_position),
                            days_recovery=get_duration(trough_position, end_position),
                            peak=sampled_price.iloc[peak_position],
                            bottom=sampled_price.iloc[trough_position],
                            recovery=sampled_price.iloc[end_position],
                            is_recovered=is_recovered))

    df = pd.DataFrame(outputs, columns=columns)
    df = df.sort_values(by=['max_dd', 'start'], kind='mergesort').reset_index(drop=True)
    if max_num is not None:
        df = df.iloc[:max_num, :]
    return df

def compute_sharpe_arithmetic(returns: Union[pd.Series, pd.DataFrame],
                              af: Optional[float] = None,
                              ddof: int = 1
                              ) -> Union[float, pd.Series]:
    """
    canonical arithmetic Sharpe ratio, SR = sqrt(af) * E[r] / sqrt(Var[r]), of the returns given.

    The Sharpe (1994) plug-in estimator (docs/performance_analytics_and_sharpe.md). Pass simple
    excess returns for an excess Sharpe ratio; no cash is deducted here. The risk table computes
    ``SHARPE_ARITH`` with the same formula inline and does not call this helper.

    Args:
        returns: periodic returns, one column per asset
        af: annualisation factor; None infers it from the return index
        ddof: delta degrees of freedom of the standard deviation

    Returns:
        the annualised ratio, a float for a Series and a Series for a DataFrame
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        raise ValueError(f"returns must be pd.Series or pd.DataFrame, got {type(returns)!r}")
    if af is None:
        af = infer_annualisation_factor_from_df(
            data=returns.to_frame() if isinstance(returns, pd.Series) else returns
        )
    return np.sqrt(af) * returns.mean() / returns.std(ddof=ddof)
