"""
the return conventions of the stack: prices to returns, returns to nav, and back.

Everything downstream - performance statistics, factsheets, backtest attribution - reads its
numbers through this module, so a convention set here is a convention everywhere.

The conversion is stated, never implied. ``to_returns`` takes ``is_log_returns`` or the fuller
``return_type``, and the two are not a rescaling of each other:

    RELATIVE   r = S1 / S0 - 1     additive across assets within a period
    LOG        r = ln(S1 / S0)     additive across periods for one asset

``returns_to_nav`` and ``log_returns_to_nav`` invert them on the matching convention; passing
log returns to the arithmetic inverse compounds the wrong quantity and raises nothing. Prices
are resampled by ``prices_at_freq`` before differencing, so ``freq`` selects the return
frequency rather than resampling returns after the fact. Ratio and log returns require finite
positive levels at both endpoints; difference and level modes also accept finite signed values.

Annualisation is geometric and driven by elapsed calendar time, not by observation count:
``compute_pa_return`` raises the total return to 1/num_years, where num_years counts calendar
days over 365.25. Samples shorter than a year are returned untouched unless
``annualize_less_1y`` asks for linear scaling, which is the safer default for a young track
record. Volatility is annualised by the periods-per-year implied by the index frequency,
inferred in ``qis/utils/annualisation.py`` rather than assumed here.

Main entry points: ``to_returns``, ``returns_to_nav``, ``compute_total_return``,
``compute_pa_return``, ``compute_sampled_vols``, and ``compute_excess_returns``, which subtracts
the cash accrued at an annualised ``rates_data`` series: the period (t-1, t] is charged the rate
known at the return date t-1, one period of the return grid whatever the calendar of the rate
series, times ACT/365 days, and the first return date accrues nothing. The backtester's cash leg
uses the same convention, and so do the financing Series of ``lever_returns`` and
``delever_returns``, which charge the rate known at t-1 per period without a day count. Leverage and
fee arithmetic - ``lever_returns``, ``delever_returns``, ``compute_net_navs_ex_perf_man_fees`` -
is here because it is a return transform; ratio
statistics such as Sharpe are assembled in ``qis/perfstats/perf_stats.py``.
"""
# packages
import difflib
import warnings
from datetime import date, timedelta
from math import isfinite
from numbers import Integral, Real
import numpy as np
import pandas as pd
from typing import Union, Dict, Optional, Tuple, cast

# qis
import qis.utils.dates as da
import qis.utils.df_freq as dff
import qis.utils.np_ops as npo
import qis.utils.df_ops as dfo
from qis.utils.df_ops import df_price_ffill_between_nans
from qis.utils.df_groups import get_group_dict
from qis.perfstats.config import PerfStat, ReturnTypes, PerfParams
from qis.utils.annualisation import infer_annualisation_factor_from_df, CALENDAR_DAYS_PER_YEAR_SHARPE


def _chronological_prices(
    prices: Union[pd.DataFrame, pd.Series],
) -> Union[pd.DataFrame, pd.Series]:
    """Order a valid uniquely dated price history chronologically.

    Args:
        prices: Price time series

    Returns:
        Chronologically ordered prices, or the original object when no ordering is needed or the
        date axis contains duplicates or missing labels.
    """
    index = prices.index
    if (
        isinstance(index, pd.DatetimeIndex)
        and index.is_unique
        and not index.hasnans
        and not index.is_monotonic_increasing
    ):
        return prices.sort_index()
    return prices


def compute_num_days(prices: Union[pd.DataFrame, pd.Series]) -> int:
    """Compute number of calendar days in price series.

    Args:
        prices: Price time series. Valid uniquely dated histories are interpreted chronologically

    Returns:
        Number of days between first and last price

    Raises:
        ValueError: If endpoint labels remain in reverse order after valid date normalization
    """
    prices = _chronological_prices(prices=prices)
    if prices.index[0] > prices.index[-1]:
        raise ValueError(f"inconsistent dates t0={prices.index[0]} t1={prices.index[-1]}")
    return np.maximum((prices.index[-1] - prices.index[0]).days, 1)


def compute_num_years(prices: Union[pd.DataFrame, pd.Series],
                      days_per_year: float = CALENDAR_DAYS_PER_YEAR_SHARPE
                      ) -> float:
    """Compute number of years in price series.

    Args:
        prices: Price time series. Valid uniquely dated histories are interpreted chronologically
        days_per_year: Calendar days per year (default: 365.25)

    Returns:
        Number of years as float
    """
    return compute_num_days(prices=prices) / days_per_year


def _warn_unused_keywords(function_name: str,
                          keywords: Dict[str, object],
                          known: Tuple[str, ...]
                          ) -> None:
    """Warn that keyword arguments were passed to a function that ignores them.

    Args:
        function_name: Name of the public function reported in the message
        keywords: The unused keyword arguments
        known: The function's documented argument names, used to suggest a correction
    """
    descriptions = []
    for name in keywords:
        close = difflib.get_close_matches(name, known, n=1)
        descriptions.append(f"'{name}' (did you mean '{close[0]}'?)" if close else f"'{name}'")
    warnings.warn(f"{function_name}() ignores the unknown keyword argument(s) "
                  f"{', '.join(descriptions)}", UserWarning, stacklevel=3)


def _return_calculation_prices(prices: Union[pd.Series, pd.DataFrame],
                               logarithmic: bool = False
                               ) -> Union[pd.Series, pd.DataFrame]:
    """Promote integer operands without changing neighboring floating-point storage.

    Args:
        prices: Owned working prices after endpoint masking. DataFrame columns may be replaced
            in place; this must not be called with caller-owned prices.
        logarithmic: Use double precision instead of NumPy's narrow-integer log dispatch.

    Returns:
        Calculation operands with integer storage widened where needed and safely representable.
        Sparse operands retain sparse storage.
    """
    if isinstance(prices, pd.DataFrame):
        # Labels need not be unique, and adjacent columns can require different promotions.
        for position, dtype in enumerate(prices.dtypes):
            if pd.api.types.is_integer_dtype(dtype):
                column = prices.iloc[:, position]
                converted = _return_calculation_prices(column, logarithmic=logarithmic)
                if converted is not column:
                    prices.isetitem(position, converted)
        return prices

    dtype = prices.dtype
    if not pd.api.types.is_integer_dtype(dtype):
        return prices
    if isinstance(dtype, pd.SparseDtype):
        # Sparse shift already widens differences. Logs need wider stored values without
        # densifying the series or reinterpreting its fill value.
        if logarithmic:
            return prices.astype(pd.SparseDtype(np.float64, dtype.fill_value))
        return prices
    nullable = pd.api.types.is_extension_array_dtype(dtype)
    if logarithmic:
        return prices.astype('Float64' if nullable else np.float64)
    # Casting wide signed levels to float first would erase exact deltas above 2**53.
    # Narrow integers fit signed64, as do unsigned64 levels wholly inside its capacity.
    # Leave other wide inputs to native arithmetic rather than choose a new overflow policy.
    if dtype.itemsize < 8 or (dtype.kind == 'u' and prices.le(2**63 - 1).all()):
        return prices.astype('Int64' if nullable else np.int64)
    return prices


def to_returns(prices: Union[pd.Series, pd.DataFrame],
               is_log_returns: bool = False,
               return_type: ReturnTypes = ReturnTypes.RELATIVE,
               freq: Optional[str] = None,
               include_start_date: bool = False,
               include_end_date: bool = False,
               ffill_nans: bool = True,
               drop_first: bool = False,
               is_first_zero: bool = False,
               max_price_age: str | timedelta | pd.Series | None = None,
               delisting_date: str | date | pd.Series | None = None,
               **kwargs
               ) -> Union[pd.Series, pd.DataFrame]:
    """Convert prices to returns with specified methodology.

    Args:
        prices: Numeric price time series. Pandas nullable floating values are supported
        is_log_returns: If True, compute log returns (overrides return_type)
        return_type: Type of return calculation. LOG and RELATIVE require finite positive
            endpoints; DIFFERENCE, LEVEL, and LEVEL0 accept finite signed levels
        freq: Resampling frequency (e.g., 'D', 'W', 'M')
        include_start_date: Include period start date when resampling
        include_end_date: Include period end date when resampling
        ffill_nans: Forward-fill NaN prices before computing returns. With ``freq`` set, the
            fill applies when prices are resampled onto the ``freq`` grid; input whose inferred
            frequency already equals ``freq`` is returned by ``prices_at_freq`` with its missing
            values kept, so a missing observation there leaves both adjacent returns missing
        drop_first: Drop first return observation
        is_first_zero: Set first non-NaN return to zero
        max_price_age: Inclusive elapsed-time limit from the original asset quote at each
            endpoint, e.g. '7D', a Timedelta or a Series by asset. None leaves age unrestricted.
        delisting_date: Final valuation date or a Series by asset (NaT for ongoing assets).
            Only an actual quote is accepted on that date. Later prices are masked.
        **kwargs: Accepted so that callers forwarding a shared keyword dictionary do not fail.
            They are not used, and any keyword passed here raises a ``UserWarning`` that names
            it, with the closest documented argument when there is one

    Returns:
        Return time series matching the input's pandas shape and labels. LOG and RELATIVE are
        missing unless both endpoints are finite and positive. DIFFERENCE is missing unless both
        signed endpoints are finite; LEVEL and LEVEL0 are missing unless their returned level is
        finite. Nullable floating inputs retain a nullable output dtype. Integer LOG operands use
        double precision; DIFFERENCE widens narrower integers and unsigned levels within signed
        64-bit capacity. Other wide integer differences retain native arithmetic
    """
    if kwargs:
        # An ignored keyword would otherwise go unnoticed: is_log_return=True returns simple
        # returns. Warn rather than raise so pass-through callers keep working.
        _warn_unused_keywords(function_name='to_returns', keywords=kwargs,
                              known=('prices', 'is_log_returns', 'return_type', 'freq',
                                     'include_start_date', 'include_end_date', 'ffill_nans',
                                     'drop_first', 'is_first_zero', 'max_price_age',
                                     'delisting_date'))

    # Resample prices to specified frequency
    prices = prices_at_freq(prices=prices, freq=freq,
                            include_start_date=include_start_date,
                            include_end_date=include_end_date,
                            ffill_nans=ffill_nans, max_price_age=max_price_age,
                            delisting_date=delisting_date)

    # Validate the endpoints consumed by each convention, and neutralize invalid inputs before
    # arithmetic so masked observations cannot leak divide or log warnings.
    finite_prices: Union[pd.Series, pd.DataFrame] = prices.notna() & prices.abs().lt(np.inf)
    if return_type == ReturnTypes.LOG or is_log_returns:
        # Log returns require positive levels at both endpoints of the period.
        valid_prices: Union[pd.Series, pd.DataFrame] = finite_prices & prices.gt(0.0)
        calculation_prices: Union[pd.Series, pd.DataFrame] = prices.where(valid_prices, other=1.0)
        calculation_prices = _return_calculation_prices(calculation_prices, logarithmic=True)
        log_prices = cast(Union[pd.Series, pd.DataFrame], np.log(calculation_prices))
        returns = log_prices.diff(1)
        valid_returns = valid_prices & valid_prices.shift(1, fill_value=False)
    elif return_type == ReturnTypes.RELATIVE:
        # Ratio returns share the log convention's positive two-endpoint domain.
        valid_prices = finite_prices & prices.gt(0.0)
        calculation_prices = prices.where(valid_prices, other=1.0)
        returns = calculation_prices.div(calculation_prices.shift(1)).sub(1.0)
        valid_returns = valid_prices & valid_prices.shift(1, fill_value=False)
    elif return_type == ReturnTypes.DIFFERENCE:
        # Signed rates and spreads may cross zero, so differences require only finite endpoints.
        calculation_prices = prices.where(finite_prices, other=0.0)
        calculation_prices = _return_calculation_prices(calculation_prices)
        returns = calculation_prices - calculation_prices.shift(1)
        valid_returns = finite_prices & finite_prices.shift(1, fill_value=False)
    elif return_type == ReturnTypes.LEVEL:
        # LEVEL reports the current observation and therefore validates only that returned value.
        returns = prices
        valid_returns = finite_prices
    elif return_type == ReturnTypes.LEVEL0:
        # LEVEL0 reports the predecessor, so its validity mask shifts with the returned value.
        returns = prices.shift(1)
        valid_returns = finite_prices.shift(1, fill_value=False)
    else:
        raise NotImplementedError(f"{return_type}")

    # Remove neutral calculation values after applying the selected convention's endpoint rule.
    returns = returns.where(valid_returns, other=np.nan)

    # Handle first observation
    if is_first_zero:
        returns = to_zero_first_nonnan_returns(returns=returns, init_period=0)
    elif drop_first:
        if isinstance(returns, pd.DataFrame):
            returns = returns.iloc[1:, :]
        else:
            returns = returns.iloc[1:]

    return returns


def to_factor_returns(prices: pd.DataFrame,
                      return_types: Optional[Dict[str, ReturnTypes]] = None,
                      **kwargs) -> pd.DataFrame:
    """Transform each factor in its declared units using the standard return kernel.

    Args:
        prices: Ordered date-by-factor levels, including raw observed indices.
        return_types: Exact factor mapping to LOG or DIFFERENCE. None means all LOG.
        **kwargs: Sampling and missing-data options forwarded to to_returns. A true
            is_log_returns override is rejected; the per-factor mapping is authoritative.

    Returns:
        Date-by-factor changes in original column order. No FX or funding adjustment.

    Raises:
        ValueError: If labels/types disagree or a legacy Boolean overrides the mapping.
    """
    if kwargs.pop('is_log_returns', False):
        raise ValueError('is_log_returns cannot override per-factor return types')
    if prices.columns.has_duplicates or prices.empty:
        raise ValueError('Factor levels require nonempty unique columns')
    types = ({name: ReturnTypes.LOG for name in prices} if return_types is None
             else dict(return_types))
    if set(types) != set(prices):
        raise ValueError('return_types must contain exactly the factor columns')
    if any(value not in (ReturnTypes.LOG, ReturnTypes.DIFFERENCE) for value in types.values()):
        raise ValueError('Factor changes support ReturnTypes.LOG and DIFFERENCE')
    return pd.concat([
        to_returns(prices[name], return_type=types[name], is_log_returns=False, **kwargs)
        for name in prices], axis=1, sort=True).reindex(columns=prices.columns)


def compute_asset_returns_dict(prices: pd.DataFrame,
                               returns_freqs: Union[str, pd.Series],
                               drop_first: bool = False,
                               is_first_zero: bool = True,
                               is_log_returns: bool = False,
                               ffill_nans: bool = True,
                               max_price_age: str | timedelta | pd.Series | None = None,
                               delisting_date: str | date | pd.Series | None = None
                               ) -> Dict[str, pd.DataFrame]:
    """Compute returns for assets grouped by frequency.

    Args:
        prices: Price DataFrame with asset columns
        returns_freqs: Series mapping asset tickers to return frequencies
        drop_first: Drop first return observation
        is_first_zero: Set first non-NaN return to zero
        is_log_returns: Use log returns
        ffill_nans: Forward-fill prices when resampling to a different frequency. False keeps
            missing sampled prices; input already on the requested grid keeps its missing
            observations regardless of this option, as in to_returns
        max_price_age: Source quote age limit, scalar or indexed by asset, independent of
            the return frequencies. None leaves age unrestricted.
        delisting_date: Last eligible valuation date, scalar or indexed by asset.

    Returns:
        Dictionary with frequency keys and return DataFrames as values
    """
    if isinstance(returns_freqs, str):
        group_freqs = {returns_freqs: prices.columns.to_list()}
    elif isinstance(returns_freqs, pd.Series):
        group_freqs = get_group_dict(group_data=returns_freqs)
    else:
        raise NotImplementedError(f"returns_freqs={returns_freqs} with type {type(returns_freqs)}")

    asset_returns_dict = {}
    for freq, asset_tickers in group_freqs.items():
        asset_returns_dict[freq] = to_returns(prices=prices[asset_tickers],
                                              is_log_returns=is_log_returns,
                                              is_first_zero=is_first_zero,
                                              ffill_nans=ffill_nans,
                                              max_price_age=max_price_age,
                                              delisting_date=delisting_date,
                                              drop_first=drop_first,
                                              freq=freq)
    return asset_returns_dict


def to_total_returns(prices: Union[pd.Series, pd.DataFrame]) -> pd.Series:
    """Compute total returns over entire price history.

    Args:
        prices: Price time series. Valid uniquely dated histories are interpreted chronologically

    Returns:
        Series of total returns indexed by DataFrame columns or the input Series name
        (0 when unnamed). A Series input also retains its name on the result.
    """
    total_returns = compute_total_return(prices=prices)
    if isinstance(prices, pd.DataFrame):
        total_returns = pd.Series(total_returns, index=prices.columns)
    elif isinstance(prices, pd.Series):
        total_returns = pd.Series(total_returns, index=prices.to_frame().columns, name=prices.name)
    else:
        raise NotImplementedError(f"{type(prices)}")

    return total_returns


def compute_total_return(prices: Union[pd.DataFrame, pd.Series]) -> Union[np.ndarray, float]:
    """Compute total return from first to last price.

    Args:
        prices: Numeric price time series. Valid uniquely dated histories are interpreted
            chronologically, and pandas nullable floating values are supported

    Returns:
        Array of total returns for DataFrame, float for Series, using each history's first and
        last finite prices
    """
    prices = _chronological_prices(prices=prices)
    # Convert extension scalars locally so endpoint checks receive np.nan rather than pd.NA.
    prices = prices.astype(float)
    if len(prices.index) == 1:
        if isinstance(prices, pd.DataFrame):
            return np.full(len(prices.columns), fill_value=np.nan)
        elif isinstance(prices, pd.Series):
            return np.nan
        else:
            raise TypeError(f"unsuported type={type(prices)}")

    # Get initial prices, handling NaN at start
    if isinstance(prices, pd.DataFrame):
        price_0 = prices.iloc[0, :].to_numpy()
        if np.any(np.isnan(price_0)):
            price_0 = dfo.get_first_nonnan_values(df=prices)
            warnings.warn(f"detected nan price for prices = {prices.iloc[0, np.isnan(price_0)]},"
                          f" using first non nan price = {price_0} for {prices.columns}")
        # Symmetric: handle NaN at the END too. Common case: a fund that
        # terminated mid-dataset, or an ETF that delisted, leaving trailing
        # NaN. Without this fix, total return is NaN even though the data
        # to compute it is right there in the series.
        price_end = prices.iloc[-1, :].to_numpy()
        if np.any(np.isnan(price_end)):
            price_end = dfo.get_last_nonnan_values(df=prices)
            warnings.warn(f"detected nan price for prices = {prices.iloc[-1, np.isnan(price_end)]},"
                          f" using last non nan price = {price_end} for {prices.columns}")

    elif isinstance(prices, pd.Series):
        price_0 = prices.iloc[0]
        if np.isnan(price_0):
            price_0 = dfo.get_first_nonnan_values(df=prices)
            warnings.warn(f"detected nan price for prices at date = {prices.index[0]},"
                          f" using first non nan price = {price_0} for {prices.name}")
        # Same symmetric fix for the Series branch.
        price_end = prices.iloc[-1]
        if np.isnan(price_end):
            price_end = dfo.get_last_nonnan_values(df=prices)
            warnings.warn(f"detected nan price for prices at date = {prices.index[-1]},"
                          f" using last non nan price = {price_end} for {prices.name}")
    else:
        raise TypeError(f"unsuported type={type(prices)}")

    num_years = compute_num_years(prices=prices)
    if num_years > 0.0:
        total_return = price_end / price_0 - 1.0
    else:
        warnings.warn(f"total return has inconsistent dates t0={prices.index[0]} and t1={prices.index[-1]}")
        total_return = np.full(len(prices.columns), fill_value=np.nan) if isinstance(prices, pd.DataFrame) else np.nan
    return total_return


def compute_pa_return(prices: Union[pd.DataFrame, pd.Series],
                      annualize_less_1y: bool = False
                      ) -> Union[np.ndarray, float]:
    """Compute annualized (per annum) return with geometric compounding.

    Each column's window runs from the first calendar date through its last observed
    price. Trailing missing marks add no time. Repeated observed prices do.

    Args:
        prices: Price time series. Valid uniquely dated histories are interpreted chronologically
        annualize_less_1y: If True, annualize periods <1 year linearly;
                          if False, return total return without annualization

    Returns:
        Array of annualized returns for DataFrame, float for Series
    """
    prices = _chronological_prices(prices)
    # Keep the vectorized path when every asset has a mark on the final date.
    if not prices.empty:
        if isinstance(prices, pd.DataFrame) and prices.iloc[-1].isna().any():
            return np.array([
                compute_pa_return(series, annualize_less_1y=annualize_less_1y)
                for _, series in prices.items()
            ], dtype=float)
        if isinstance(prices, pd.Series) and pd.isna(prices.iloc[-1]):
            observed = np.flatnonzero(prices.notna().to_numpy())
            if observed.size < 2:
                return np.nan
            prices = prices.iloc[:observed[-1] + 1]

    return _compute_pa_return_on_grid(prices, annualize_less_1y=annualize_less_1y)


def _compute_pa_return_on_grid(prices: Union[pd.DataFrame, pd.Series],
                               annualize_less_1y: bool = False
                               ) -> Union[np.ndarray, float]:
    """Annualize over the full supplied calendar, shared across all columns."""
    total_return = compute_total_return(prices=prices)
    num_years = compute_num_years(prices=prices)

    if num_years > 0.0:
        ratio = total_return + 1.0
        ratio = np.where(np.greater(ratio, 0.0), ratio, np.nan)
        if num_years > 1.0:
            # Geometric compounding for periods >1 year
            # NumPy 2.x: explicit out= so non-finite positions are deterministic nan.
            compounded_return_pa = np.power(
                ratio, 1.0 / num_years,
                out=np.full_like(ratio, np.nan, dtype=float),
                where=np.isfinite(ratio),
            ) - 1
        else:
            if annualize_less_1y:
                # Linear annualization for periods <1 year
                compounded_return_pa = total_return / num_years
            else:
                # Use total return without annualization
                compounded_return_pa = ratio - 1.0
    else:
        n = len(prices.columns) if isinstance(prices, pd.DataFrame) else 1
        # Note: np.zeros_like(n) where n is an int returns a 0-d scalar 0,
        # not a vector of zeros — that was the previous bug. Use np.zeros(n)
        # so DataFrame callers get a column-aligned vector back.
        compounded_return_pa = np.zeros(n)

    return compounded_return_pa


def compute_returns_dict(prices: Union[pd.DataFrame, pd.Series],
                         perf_params: PerfParams = None,
                         annualize_less_1y: bool = False
                         ) -> Dict[str, np.ndarray]:
    """Compute comprehensive dictionary of return metrics.

    Args:
        prices: Price time series. Valid uniquely dated histories are interpreted chronologically
        perf_params: Performance parameters including risk-free rates
        annualize_less_1y: Annualize returns for periods <1 year

    Returns:
        Dictionary with keys for total return, PA return, excess returns,
        log returns, dates, and price levels
    """
    if not isinstance(prices, pd.Series) and not isinstance(prices, pd.DataFrame):
        raise ValueError(f"not supperted type={type(prices)}")

    # Handle empty or all-NaN prices
    if prices.empty:
        warnings.warn(f"in compute_returns_dict(): {prices} is all nans", stacklevel=2)
        if isinstance(prices, pd.Series):
            n = 1
        else:
            n = len(prices.columns)
        if n == 1:
            return_dict = {PerfStat.TOTAL_RETURN.to_str(): np.nan,
                           PerfStat.PA_RETURN.to_str(): np.nan,
                           PerfStat.AN_LOG_RETURN.to_str(): np.nan,
                           PerfStat.AN_LOG_EXCESS_RETURN.to_str(): np.nan,
                           PerfStat.NUM_YEARS.to_str(): np.nan}
        else:
            return_dict = {PerfStat.TOTAL_RETURN.to_str(): np.full(n, fill_value=np.nan),
                           PerfStat.PA_RETURN.to_str(): np.full(n, fill_value=np.nan),
                           PerfStat.AN_LOG_RETURN.to_str(): np.full(n, fill_value=np.nan),
                           PerfStat.AN_LOG_EXCESS_RETURN.to_str(): np.full(n, fill_value=np.nan),
                           PerfStat.NUM_YEARS.to_str(): np.full(n, fill_value=np.nan)}
        return return_dict

    prices = _chronological_prices(prices=prices)

    if perf_params is None:
        perf_params = PerfParams()

    # Compute core return metrics
    compounded_return_pa = compute_pa_return(prices=prices, annualize_less_1y=annualize_less_1y)
    total_return = compute_total_return(prices=prices)
    num_years = compute_num_years(prices=prices)
    num_days = compute_num_days(prices=prices)

    # Compute excess returns if risk-free rates provided
    if perf_params.rates_data is not None:
        excess_return_pa = compute_pa_excess_compounded_returns(returns=to_returns(prices,
                                                                        return_type=ReturnTypes.RELATIVE,
                                                                        is_first_zero=True),
                                                     rates_data=perf_params.rates_data,
                                                     first_date=prices.index[0],
                                                     annualize_less_1y=annualize_less_1y)
    else:
        excess_return_pa = compounded_return_pa

    # Extract start and end values

    if isinstance(prices, pd.DataFrame):
        start_value = prices.iloc[0, :].to_numpy()
        end_value = prices.iloc[-1, :].to_numpy()
    else:
        start_value = prices.iloc[0]
        end_value = prices.iloc[-1]

    # NumPy 2.x: use helper lambdas with explicit out= to avoid uninitialized memory on masked positions.
    def _safe_log1p(x):
        x_arr = np.asarray(x, dtype=float)
        return np.log(
            1.0 + x_arr,
            out=np.full_like(x_arr, np.nan, dtype=float),
            where=np.greater(x_arr, -1.0),
        )

    # Build return dictionary
    return_dict = {PerfStat.TOTAL_RETURN.to_str(): total_return,
                   PerfStat.PA_RETURN.to_str(): compounded_return_pa,
                   PerfStat.PA_EXCESS_RETURN.to_str(): excess_return_pa,
                   PerfStat.AN_LOG_RETURN.to_str(): _safe_log1p(compounded_return_pa),
                   PerfStat.AN_LOG_EXCESS_RETURN.to_str(): _safe_log1p(excess_return_pa),
                   PerfStat.NAV1.to_str(): (1.0+total_return),
                   PerfStat.NUM_YEARS.to_str(): num_years,
                   PerfStat.START_DATE.to_str(): prices.index[0],
                   PerfStat.END_DATE.to_str(): prices.index[-1],
                   PerfStat.START_PRICE.to_str(): start_value,
                   PerfStat.END_PRICE.to_str(): end_value}

    return return_dict


def compute_excess_return_navs(prices: Union[pd.Series, pd.DataFrame],
                               rates_data: pd.Series,
                               first_date: pd.Timestamp = None
                               ) -> Union[pd.Series, pd.DataFrame]:
    """Compute NAVs for excess returns over risk-free rate.

    Args:
        prices: Price time series
        rates_data: Risk-free rate time series (annualized)
        first_date: Start date for NAV (default: first price date)

    Returns:
        Excess return NAV time series
    """
    returns = to_returns(prices=prices, is_first_zero=True)
    excess_returns = compute_excess_returns(returns=returns, rates_data=rates_data)
    navs = returns_to_nav(returns=excess_returns, first_date=first_date)
    return navs


def compute_excess_returns(returns: Union[pd.Series, pd.DataFrame],
                           rates_data: pd.Series
                           ) -> Union[pd.Series, pd.DataFrame]:
    """Subtract the cash return accrued over each return period.

    The cash return of the period ``(t-1, t]`` is the annual rate known at the return date
    ``t-1``, the latest ``rates_data`` quote dated on or before it, times the ACT/365 fraction
    ``(d_t - d_{t-1}) / 365``. The lag is one period of the return grid whatever the calendar of
    the rate series, and the first return date accrues no cash.

    Args:
        returns: Simple return time series on a ``DatetimeIndex``
        rates_data: Annual cash rate on its own calendar, in decimals

    Returns:
        Excess returns on the return index. A period that starts before the first rate quote
        has a missing excess return
    """
    # The rate applying over (t-1, t] is the one known at t-1 on the return grid; the
    # contemporaneous quote at t would be a look-ahead. The backtester's cash leg uses the
    # same convention through the same helper.
    rates_dt = dfo.multiply_df_by_dt(df=rates_data, dates=returns.index, lag=1)
    returns0 = returns.copy()
    if isinstance(returns, pd.Series):
        returns0 = returns0.to_frame(name=returns.name)
    excess_returns = returns0.subtract(rates_dt.to_numpy(), axis=0)
    if isinstance(returns, pd.Series):
        excess_returns = excess_returns.iloc[:, 0]
    return excess_returns


def compute_pa_excess_compounded_returns(returns: Union[pd.Series, pd.DataFrame],
                                         rates_data: pd.Series,
                                         first_date: pd.Timestamp = None,
                                         annualize_less_1y: bool = False
                                         ) -> Union[np.ndarray, float]:
    """Compute annualized excess returns with geometric compounding.

    The excess NAV starts at one on the last date before the first period with a known excess
    return, normally the first return date. Elapsed years run from that date through the last
    known excess return in each column. When ``rates_data`` starts after the first return date, the
    periods before its first quote have no excess return; they are excluded from both the
    compounding and the elapsed years, with a warning, rather than counted as flat.

    Args:
        returns: Simple return time series; each column is treated on its own history
        rates_data: Risk-free rate time series (annualized)
        first_date: Inclusive date through which observed excess returns are set to zero
        annualize_less_1y: Annualize periods <1 year

    Returns:
        Array of annualized excess returns for DataFrame input, float for Series input. A
        column without any known excess return after its first date is missing
    """
    excess_returns = compute_excess_returns(returns=returns, rates_data=rates_data)
    if isinstance(excess_returns, pd.Series):
        return _compute_pa_excess_from_known_rates(excess_returns=excess_returns,
                                                   returns=returns,
                                                   first_date=first_date,
                                                   annualize_less_1y=annualize_less_1y)
    return np.array([_compute_pa_excess_from_known_rates(excess_returns=excess_returns[column],
                                                         returns=returns[column],
                                                         first_date=first_date,
                                                         annualize_less_1y=annualize_less_1y)
                     for column in excess_returns.columns], dtype=float)


def _compute_pa_excess_from_known_rates(excess_returns: pd.Series,
                                        returns: pd.Series,
                                        first_date: Optional[pd.Timestamp],
                                        annualize_less_1y: bool
                                        ) -> float:
    """Per-annum excess return of one column over the window with known excess returns.

    Args:
        excess_returns: Excess returns of one column
        returns: The simple returns they were formed from, on the same index
        first_date: Inclusive date through which observed excess returns are set to zero
        annualize_less_1y: Annualize periods <1 year

    Returns:
        The per-annum excess return, or NaN when no excess return is known after the first row
    """
    # The NAV is anchored on the date that opens the first period with a known excess return,
    # so the compounding and the elapsed years cover the same window.
    is_known = excess_returns.notna().to_numpy()
    known_after_first = np.flatnonzero(is_known[1:])
    if known_after_first.size == 0:
        return np.nan
    anchor = int(known_after_first[0])
    if anchor > 0 and bool(returns.iloc[1:anchor + 1].notna().any()):
        warnings.warn(f"rates_data has no quote known at the start of the return periods before "
                      f"{excess_returns.index[anchor + 1]}: the per-annum excess return of "
                      f"{excess_returns.name} is computed from {excess_returns.index[anchor]}",
                      UserWarning, stacklevel=3)
    window_returns = excess_returns.iloc[anchor:].copy()
    window_returns.iloc[0] = 0.0
    # A missing date can still locate the cutoff on a non-monotonic index.
    # Apply it before restricting the annualization window to observed levels.
    nav = returns_to_nav(returns=window_returns, first_date=first_date, ffill_between_nans=False)
    prices = df_price_ffill_between_nans(prices=nav, method='ffill')
    return compute_pa_return(prices=prices, annualize_less_1y=annualize_less_1y)


def estimate_vol(sampled_returns: Union[pd.DataFrame, pd.Series, np.ndarray]
                 ) -> Union[np.ndarray, np.float64]:
    """Estimate volatility from return samples.

    For columns with 20 or more finite observations, uses standard deviation with ddof=1.
    For smaller finite samples, uses RMS to avoid mean adjustment bias.

    Args:
        sampled_returns: Real numeric return time series supplied as a pandas Series, pandas
            DataFrame, or NumPy array. Nullable integer and floating pandas dtypes are supported.
            NumPy arrays must have shape `(observations,)` or `(observations, columns)`. Each
            column selects its estimator from its own finite observation count; missing rows do
            not count toward the threshold

    Returns:
        Volatility estimate for a one-dimensional input or one estimate per two-dimensional input
        column. A column is missing when it cannot supply the observations required by its
        selected estimator

    Raises:
        TypeError: If the input is not a supported container or contains a non-real-numeric dtype
        ValueError: If a NumPy array is not one- or two-dimensional
    """
    # Keep runtime acceptance aligned with the three public container families.
    if not isinstance(sampled_returns, (pd.Series, pd.DataFrame, np.ndarray)):
        raise TypeError(
            "sampled_returns must be a pandas Series, pandas DataFrame, or NumPy array"
        )

    if isinstance(sampled_returns, np.ndarray) and sampled_returns.ndim not in (1, 2):
        # Higher ranks have no unambiguous observation/column mapping for this estimator.
        raise ValueError("sampled_returns must be a 1- or 2-dimensional NumPy array")

    if isinstance(sampled_returns, pd.DataFrame):
        sampled_dtypes = sampled_returns.dtypes
    else:
        sampled_dtypes = (sampled_returns.dtype,)
    # Validate before float coercion can reinterpret booleans, text, dates, or complex values.
    if any(
        not pd.api.types.is_any_real_numeric_dtype(dtype) for dtype in sampled_dtypes
    ):
        raise TypeError(
            "sampled_returns must contain only real numeric values or missing values"
        )

    if isinstance(sampled_returns, (pd.Series, pd.DataFrame)):
        sampled_values = sampled_returns.to_numpy(dtype=float, na_value=np.nan)
    else:
        sampled_values = sampled_returns.astype(float, copy=False)

    def estimate_column(values: np.ndarray) -> np.float64:
        """Apply the finite-sample estimator to one return column."""
        finite_values = values[np.isfinite(values)]
        num_observations = finite_values.size
        # Missing rows carry no sample information, so each column selects independently.
        if num_observations >= 20:
            return np.float64(np.std(finite_values, ddof=1))
        # The small-window RMS convention is defined as soon as one return is observed.
        if num_observations >= 1:
            return np.float64(np.sqrt(np.mean(np.square(finite_values))))
        return np.float64(np.nan)

    if sampled_values.ndim == 1:
        return estimate_column(sampled_values)
    return np.asarray([estimate_column(values) for values in sampled_values.T], dtype=float)


def compute_sampled_vols(prices: Union[pd.DataFrame, pd.Series],
                         freq_vol: str = 'ME',
                         freq_return: Optional[str] = None,
                         include_start_date: bool = False,
                         include_end_date: bool = False,
                         ) -> Union[pd.DataFrame, pd.Series]:
    """Compute annualized realized volatility from sampled returns.

    Returns on the ``freq_return`` grid are split into windows ``(start, end]`` between
    consecutive ``freq_vol`` boundaries, so each return is counted in exactly one window, and
    ``estimate_vol`` is applied to each window.

    Args:
        prices: Price time series
        freq_vol: Frequency for volatility estimation window (e.g., 'ME' for monthly)
        freq_return: Frequency for return calculation (e.g., 'D' for daily)
        include_start_date: Include period start in resampling
        include_end_date: Include period end in resampling

    Returns:
        Annualized volatility time series. Windows without enough observed returns remain missing
        without affecting eligible Series or DataFrame columns
    """
    # Compute returns at specified frequency
    sampled_returns = to_returns(prices=prices, freq=freq_return,
                                 include_start_date=include_start_date, include_end_date=include_end_date)

    # Split returns by volatility estimation window. Windows are right-closed: a return dated
    # on a boundary closes the window ending there and is not counted again in the next one.
    sampled_returns_at_vol_freq = da.split_df_by_freq(df=sampled_returns,
                                                      freq=freq_vol,
                                                      overlap_frequency=None,
                                                      include_start_date=include_start_date,
                                                      include_end_date=include_end_date,
                                                      inclusive='right')

    # Compute volatility for each window
    vol_samples = {}
    for key, df in sampled_returns_at_vol_freq.items():
        # Normalize nullable pandas values before applying NumPy reducers column by column.
        sampled_values = df.to_numpy(dtype=float, na_value=np.nan)
        vol_samples[key] = estimate_vol(sampled_returns=sampled_values)

    # Convert to time series and annualize
    if isinstance(prices, pd.Series):
        vols = pd.DataFrame.from_dict(vol_samples, orient='index').iloc[:, 0].rename(prices.name)
    else:
        vols = pd.DataFrame.from_dict(vol_samples, orient='index', columns=prices.columns)
    vols = vols.multiply(np.sqrt(infer_annualisation_factor_from_df(sampled_returns)))

    return vols


def portfolio_navs_to_additive(grouped_nav: pd.DataFrame,
                               portfolio_name: str
                               ) -> pd.DataFrame:
    """Adjust asset NAVs to make PA returns additive to portfolio total.

    Args:
        grouped_nav: DataFrame with portfolio and asset NAVs
        portfolio_name: Column name for portfolio total

    Returns:
        DataFrame with adjusted asset NAVs
    """
    portfolio_nav = grouped_nav[portfolio_name]
    ac_nav_adj = adjust_component_navs_to_portfolio(portfolio_nav=portfolio_nav,
                                                    component_navs=grouped_nav.drop(columns=[portfolio_name]))
    grouped_nav = pd.concat([portfolio_nav, ac_nav_adj], axis=1, sort=True)
    return grouped_nav


def adjust_component_navs_to_portfolio(portfolio_nav: pd.Series,
                                       component_navs: pd.DataFrame
                                       ) -> pd.DataFrame:
    """Rescale component NAVs so their PA returns sum to the portfolio PA return.

    Used for portfolio NAV decomposition: when a portfolio's total return is
    expressed as a sum of additive components (carry types, fundamental return
    sources, gross vs net vs costs, etc.), the per-annum returns of the
    corresponding component NAVs don't *automatically* sum to the portfolio's
    — geometric compounding introduces a residual gap from the linear
    additivity of period returns. This function rescales each component NAV
    by a common time-weighted factor that closes the gap in per-annum returns.

    Formula::

        c_m(t) = ((portfolio_pa / n + 1) / (mean(component_pa) + 1)) ** t

    where ``n`` is the number of components and ``t`` is years-from-start
    (days / 365.25). For truly additive components,
    ``mean(component_pa) ≈ portfolio_pa / n`` and ``c_m`` is close to 1 —
    only a small adjustment is applied.

    Each component is rescaled by the same ``c_m(t)``, preserving the
    *relative* contributions of components. When the history spans more than
    one year and every component is observed on the portfolio's first and
    last dates, the rescaled components' per-annum returns sum exactly to the
    portfolio's per-annum return. The rescaled NAVs themselves do not sum to
    the portfolio NAV at any date, including the terminal one: each starts
    near one, so n components sum to about n. Intended use is display /
    stacked-area charting of per-annum contributions, not formal attribution.

    When both inputs have the same unique, non-missing timestamps, adjustment
    factors are matched by timestamp regardless of component row order. The
    time origin remains the first stored row of ``portfolio_nav``.

    Args:
        portfolio_nav: Portfolio NAV time series.
        component_navs: DataFrame of component NAVs (one column per
            additive return component — e.g. total return, dividend
            yield, funding cost).

    Returns:
        DataFrame of rescaled component NAVs, same columns as input.
    """
    # The adjustment factor compares all contributions over the same reporting horizon.
    portfolio_pa = _compute_pa_return_on_grid(prices=portfolio_nav)
    components_pa = _compute_pa_return_on_grid(prices=component_navs)
    n = len(component_navs.columns)
    component_navs_adj = component_navs.copy()

    # Time-weighted adjustment factor. For truly additive components,
    # mean(component_pa) ≈ portfolio_pa / n, so c_m ≈ 1 and adjustment
    # is small. The small deviation closes the compounding gap.
    t = (portfolio_nav.index - portfolio_nav.index[0]).days.to_numpy() / CALENDAR_DAYS_PER_YEAR_SHARPE
    c_m = ((portfolio_pa / n + 1.0) / (np.nanmean(components_pa) + 1.0)) ** t

    # Each factor belongs to a portfolio timestamp, not a component row position.
    # Match only an unambiguous shared grid, leaving other calendars and the
    # existing portfolio time origin untouched rather than choosing a join policy.
    portfolio_index, component_index = portfolio_nav.index, component_navs.index
    if (
        isinstance(portfolio_index, pd.DatetimeIndex)
        and isinstance(component_index, pd.DatetimeIndex)
        and len(portfolio_index) == len(component_index)
        and portfolio_index.is_unique
        and component_index.is_unique
        and not portfolio_index.hasnans
        and not component_index.hasnans
        and not portfolio_index.equals(component_index)
    ):
        positions = portfolio_index.get_indexer(component_index)
        if np.all(positions >= 0):
            c_m = c_m[positions]
    ratio = npo.np_array_to_df_columns(a=c_m, ncols=n)

    component_navs_adj = component_navs_adj.multiply(ratio)
    return component_navs_adj


def _compute_net_returns_ex_perf_man_fees(
        gross_returns: np.ndarray,
        dates: pd.DatetimeIndex,
        first_valid_positions: np.ndarray,
        man_fee: float,
        perf_fee: float,
        perf_fee_frequency: str,
) -> np.ndarray:
    """Compute independent fee-account returns in one date-wise matrix recurrence.

    Args:
        gross_returns: Gross simple returns with shape ``(dates, assets)``.
        dates: Chronologically ordered return dates.
        first_valid_positions: First fee-account date per asset, or ``-1`` if all missing.
        man_fee: Annual management fee.
        perf_fee: Performance fee rate on profits above the high-water mark.
        perf_fee_frequency: Frequency for performance fee crystallization.

    Returns:
        Net simple returns with the same shape as ``gross_returns``.
    """
    n_periods, n_assets = gross_returns.shape
    net_returns = np.full((n_periods, n_assets), np.nan)
    valid_assets = first_valid_positions >= 0
    if not np.any(valid_assets):
        return net_returns

    # Preseed each valid account at 100; it stays inactive until its own zero-return inception.
    asset_positions = np.flatnonzero(valid_assets)
    net_returns[first_valid_positions[asset_positions], asset_positions] = 0.0
    gav = np.full(n_assets, np.nan)
    hwm = np.full(n_assets, np.nan)
    previous_nav = np.full(n_assets, np.nan)
    gav[valid_assets] = 100.0
    hwm[valid_assets] = 100.0
    previous_nav[valid_assets] = 100.0

    # Relative frequencies can depend on inception, so each distinct start owns its schedule.
    perf_crystallization = np.zeros((n_periods, n_assets), dtype=bool)
    for first_position in np.unique(first_valid_positions[valid_assets]):
        schedule = da.generate_dates_schedule(
            time_period=da.TimePeriod(dates[first_position], dates[-1]),
            freq=perf_fee_frequency,
        )
        schedule_positions = np.asarray(
            dates.searchsorted(schedule, side='right'),
            dtype=int,
        ) - 1
        schedule_positions = schedule_positions[schedule_positions >= first_position]
        same_start_assets = np.flatnonzero(first_valid_positions == first_position)
        perf_crystallization[np.ix_(schedule_positions, same_start_assets)] = True

    # Iterate through dates once, updating every active fee account together.
    for position in range(1, n_periods):
        active_assets = valid_assets & (first_valid_positions < position)
        if not np.any(active_assets):
            continue

        # Accrue management fees against each active account's carried GAV.
        man_fee_dt = man_fee * (dates[position] - dates[position - 1]).days / 365.0
        gav[active_assets] = (
            1.0 + gross_returns[position, active_assets] - man_fee_dt
        ) * gav[active_assets]
        # Accrue performance fees only on GAV above each account's prior HWM.
        accrued_perf_fee = np.zeros(n_assets)
        accrued_perf_fee[active_assets] = perf_fee * np.maximum(
            gav[active_assets] - hwm[active_assets],
            0.0,
        )
        nav = np.full(n_assets, np.nan)
        nav[active_assets] = gav[active_assets] - accrued_perf_fee[active_assets]

        # Crystallize performance fees at period end. NAV already reflects the accrued fee:
        # raise HWM to max(NAV, prior HWM), then pay the fee from GAV so the next iteration
        # carries the post-fee capital (= current NAV). Do not recompute NAV after payment.
        crystallizing_assets = active_assets & perf_crystallization[position]
        hwm[crystallizing_assets] = np.maximum(
            nav[crystallizing_assets],
            hwm[crystallizing_assets],
        )
        gav[crystallizing_assets] -= accrued_perf_fee[crystallizing_assets]

        # Convert each account's NAV change to its reported net return.
        net_returns[position, active_assets] = (
            nav[active_assets] / previous_nav[active_assets] - 1.0
        )
        previous_nav[active_assets] = nav[active_assets]

    return net_returns


def compute_net_return_ex_perf_man_fees(gross_return: pd.Series,
                                        man_fee: float = 0.01,
                                        perf_fee: float = 0.2,
                                        perf_fee_frequency: str = 'YE'
                                        ) -> pd.Series:
    """Compute net returns after management and performance fees.

    Args:
        gross_return: Gross return time series. Unique dates are interpreted chronologically
            regardless of physical row order.
        man_fee: Annual management fee (e.g., 0.01 for 1%)
        perf_fee: Performance fee rate on profits above HWM (e.g., 0.2 for 20%)
        perf_fee_frequency: Frequency for performance fee crystallization (e.g., 'YE'). Calendar
            boundaries use the latest available observation on or before the period end.

    Returns:
        Net return time series after fees in increasing date order.

    Raises:
        ValueError: If gross_return contains duplicate dates.
    """
    # Fee state is path-dependent, so physical row order cannot define its chronology.
    if not gross_return.index.is_unique:
        raise ValueError("gross_return index must not contain duplicate dates")
    gross_return = gross_return.sort_index()
    gross_returns = gross_return.to_numpy(dtype=float, na_value=np.nan).reshape(-1, 1)
    net_returns = _compute_net_returns_ex_perf_man_fees(
        gross_returns=gross_returns,
        dates=gross_return.index,
        first_valid_positions=np.array([0]),
        man_fee=man_fee,
        perf_fee=perf_fee,
        perf_fee_frequency=perf_fee_frequency,
    )
    return pd.Series(net_returns[:, 0], index=gross_return.index, name=gross_return.name)


def compute_net_navs_ex_perf_man_fees(navs: Union[pd.Series, pd.DataFrame],
                                      man_fee: float = 0.01,
                                      perf_fee: float = 0.2,
                                      perf_fee_frequency: str = 'YE'
                                      ) -> Union[pd.Series, pd.DataFrame]:
    """Compute net NAVs after management and performance fees.

    Each column runs its own fee account from its first observed NAV: the gross asset value,
    the high-water mark and the fee accruals start there, and the crystallisation calendar
    covers that column's own history.

    Args:
        navs: Gross NAV time series on a ``DatetimeIndex``, interpreted chronologically.
            Missing values after a column's first observation are forward-filled before returns
            are calculated, preserving the historical flat-return treatment of price gaps.
        man_fee: Annual management fee
        perf_fee: Performance fee rate on profits above HWM
        perf_fee_frequency: Performance fee crystallization frequency

    Returns:
        Net NAV time series after fees, equal to one on each column's first observed date and
        missing before it

    Raises:
        ValueError: If dates or DataFrame column labels are duplicated.
    """
    if not navs.index.is_monotonic_increasing:
        navs = navs.sort_index()
    if not navs.index.is_unique:
        raise ValueError("gross_return index must not contain duplicate dates")

    is_series = isinstance(navs, pd.Series)
    nav_frame = navs.to_frame() if is_series else navs
    if not nav_frame.columns.is_unique:
        raise ValueError("navs columns must not contain duplicate labels")

    valid_values = nav_frame.notna().to_numpy()
    valid_assets = np.any(valid_values, axis=0)
    first_valid_positions = np.full(len(nav_frame.columns), -1, dtype=int)
    first_valid_positions[valid_assets] = np.argmax(
        valid_values[:, valid_assets],
        axis=0,
    )
    # State begins at each column's first NAV; subsequent gaps retain the last gross level.
    gross_returns = nav_frame.ffill().pct_change(fill_method=None).to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    net_return_values = _compute_net_returns_ex_perf_man_fees(
        gross_returns=gross_returns,
        dates=nav_frame.index,
        first_valid_positions=first_valid_positions,
        man_fee=man_fee,
        perf_fee=perf_fee,
        perf_fee_frequency=perf_fee_frequency,
    )
    net_returns = pd.DataFrame(
        net_return_values,
        index=nav_frame.index,
        columns=nav_frame.columns,
    )
    # Each column's first net return is already zero: no further initialisation.
    net_nav = returns_to_nav(returns=net_returns, init_period=None)
    if is_series:
        return net_nav.iloc[:, 0].rename(navs.name)
    return net_nav


def returns_to_nav(returns: Union[np.ndarray, pd.Series, pd.DataFrame],
                   init_period: Optional[int] = 0,
                   terminal_value: np.ndarray = None,
                   init_value: Union[np.ndarray, float] = None,
                   first_date: pd.Timestamp = None,
                   freq: Optional[str] = None,
                   constant_trade_level: bool = False,
                   ffill_between_nans: bool = True,
                   is_log_returns: bool = False
                   ) -> Union[pd.Series, pd.DataFrame]:
    """Convert returns to NAV time series.

    Args:
        returns: Return time series
        init_period: For pandas input: if 0, set the return on the row before each column's
            first non-NaN return to zero when that row exists and is NaN; if 1, set the first
            non-NaN return to zero; None leaves the returns unchanged. The index is never
            extended, so a series with no leading NaN row starts its NAV at 1 + the first return
        terminal_value: Target terminal NAV value for scaling
        init_value: Target initial NAV value (default: 1.0)
        first_date: Inclusive date through which observed returns are set to zero; missing
            observations remain missing. Takes precedence over init_period
        freq: Resampling frequency
        constant_trade_level: If True, use arithmetic cumsum; if False, use geometric compounding
        ffill_between_nans: Forward-fill interior NAV gaps while preserving leading and trailing
            missing values on the input or sampled grid, including for geometric NumPy inputs
        is_log_returns: If True, convert from log returns

    Returns:
        NAV time series on the index of ``returns``, or on the ``freq`` grid when given. Before
        any terminal_value or init_value scaling it starts at 1.0 on a zeroed row and otherwise
        at 1 + the first return
    """
    # Apply an explicit pandas cutoff before the fallback initialization convention.
    if first_date is not None and isinstance(returns, (pd.Series, pd.DataFrame)):
        returns = returns.copy(deep=True)
        cutoff_returns = returns.loc[:first_date]
        returns.loc[:first_date] = cutoff_returns.mask(cutoff_returns.notna(), 0.0)
    elif init_period is not None and isinstance(returns, np.ndarray) is False:
        returns = to_zero_first_nonnan_returns(returns=returns, init_period=init_period)

    # Convert log returns to simple returns
    if is_log_returns:
        returns = np.expm1(returns)

    # Compute NAV using arithmetic or geometric compounding
    if constant_trade_level:
        if isinstance(returns, np.ndarray):
            strategy_nav = np.nancumsum(returns, axis=0) + 1.0
            strategy_nav = np.where(np.isnan(returns), np.nan, strategy_nav)
        else:
            strategy_nav = returns.cumsum(skipna=True, axis=0).add(1.0)
    else:
        if isinstance(returns, np.ndarray):
            observed_returns = ~np.isnan(returns)
            # Missing observations contribute no growth; the output mask independently controls
            # whether an interior gap is displayed or left missing.
            strategy_nav = np.cumprod(np.where(observed_returns, 1.0 + returns, 1.0), axis=0)
            if ffill_between_nans:
                has_prior = np.logical_or.accumulate(observed_returns, axis=0)
                has_later = np.logical_or.accumulate(observed_returns[::-1], axis=0)[::-1]
                strategy_nav = np.where(has_prior & has_later, strategy_nav, np.nan)
            else:
                strategy_nav = np.where(observed_returns, strategy_nav, np.nan)
        else:
            strategy_nav = returns.add(1.0).cumprod(skipna=True)

    # Scale to target terminal or initial value
    if terminal_value is not None:
        terminal_value_last = dfo.get_last_nonnan_values(strategy_nav)
        strategy_nav = strategy_nav*(terminal_value/terminal_value_last)
    elif init_value is not None:
        initial_value_first = dfo.get_first_nonnan_values(df=strategy_nav)
        strategy_nav = strategy_nav*(init_value / initial_value_first)

    # Sample NAV levels at completed calendar boundaries through the shared level convention.
    if freq is not None and isinstance(returns, np.ndarray) is False:
        strategy_nav = dff.df_asfreq(df=strategy_nav, freq=freq)

    if ffill_between_nans and isinstance(returns, np.ndarray) is False:
        filled_nav = df_price_ffill_between_nans(prices=strategy_nav, method='ffill')
        # The fill can omit dates after every column's last observation.
        if len(filled_nav) < len(strategy_nav):
            return filled_nav.reindex(strategy_nav.index)
        return filled_nav

    return strategy_nav


def prices_to_scaled_nav(prices: Union[pd.Series, pd.DataFrame], scale=0.5):
    """Scale price returns by constant factor.

    Args:
        prices: Price time series
        scale: Scaling factor for returns (e.g., 0.5 for half leverage)

    Returns:
        Scaled NAV time series
    """
    returns = scale * to_returns(prices=prices, is_log_returns=False, is_first_zero=True)
    navs = returns_to_nav(returns=returns)
    return navs


def _asset_policy_value(value, asset, name: str):
    """Select a labelled policy even when a caller processes a subset of the panel."""
    if not isinstance(value, pd.Series):
        return value
    if not value.index.is_unique or asset not in value.index:
        raise ValueError(f"{name} must cover each asset exactly once, including {asset!r}")
    return value.at[asset]


def _price_observation_mask(
    source: pd.Series,
    dates: pd.DatetimeIndex,
    max_price_age: str | timedelta | pd.Series | None,
    delisting_date: str | date | pd.Series | None,
) -> pd.Series:
    """Check each sampled endpoint against the asset's original, unfilled quote history."""
    dff.validate_calendar_index(source, argument_name="prices")
    if not source.index.is_unique:
        raise ValueError("Price age and delisting policies require unique dates")
    # Sampling timestamps rather than filled levels prevents synthetic rows (including
    # FX-only dates) from renewing the clock. No later observation enters this lookup.
    observed = source.dropna().index.sort_values()
    latest = observed.to_series().reindex(dates, method="ffill")
    valid = latest.notna()
    if max_price_age is not None:
        age = _asset_policy_value(max_price_age, source.name, "max_price_age")
        if not isinstance(age, (str, timedelta, np.timedelta64)):
            raise TypeError("max_price_age requires a duration such as '7D' or a Timedelta")
        try:
            limit = pd.Timedelta(age)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid max_price_age: {age!r}") from exc
        if pd.isna(limit) or limit < pd.Timedelta(0):
            raise ValueError("max_price_age must be a nonnegative duration")
        valid &= dates.to_series() - latest <= limit
    cutoff = _asset_policy_value(delisting_date, source.name, "delisting_date")
    if pd.notna(cutoff):
        if not isinstance(cutoff, (str, date, np.datetime64)):
            raise TypeError("delisting_date must be a date or timestamp")
        end = pd.Timestamp(cutoff)
        if end.tz is None:
            end = end.tz_localize(dates.tz)
        valid &= (dates < end) | ((dates == end) & latest.eq(end))
    return valid


def prices_at_freq(prices: Union[pd.Series, pd.DataFrame],
                   freq: Optional[str] = None,
                   include_start_date: bool = False,
                   include_end_date: bool = False,
                   ffill_nans: bool = True,
                   fill_na_method: Optional[str] = 'ffill',
                   max_price_age: str | timedelta | pd.Series | None = None,
                   delisting_date: str | date | pd.Series | None = None
                   ) -> Union[pd.Series, pd.DataFrame]:
    """Resample prices to specified frequency.

    Args:
        prices: Price time series
        freq: Target frequency (e.g., 'D', 'W', 'M')
        include_start_date: Include period start in resampling
        include_end_date: Include period end in resampling
        ffill_nans: Forward-fill NaN values. With ``freq`` set, the fill is applied on the source
            grid and at the boundaries when prices are resampled. Input whose inferred frequency
            already equals ``freq`` is returned unchanged, missing values included: on its own
            grid a missing value is a missing observation, and filling it would manufacture a
            zero return. Pass ``freq=None`` to fill such input
        fill_na_method: Method for filling NaN ('ffill', 'bfill', None) when ``freq`` is None
        max_price_age: Inclusive time since the latest original nonmissing quote, as a
            duration ('7D' or Timedelta) or a Series of durations indexed by asset. None
            imposes no limit. Applies to as-of sampling even with ffill_nans=False.
        delisting_date: Last eligible timestamp, scalar or a Series indexed by asset.
            Requires an observed price on that timestamp. NaT means no known cutoff.

    Returns:
        Resampled price time series

    Note:
        A prices index that is not in chronological order is sorted first: the fill below runs
        in row order, and every return computed downstream differences adjacent rows.
    """
    # freq is not None delegates to df_asfreq, which sorts for its own reasons; this branch
    # ffills in place and would otherwise carry a later price onto an earlier date
    if not prices.index.is_monotonic_increasing:
        prices = prices.sort_index()

    source = prices
    bounded = max_price_age is not None or delisting_date is not None
    if freq is not None:
        if ffill_nans:
            fill_na_method = 'ffill'
        else:
            fill_na_method = None
        prices = dff.df_asfreq(df=prices,
                               freq=freq,
                               include_start_date=include_start_date,
                               include_end_date=include_end_date,
                               fill_na_method=fill_na_method)
    else:
        # Previously this branch ignored `ffill_nans` entirely and gated
        # only on `fill_na_method` (which defaults to 'ffill'). Result:
        # callers passing ffill_nans=False without also overriding
        # fill_na_method got ffilled prices anyway — opposite of what the
        # parameter name promises. Mirror the freq-is-not-None branch:
        # ffill_nans=False disables fill regardless of fill_na_method.
        if not ffill_nans:
            fill_na_method = None
        if fill_na_method is not None:
            if fill_na_method == 'ffill':
                prices = prices.ffill()
            elif fill_na_method == 'bfill':
                if bounded:
                    raise ValueError("bfill cannot be combined with price age or delisting limits")
                prices = prices.bfill()
            else:
                raise NotImplementedError(f"fill_na_method={fill_na_method}")

    if not bounded or prices.empty:
        return prices
    if isinstance(source, pd.Series):
        valid = _price_observation_mask(source, prices.index, max_price_age, delisting_date)
    else:
        valid = np.column_stack([
            _price_observation_mask(column, prices.index, max_price_age, delisting_date)
            for _, column in source.items()
        ])
    return prices.where(valid)


def log_returns_to_nav(log_returns: Union[np.ndarray, pd.Series, pd.DataFrame],
                       init_period: Optional[int] = None,
                       terminal_value: np.ndarray = None,
                       init_value: Union[np.ndarray, float] = None
                       ) -> Union[pd.Series, pd.DataFrame]:
    """Convert log returns to NAV using exponential compounding.

    Args:
        log_returns: Log return time series
        init_period: If specified, set first non-NaN return to zero
        terminal_value: Target terminal NAV value
        init_value: Target initial NAV value

    Returns:
        NAV time series computed as exp(cumsum(log_returns))
    """
    if init_period is not None and isinstance(log_returns, np.ndarray) is False:
        log_returns = to_zero_first_nonnan_returns(returns=log_returns, init_period=init_period)

    strategy_nav = np.exp(log_returns.cumsum(axis=0, skipna=True))

    # Scale to target values
    if terminal_value is not None:
        strategy_nav = strategy_nav.multiply(terminal_value/dfo.get_last_nonnan_values(df=strategy_nav))
    elif init_value is not None:
        strategy_nav = strategy_nav.divide(dfo.get_first_nonnan_values(df=strategy_nav) / init_value)

    return strategy_nav


def long_short_to_relative_nav(long_price: pd.Series, short_price: pd.Series) -> pd.Series:
    """Compute NAV for long-short strategy.

    Args:
        long_price: Price series for long position
        short_price: Price series for short position

    Returns:
        Relative NAV series (long return minus short return)
    """
    prices = pd.concat({'long': long_price, 'short': short_price}, axis=1, sort=True).ffill()
    returns = to_returns(prices, is_first_zero=True)
    relative_returns = np.subtract(returns['long'], returns['short']).rename(None)
    relative_nav = returns_to_nav(returns=relative_returns, init_period=1)
    return relative_nav


def _portfolio_contribution_values(contributions: pd.DataFrame) -> np.ndarray:
    """Export nullable floating contributions with NumPy NaNs and their common dtype."""
    # Choose the dtype before export so pandas never boxes the entire nullable panel.
    dtypes = contributions.dtypes
    nullable = (pd.Float32Dtype, pd.Float64Dtype)
    if any(isinstance(dtype, nullable) for dtype in dtypes) and all(
        dtype.kind == 'f' for dtype in dtypes
    ):
        numpy_dtypes = [getattr(dtype, 'numpy_dtype', getattr(dtype, 'subtype', dtype))
                        for dtype in dtypes]
        return contributions.to_numpy(dtype=np.result_type(*numpy_dtypes), na_value=np.nan)
    return contributions.to_numpy()


def to_portfolio_returns(weights: pd.DataFrame,
                         returns: pd.DataFrame,
                         portfolio_name: str = 'portfolios'
                         ) -> pd.Series:
    """Compute portfolio returns from asset weights and returns.

    Uses lagged weights (rebalanced at prior period close). On a shared, unique ``DatetimeIndex``
    without ``NaT``, the lag follows date order, not the physical row order of either input.
    The result retains the return frame's original index order; neither input is modified.
    Floating-point weight and return panels support pandas nullable ``Float32`` and ``Float64``.

    NaN handling — IMPORTANT:
        This function aggregates ``returns * lagged_weights`` via ``nansum``
        across the asset axis. A NaN return contributes ``0`` to that day's
        portfolio PnL — equivalent to "asset held its notional but earned 0%".
        It does NOT renormalize remaining asset weights.

        Example: weights = [0.5, 0.5], returns = [+0.02, NaN]. Output =
        ``nansum([0.5*0.02, 0.5*NaN]) = 0.01``, not 0.02.

        This is the right convention if NaN means "asset wasn't tradable
        that day, position held in cash earning 0%". It is wrong if NaN
        means "data missing, treat the position as fully invested in the
        remaining assets". For the latter, drop NaN rows or renormalize
        weights yourself before calling.

        A date where ALL asset returns are NaN produces NaN portfolio
        return (rather than 0), so fully-NaN periods propagate correctly.

    Args:
        weights: Portfolio weight DataFrame (columns = assets), on the return dates. Sparse
            rebalancing schedules must be reindexed and forward-filled by the caller first
        returns: Asset return DataFrame (columns = assets), sharing the weight frame's date grid
        portfolio_name: Name for output series

    Returns:
        Portfolio return time series
    """
    output_index = returns.index
    if (
        isinstance(weights.index, pd.DatetimeIndex)
        and isinstance(returns.index, pd.DatetimeIndex)
        and weights.index.is_unique
        and returns.index.is_unique
        and not weights.index.hasnans
        and not returns.index.hasnans
        and weights.index.sort_values().equals(returns.index.sort_values())
    ):
        # A physical neighbor can be a future decision. Prepare both companions on the same
        # chronological grid before lagging, but do not invent a policy for ambiguous axes.
        weights = _chronological_prices(weights)
        returns = _chronological_prices(returns)
    weights_1 = weights.shift(1)
    portfolio_pnl = _portfolio_contribution_values(returns.multiply(weights_1))
    pnl = np.nansum(portfolio_pnl, axis=1)
    is_all_nan = np.all(np.isnan(portfolio_pnl), axis=1)
    portfolio_pnl = np.where(is_all_nan, np.nan, pnl)
    portfolio_returns = pd.Series(data=portfolio_pnl,
                                  index=returns.index,
                                  name=portfolio_name)
    # Date ordering is calculation-only; callers retain their original return labels and layout.
    return portfolio_returns.reindex(output_index)


def portfolio_returns_to_nav(returns: pd.DataFrame,
                             init_period: Optional[int] = 1,
                             init_value: Union[np.ndarray, float] = None,
                             freq: Optional[str] = None
                             ) -> Union[pd.Series, pd.DataFrame]:
    """Aggregate portfolio returns across assets to single NAV.

    NaN handling: uses ``nansum`` across columns — a NaN contribution
    on a given date is treated as 0 PnL, equivalent to "this asset held
    its notional but earned 0% that period". A date on which every
    contribution is NaN has a NaN portfolio return, exactly as in
    ``to_portfolio_returns``: the NAV is carried flat through such a date
    inside the history. On the original grid with default initialization,
    trailing missing rows after the last observed contribution are omitted.
    See ``to_portfolio_returns`` docstring for the full discussion.

    Args:
        returns: Per-asset return contributions, with assets as columns. Floating-point panels
            support pandas nullable ``Float32`` and ``Float64``.
        init_period: 1 sets the first row's aggregate return to zero, observed or not, so the
            NAV equals one on the first date and that row's contribution is discarded; 0 sets
            the missing row before the first observed aggregate return to zero; None leaves
            the aggregate unchanged
        init_value: Initial NAV value
        freq: Resampling frequency

    Returns:
        Aggregate portfolio NAV series
    """
    contributions = _portfolio_contribution_values(returns)
    is_all_nan = np.all(np.isnan(contributions), axis=1)
    agg_pnl = pd.Series(np.where(is_all_nan, np.nan, np.nansum(contributions, axis=1)),
                        index=returns.index)
    if init_period == 1:
        # Anchor on the first row itself: with a missing first row, zeroing the first observed
        # aggregate instead would discard a real period's return.
        if len(agg_pnl.index) > 0:
            agg_pnl.iloc[0] = 0.0
        init_period = None
    # Apply the fill directly to retain the portfolio's existing endpoint convention.
    nav = returns_to_nav(
        returns=agg_pnl,
        init_period=init_period,
        init_value=init_value,
        freq=freq,
        ffill_between_nans=False,
    )
    return df_price_ffill_between_nans(prices=nav, method='ffill')


def to_zero_first_nonnan_returns(returns: Union[pd.Series, pd.DataFrame],
                                 init_period: Union[int, None] = 0
                                 ) -> Union[pd.Series, pd.DataFrame]:
    """Set first non-NaN return(s) to zero for NAV initialization.

    Args:
        returns: Return time series
        init_period:
            - 0: Set value before first non-NaN to zero (if exists and is NaN)
            - 1: Set first non-NaN value to zero
            - None: No modification

    Returns:
        Modified return time series
    """
    if init_period is None:
        return returns

    if not isinstance(init_period, int):
        raise ValueError(f"init_period must be integer")

    returns: Union[pd.Series, pd.DataFrame] = returns.copy(deep=True)
    if init_period not in (0, 1):
        warnings.warn(f"in to_zero_first_nonnan_returns init_period={init_period} is not supported")
        return returns

    if isinstance(returns, pd.Series) and returns.isna().all():
        return returns

    if init_period == 0:
        # Set previous value to zero if it's NaN
        first_nonnan_index = dfo.get_nonnan_index(df=returns, position='first')

        if isinstance(returns, pd.Series):
            idx_pos = returns.index.get_loc(first_nonnan_index)
            if idx_pos > 0:
                prev_idx = returns.index[idx_pos - 1]
                if pd.isna(returns.loc[prev_idx]):
                    returns.loc[prev_idx] = 0.0
        else:
            for first_nonnan_index_, column in zip(first_nonnan_index, returns.columns):
                if returns[column].isna().all():
                    continue
                idx_pos = returns.index.get_loc(first_nonnan_index_)
                if idx_pos > 0:
                    prev_idx = returns.index[idx_pos - 1]
                    if pd.isna(returns.loc[prev_idx, column]):
                        returns.loc[prev_idx, column] = 0.0

    elif init_period == 1:
        # Set first non-NaN value to zero. Previously there was a guard
        # `if first_nonnan_index >= first_date` here, but since
        # `first_date = returns.index[0]`, any non-NaN index is by
        # definition >= the first index — the check was always True.
        # Removed.
        first_nonnan_index = dfo.get_nonnan_index(df=returns, position='first')
        if isinstance(returns, pd.Series):
            returns.loc[first_nonnan_index] = 0.0
        else:
            for first_nonnan_index_, column in zip(first_nonnan_index, returns.columns):
                if returns[column].isna().all():
                    continue
                returns.loc[first_nonnan_index_, column] = 0.0
    return returns


def get_excess_returns_nav(prices: Union[pd.DataFrame, pd.Series],
                           funding_rate: pd.Series,
                           freq: str = 'B'
                           ) -> Union[pd.DataFrame, pd.Series]:
    """Compute excess return NAV after funding costs.

    The funding cost of the period ``(t-1, t]`` on the ``freq`` grid is the annual rate known
    at ``t-1`` times the ACT/365 fraction of the period, as in ``compute_excess_returns``. The
    NAV is one on each column's first price date, so the first period's excess return is
    compounded, and the path is then rescaled so that its last level equals the last price.

    Args:
        prices: Price time series
        funding_rate: Funding rate time series (annualized)
        freq: Return calculation frequency

    Returns:
        Excess return NAV on the ``freq`` grid, scaled to match the terminal price
    """
    if not isinstance(funding_rate, pd.Series):
        raise ValueError(f"funding_rate must be series")

    nav_returns = to_returns(prices=prices, freq=freq)

    # Convert annualized funding rate to period rate, lagged one period of the return grid
    funding_rate_dt = dfo.multiply_df_by_dt(df=funding_rate, dates=nav_returns.index, lag=1)

    # Subtract funding costs from returns
    if isinstance(prices, pd.DataFrame):
        ncols = len(prices.columns)
        excess_returns = nav_returns.subtract(npo.np_array_to_df_columns(a=funding_rate_dt.to_numpy(), ncols=ncols),
                                              axis=1)
    else:
        data = nav_returns.to_numpy()-funding_rate_dt.to_numpy()
        excess_returns = pd.Series(data, index=nav_returns.index, name=nav_returns.name)

    # Scale to match terminal price. The first return row is missing (no prior price), so
    # init_period=0 anchors the NAV there and keeps the first period's excess return; zeroing
    # the first observed return instead would discard it.
    terminal_value = dfo.get_last_nonnan_values(prices)
    excess_nav = returns_to_nav(returns=excess_returns,
                                terminal_value=terminal_value,
                                init_period=0)
    return excess_nav


# =============================================================================
# LEVERAGE ADJUSTMENT
# =============================================================================
# Paste these three functions into qis/perfstats/returns.py alongside
# compute_excess_returns. The annualisation import at the top of that file
# (from qis.utils.annualisation import infer_annualisation_factor_from_df)
# is already present, so no additional imports are needed.


def _validate_leverage_parameters(leverage: object,
                                  periods_per_year: object) -> None:
    """Validate the shared scalar domain of the public leverage transforms.

    Args:
        leverage: Candidate debt-to-equity ratio.
        periods_per_year: Candidate annualization factor or ``None``.

    Raises:
        ValueError: If leverage is not a finite nonnegative real scalar, or if
            periods_per_year is neither ``None`` nor a positive integer.
    """
    if (isinstance(leverage, (bool, np.bool_))
            or not isinstance(leverage, Real)
            or not isfinite(leverage)
            or leverage < 0.0):
        raise ValueError(
            f"leverage must be a finite non-negative real number, got {leverage!r}"
        )

    if (periods_per_year is not None
            and (isinstance(periods_per_year, (bool, np.bool_))
                 or not isinstance(periods_per_year, Integral)
                 or periods_per_year <= 0)):
        raise ValueError(
            f"periods_per_year must be a positive integer or None, got {periods_per_year!r}"
        )


def _get_periodic_financing_rate(financing_rate: Union[float, pd.Series],
                                 returns_index: pd.Index,
                                 periods_per_year: int
                                 ) -> Union[float, pd.Series]:
    """Convert annual financing to a chronologically aligned periodic rate.

    A Series is point in time: the period ``(t-1, t]`` is charged the rate known at the previous
    return date ``t-1``, the latest quote dated on or before it, as in ``compute_excess_returns``.
    Return dates are taken in chronological order of their unique values. The first return date
    has no previous return date, so it takes the latest quote dated strictly before it and is
    missing when there is none. A quote dated on a return date therefore applies from the next
    period on.

    Args:
        financing_rate: Constant annual rate or a date-indexed Series of annual rates.
        returns_index: Return dates to which a financing Series is aligned.
        periods_per_year: Annualization factor used for periodic conversion.

    Returns:
        Constant periodic rate or a Series aligned to returns_index.

    Raises:
        ValueError: If a scalar rate is not finite and real, or if a Series contains an
            invalid observed value, an incompatible date axis, ``NaT``, or duplicate dates.
    """
    if isinstance(financing_rate, pd.Series):
        # Reject undefined or incompatible chronology before point-in-time alignment.
        financing_index = financing_rate.index
        if (not isinstance(returns_index, pd.DatetimeIndex)
                or not isinstance(financing_index, pd.DatetimeIndex)):
            raise ValueError(
                "returns and financing_rate must use DatetimeIndex "
                "when financing_rate is a Series"
            )
        if returns_index.hasnans or financing_index.hasnans:
            raise ValueError("returns and financing_rate indexes must not contain NaT")
        if not financing_rate.index.is_unique:
            raise ValueError("financing_rate index must not contain duplicate dates")
        if ((returns_index.tz is None)
                != (financing_index.tz is None)):
            raise ValueError(
                "returns and financing_rate indexes must both be "
                "timezone-naive or timezone-aware"
            )

        # Missing values remain unavailable; every observed rate must be finite and real.
        observed_financing = financing_rate.dropna()
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not isfinite(value)
            for value in observed_financing.array
        ):
            raise ValueError(
                "financing_rate Series must contain only finite real values "
                "or missing values"
            )

        financing_rate = financing_rate.sort_index()
        if financing_index.tz is not None:
            financing_rate = financing_rate.tz_convert(returns_index.tz)
        # the rate of the period (t-1, t] is the one known at the previous return date: align as
        # of each unique return date in chronological order, then lag one return date
        return_dates = pd.DatetimeIndex(returns_index.unique()).sort_values()
        known_at_start = financing_rate.reindex(return_dates, method='ffill').shift(1)
        if len(return_dates) > 0:
            earlier_quotes = financing_rate.loc[financing_rate.index < return_dates[0]]
            known_at_start.iloc[0] = earlier_quotes.iloc[-1] if len(earlier_quotes) > 0 else np.nan
        return known_at_start.reindex(returns_index) / periods_per_year

    # Reject invalid constants before they can silently produce non-finite returns.
    if (isinstance(financing_rate, (bool, np.bool_))
            or not isinstance(financing_rate, Real)
            or not isfinite(financing_rate)):
        raise ValueError(
            f"financing_rate must be a finite real number or a Series, got {financing_rate!r}"
        )
    return float(financing_rate) / periods_per_year


def delever_returns(returns: Union[pd.Series, pd.DataFrame],
                    leverage: float,
                    financing_rate: Union[float, pd.Series] = 0.0,
                    periods_per_year: int = None
                    ) -> Union[pd.Series, pd.DataFrame]:
    """Recover unlevered asset-level returns from levered portfolio returns.

    Inverts the standard constant-leverage identity:

        r_portfolio = (1 + L) * r_asset - L * r_financing

    to recover:

        r_asset = (r_portfolio + L * r_financing) / (1 + L)

    Useful for comparing levered vehicles (BDCs, levered ETFs like TQQQ, levered
    loan funds) to their unlevered analogues on a common-risk basis.

    Args:
        returns: Period returns of the levered portfolio (Series or DataFrame).
        leverage: Finite, nonnegative leverage ratio L (debt / equity). Booleans are invalid.
            For a 1.5x levered fund pass 0.5; for a 3x ETF pass 2.0; for the typical BDC at
            1.0x debt-to-equity pass 1.0.
        financing_rate: Annualised financing rate. Pass a finite real scalar for constant cost
            (e.g. risk-free rate as a crude proxy), or a Series indexed by date for
            time-varying financing (recommended for accuracy). Observed Series values must be
            finite and real; ordinary or nullable missing values remain unavailable. For nonzero
            leverage, both date axes must be ``DatetimeIndex`` objects without ``NaT`` and must
            both be timezone-naive or timezone-aware. Different aware zones align by absolute
            instant. Series observations are sorted chronologically; the period (t-1, t] is
            charged the rate known at the previous return date t-1, the latest quote dated on or
            before it, and the first return date the latest quote dated strictly before it
            (missing when there is none). Duplicate funding dates are invalid.
            Default 0.0 ignores financing — only correct if the portfolio earns the financing
            rate on its borrowed capital, which is rarely the case.
        periods_per_year: Strictly positive integer annualisation factor used to convert the
            financing rate to per-period. If None, inferred from the index frequency.

    Returns:
        De-levered returns matching the input shape and pandas labels. Zero leverage
        returns an independent copy, even when financing data is unavailable.

    Raises:
        ValueError: If leverage is not a finite nonnegative real scalar; if an explicit
            periods_per_year is not a positive integer; or, for nonzero leverage, if financing
            values or date axes violate the contract described above.

    Note:
        This assumes constant leverage and a single-tier financing structure. Real
        BDCs and levered funds have time-varying leverage, multiple debt tranches at
        different rates, and credit spreads above the risk-free rate. For a precise
        treatment, use the realised interest expense from filings rather than this
        approximation.

    Example:
        Recover asset returns from synthetic observed arithmetic returns, assuming
        debt/equity of 1 and a 6% annual financing cost on a 252-period basis.

        >>> from qis.datasets import generate_synthetic_prices
        >>> prices = generate_synthetic_prices(start='2024-01-02', end='2024-03-28')
        >>> observed = to_returns(prices['SEQ_US'], is_log_returns=False).dropna()
        >>> unlevered = delever_returns(observed, leverage=1.0,
        ...                            financing_rate=0.06, periods_per_year=252)
        >>> np.testing.assert_allclose(unlevered, (observed + 0.06 / 252) / 2)
    """
    # Validate explicit inputs before zero leverage can bypass an invalid annualization factor.
    _validate_leverage_parameters(leverage=leverage, periods_per_year=periods_per_year)

    # Preserve an exact identity before unavailable financing can propagate NaNs.
    if leverage == 0.0:
        return returns.copy()

    if periods_per_year is None:
        periods_per_year = int(round(infer_annualisation_factor_from_df(
            returns if isinstance(returns, pd.DataFrame) else returns.to_frame()
        )))

    # Apply the shared chronological funding contract before the inverse equation.
    rf_per_period = _get_periodic_financing_rate(financing_rate=financing_rate,
                                                 returns_index=returns.index,
                                                 periods_per_year=periods_per_year)

    if isinstance(returns, pd.DataFrame) and isinstance(rf_per_period, pd.Series):
        # Apply each financing observation across all assets on the same date.
        return returns.add(leverage * rf_per_period, axis=0) / (1.0 + leverage)

    # Restore the return label that Series alignment can otherwise discard.
    result = (returns + leverage * rf_per_period) / (1.0 + leverage)
    if isinstance(result, pd.Series) and isinstance(returns, pd.Series):
        result.name = returns.name
    return result


def lever_returns(returns: Union[pd.Series, pd.DataFrame],
                  leverage: float,
                  financing_rate: Union[float, pd.Series] = 0.0,
                  periods_per_year: int = None
                  ) -> Union[pd.Series, pd.DataFrame]:
    """Apply constant leverage to an unlevered asset return series.

    Forward direction of ``delever_returns``:

        r_portfolio = (1 + L) * r_asset - L * r_financing

    Useful for stress-testing unlevered strategies under hypothetical leverage,
    or for comparing managed-account performance against a levered benchmark.

    Args:
        returns: Period returns of the unlevered asset (Series or DataFrame).
        leverage: Finite, nonnegative leverage ratio L (debt / equity). Booleans are invalid.
        financing_rate: Annualised financing rate. A scalar must be finite and real. Observed
            Series values must be finite and real; ordinary or nullable missing values remain
            unavailable. For nonzero leverage, both date axes must be ``DatetimeIndex`` objects
            without ``NaT`` and must both be timezone-naive or timezone-aware. Different aware
            zones align by absolute instant. Series observations are sorted chronologically; the
            period (t-1, t] is charged the rate known at the previous return date t-1, the latest
            quote dated on or before it, and the first return date the latest quote dated strictly
            before it (missing when there is none). Duplicate funding dates are invalid.
        periods_per_year: Strictly positive integer annualisation factor. If None, inferred from
            the index.

    Returns:
        Levered returns matching the input shape and pandas labels. Zero leverage
        returns an independent copy, even when financing data is unavailable.

    Raises:
        ValueError: If leverage is not a finite nonnegative real scalar; if an explicit
            periods_per_year is not a positive integer; or, for nonzero leverage, if financing
            values or date axes violate the contract described above.

    Example:
        Apply debt/equity of 1 to synthetic arithmetic returns, with a 6% annual
        financing cost on a 252-period basis.

        >>> from qis.datasets import generate_synthetic_prices
        >>> prices = generate_synthetic_prices(start='2024-01-02', end='2024-03-28')
        >>> asset_returns = to_returns(prices['SEQ_US'], is_log_returns=False).dropna()
        >>> levered = lever_returns(asset_returns, leverage=1.0,
        ...                         financing_rate=0.06, periods_per_year=252)
        >>> np.testing.assert_allclose(levered, 2 * asset_returns - 0.06 / 252)
    """
    # Validate explicit inputs before zero leverage can bypass an invalid annualization factor.
    _validate_leverage_parameters(leverage=leverage, periods_per_year=periods_per_year)

    # Preserve an exact identity before unavailable financing can propagate NaNs.
    if leverage == 0.0:
        return returns.copy()

    if periods_per_year is None:
        periods_per_year = int(round(infer_annualisation_factor_from_df(
            returns if isinstance(returns, pd.DataFrame) else returns.to_frame()
        )))

    # Apply the shared chronological funding contract before the forward equation.
    rf_per_period = _get_periodic_financing_rate(financing_rate=financing_rate,
                                                 returns_index=returns.index,
                                                 periods_per_year=periods_per_year)

    if isinstance(returns, pd.DataFrame) and isinstance(rf_per_period, pd.Series):
        # Apply each financing observation across all assets on the same date.
        return ((1.0 + leverage) * returns).sub(leverage * rf_per_period, axis=0)

    # Restore the return label that Series alignment can otherwise discard.
    result = (1.0 + leverage) * returns - leverage * rf_per_period
    if isinstance(result, pd.Series) and isinstance(returns, pd.Series):
        result.name = returns.name
    return result


def implied_leverage(levered_returns: Union[pd.Series, pd.DataFrame],
                     unlevered_returns: pd.Series,
                     ) -> Union[float, pd.Series]:
    """Estimate the implicit leverage ratio between two return series via OLS.

    Regresses levered returns on unlevered returns and extracts the slope, which
    under the constant-leverage model equals (1 + L). Useful for inferring the
    effective leverage of a vehicle when not explicitly disclosed.

    Args:
        levered_returns: Returns of the levered vehicle (Series or DataFrame).
        unlevered_returns: Returns of the unlevered analogue (Series).

    Returns:
        Implied leverage ratio L = slope - 1. For Series input, returns a float;
        for DataFrame input, returns a Series indexed by column name.

    Note:
        The estimate is contaminated by any non-leverage differences between the
        two vehicles (security selection, sector tilts, financing spread). Use
        with caution and only when both vehicles target the same underlying exposure.

    Example:
        Estimate the known debt/equity ratio of a synthetic levered series.

        >>> from qis.datasets import generate_synthetic_prices
        >>> prices = generate_synthetic_prices(start='2024-01-02', end='2024-03-28')
        >>> asset_returns = to_returns(prices['SEQ_US'], is_log_returns=False).dropna()
        >>> levered = 2 * asset_returns - 0.06 / 252
        >>> L = implied_leverage(levered, asset_returns)
        >>> print(f"Implied leverage: {L:.2f}x")
        Implied leverage: 1.00x
    """
    if isinstance(levered_returns, pd.Series):
        joint = pd.concat([levered_returns, unlevered_returns], axis=1, sort=True).dropna()
        joint.columns = ['y', 'x']
        if len(joint) < 10:
            return np.nan
        slope = np.cov(joint['x'], joint['y'], ddof=1)[0, 1] / np.var(joint['x'], ddof=1)
        return float(slope - 1.0)

    if isinstance(levered_returns, pd.DataFrame):
        return pd.Series(
            {col: implied_leverage(levered_returns[col], unlevered_returns)
             for col in levered_returns.columns},
            name='implied_leverage',
        )

    raise TypeError(f"levered_returns must be Series or DataFrame, got {type(levered_returns)}")


def to_quarterly_returns(returns: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """Compound returns to quarter-end via NAV round-trip.

    Masks any trailing partial quarter — i.e., a quarter whose end-of-quarter
    date falls in a calendar month later than the input's last observed
    month. This matters at the current quarter boundary where monthly-
    reporting funds have posted Jan/Feb returns but not yet the full Q1 —
    without this drop, the resample would forward-fill a 2-month return as
    if it were a 3-month return.

    The completeness check uses calendar months, not exact QE timestamps, so
    weekly (W-FRI) and business-month-end series compound correctly even
    though their stamps don't land on calendar QE. (A previous implementation
    used ``returns.reindex(QE).notna()``, which silently masked the entire
    output for any input whose stamps did not align with calendar QE.)

    Used uniformly across all funds for schema consistency; for series that
    are already quarterly, this is effectively identity (single-obs quarters
    compound to themselves).
    """
    q_returns = to_returns(returns_to_nav(returns), freq='QE')

    # Per column, find the last observed month-end. A quarter ending at QE
    # is complete iff the input has at least one non-NaN observation in
    # that quarter's last calendar month — equivalently,
    # QE <= (last_dt rounded forward to month-end).
    def _last_complete_month_end(s):
        clean = s.dropna()
        if clean.empty:
            return None
        return clean.index.max() + pd.offsets.MonthEnd(0)

    if isinstance(returns, pd.Series):
        last_me = _last_complete_month_end(returns)
        if last_me is None:
            q_returns[:] = float('nan')
        else:
            q_returns = q_returns.where(q_returns.index <= last_me, other=float('nan'))
    else:  # DataFrame — compute per column to handle ragged end dates
        for col in returns.columns:
            last_me = _last_complete_month_end(returns[col])
            if last_me is None:
                q_returns[col] = float('nan')
            else:
                q_returns.loc[q_returns.index > last_me, col] = float('nan')

    return q_returns
