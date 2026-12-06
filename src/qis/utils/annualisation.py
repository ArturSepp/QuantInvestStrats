"""
annualisation factors: periods per year for a pandas frequency string or a data index.

``get_annualization_factor`` maps a frequency to periods per year, handling multipliers and
anchors ('2W' -> 26, 'QE-DEC' -> 4) and falling back to a regex parse, with a UserWarning and a
factor of 1.0 for a string it cannot read. Business month- and quarter-end aliases share their
calendar counterparts' factors, while semi-month start and end aliases use 24 periods per year.
'D' is 365 always, 'B' is ``default_trading_days`` (252 by default), and ``is_calendar=True`` moves
the business-day family to 365. Intraday aliases use 24 clock hours within each selected active day;
they do not infer an exchange session.
``get_annualisation_conversion_factor`` is the ratio of two such factors.

Two inference paths differ on an irregular index. ``infer_annualisation_factor_from_df`` prefers
valid semi-month metadata because a short sample can resemble a fixed-day cadence and a longer
sample's alternating spacing cannot be inferred; it warns then returns ``BUS_DAYS_PER_YEAR`` when
neither metadata nor inference identifies the frequency.
``infer_data_periods_per_year`` instead classifies the median spacing into the tiers
260 / 52 / 12 / 4 / 1, so holidays and weekends do not push monthly data into the daily tier.
"""
from __future__ import annotations

import warnings
import re
import pandas as pd
from qis.utils._pandas_compat import infer_freq as _infer_freq
from typing import Union

BUS_DAYS_PER_YEAR = 252  # applied for volatility normalization
WEEK_DAYS_PER_YEAR = 260  # calendar days excluding weekends in a year
CALENDAR_DAYS_PER_YEAR = 365
CALENDAR_DAYS_IN_MONTH = 30
CALENDAR_DAYS_PER_YEAR_SHARPE = 365.25  # for total return computations for Sharpe
DEFAULT_TRADING_YEAR_DAYS = 252  # How mny trading days we assume per year, see
_SEMI_MONTH_FREQUENCY = re.compile(r'^(?:\d+)?SM[ES](?:-\d+)?$', re.IGNORECASE)


def get_annualization_factor(freq: str,
                             is_calendar: bool = False,
                             default_trading_days: int = BUS_DAYS_PER_YEAR
                             ) -> float:
    """
    Calculate annualization factor from pandas frequency string.
    Handles various frequency formats including multipliers and anchors.

    Args:
        freq: Pandas frequency string (e.g., 'D', 'W-FRI', 'SME-15', '2ME', '2BME',
            'QE-DEC', 'BQE')
        is_calendar: If True, use 365 active days; otherwise use ``default_trading_days``.
            Intraday frequencies use 24 clock hours within each selected active day.
        default_trading_days: Active days per year outside calendar mode. This does not imply an
            exchange-specific intraday session length.

    Returns:
        Annualization factor (number of periods per year)

    Examples:
        >>> get_annualization_factor('D', is_calendar=True)
        365.0
        >>> get_annualization_factor('B')
        252
        >>> get_annualization_factor('W-FRI')
        52.0
        >>> get_annualization_factor('2W')
        26.0
        >>> get_annualization_factor('ME')
        12.0
        >>> get_annualization_factor('QE-DEC')
        4.0
        >>> get_annualization_factor('3ME')
        4.0
        >>> get_annualization_factor('3QE')
        1.3333333333333333
    """
    an_days = 365.0 if is_calendar else default_trading_days
    semi_month_match = _SEMI_MONTH_FREQUENCY.fullmatch(freq)
    if semi_month_match is not None:
        try:
            semi_month_offset = pd.tseries.frequencies.to_offset(freq.upper())
        except ValueError:
            semi_month_offset = None
        if semi_month_offset is not None and semi_month_offset.n > 0:
            return 24.0 / semi_month_offset.n

    # Intraday frequencies. Note: '1M'/'5M' as minute aliases collided with monthly
    # under pandas < 2.2 and have been replaced by 'min'/'5min' in pandas 3.0.
    if freq in ['1min', 'min', 'T']:
        return an_days * 24.0 * 60.0
    elif freq in ['5min', '5T']:
        return an_days * 24.0 * 12.0
    elif freq in ['15min', '15T']:
        return an_days * 24.0 * 4.0
    elif freq in ['h', 'H']:  # hourly
        return an_days * 24.0

    # Daily frequencies
    elif freq in ['D']:  # Calendar days - always 365
        return 365.0
    elif freq in ['B', 'C']:  # Business days
        return an_days

    # Weekly frequencies
    elif freq in ['W', 'W-MON', 'W-TUE', 'W-WED', 'W-THU', 'W-FRI', 'W-SAT', 'W-SUN', 'WE']:
        return 52.0
    elif freq in ['SM', '2W', '2W-MON', '2W-TUE', '2W-WED', '2W-THU', '2W-FRI', '2W-SAT', '2W-SUN']:
        return 26.0
    elif freq in ['3W', '3W-MON', '3W-TUE', '3W-WED', '3W-THU', '3W-FRI', '3W-SAT', '3W-SUN']:
        return 17.33
    elif freq in ['4W', '4W-MON', '4W-TUE', '4W-WED', '4W-THU', '4W-FRI', '4W-SAT', '4W-SUN']:
        return 13.0

    # Monthly frequencies
    # 'M' removed in pandas 3.0; kept here only for back-compat with 2.x callers.
    elif freq in ['ME', 'M', 'BM', 'MS', 'BMS', 'BME']:
        return 12.0
    elif freq in ['2M', '2ME', '2BM', '2MS', '2BMS']:
        return 6.0
    # Week-of-month / last-week-of-month anchored offsets (e.g. 'WOM-2WED' = 2nd Wednesday
    # of each month, 'LWOM-FRI' = last Friday): monthly cadence. Handled explicitly because
    # the generic regex below cannot parse the week-number in the anchor (the '2' in 'WOM-2WED').
    elif freq.upper().startswith('WOM-') or freq.upper().startswith('LWOM-'):
        return 12.0

    # Quarterly frequencies
    elif freq in ['QE', 'Q', 'DQ', 'BQ', 'QS', 'BQS', 'QE-DEC', 'QE-JAN', 'QE-FEB', 'Q-DEC']:
        return 4.0
    elif freq in ['2Q', '2QE', '2BQ', '2QS', '2BQS']:
        return 2.0
    elif freq in ['3Q', '3QE', '3BQ', '3QS', '3BQS']:
        return 4.0 / 3.0  # four quarters per year / three quarters per observation

    # Annual frequencies
    elif freq in ['YE', 'Y', 'A', 'BA', 'AS', 'YS', 'BAS']:
        return 1.0

    # Parse frequency string with regex for generic cases
    else:
        match = re.match(r'^(\d+)?([A-Z]+)(?:-[A-Z]+)?$', freq.upper())

        if not match:
            warnings.warn(
                f"Unknown frequency '{freq}'. Using annualization factor of 1.0.",
                UserWarning,
                stacklevel=2
            )
            return 1.0

        multiplier_str, base_freq = match.groups()
        multiplier = int(multiplier_str) if multiplier_str else 1

        # Base factors for generic parsing
        freq_to_annual = {
            'D': 365.0,
            'B': an_days,
            'W': 52.0,
            'WE': 52.0,
            'ME': 12.0,
            'M': 12.0,
            'MS': 12.0,
            'BM': 12.0,
            'BMS': 12.0,
            'BME': 12.0,
            'QE': 4.0,
            'Q': 4.0,
            'QS': 4.0,
            'BQ': 4.0,
            'BQS': 4.0,
            'BQE': 4.0,
            'YE': 1.0,
            'Y': 1.0,
            'A': 1.0,
            'YS': 1.0,
            'AS': 1.0,
            'BA': 1.0,
            'BAS': 1.0,
            'H': an_days * 24.0,
            # Generic minute multipliers share the explicit aliases' clock-day basis.
            'T': an_days * 24.0 * 60.0,
            'MIN': an_days * 24.0 * 60.0,
        }

        if base_freq not in freq_to_annual:
            warnings.warn(
                f"Unknown base frequency '{base_freq}' (from '{freq}'). Using annualization factor of 1.0. "
                f"Supported frequencies: {', '.join(sorted(set(list(freq_to_annual.keys()) + ['SM', 'DQ'])))}",
                UserWarning,
                stacklevel=2
            )
            return 1.0

        base_factor = freq_to_annual[base_freq]
        return base_factor / multiplier


def infer_annualisation_factor_from_df(data: Union[pd.DataFrame, pd.Series]) -> float:
    """
    the number of periods per year implied by a frame's index frequency.

    The factor volatility is scaled by: 252 for business days (``BUS_DAYS_PER_YEAR``), 12 for
    month-ends, and so on, as returned by ``get_annualization_factor``. It is
    inferred rather than assumed, because getting it wrong rescales every reported volatility and
    Sharpe ratio silently.

    Args:
        data: frame or series with a date index. DatetimeIndex cadence is inferred in
            chronological order. Fewer than three observations cannot support an
            inference. Valid semi-month frequency metadata takes precedence because a short sample
            can resemble fixed-day data and its general cadence is not recoverable from spacing.

    Returns:
        periods per year. Falls back to the business-day count with a UserWarning when neither
        inference nor supported index metadata identifies the frequency
    """
    index = data.index
    if len(index) < 3:
        freq = None
    else:
        if isinstance(index, pd.DatetimeIndex) and not index.is_monotonic_increasing:
            index = index.sort_values()
        index_freq = getattr(index, 'freqstr', None)
        if index_freq is not None and _SEMI_MONTH_FREQUENCY.fullmatch(index_freq):
            try:
                semi_month_offset = pd.tseries.frequencies.to_offset(index_freq.upper())
            except ValueError:
                semi_month_offset = None
        else:
            semi_month_offset = None
        # A short semi-month sample can look like fixed-day data, so valid metadata comes first.
        if semi_month_offset is not None and semi_month_offset.n > 0:
            freq = index_freq
        else:
            freq = _infer_freq(index)

    if freq is None:
        warnings.warn(
            f"in infer_annualisation_factor_from_df: cannot infer {freq} - using {BUS_DAYS_PER_YEAR}\n data.index={data.index}",
            UserWarning,
            stacklevel=2
        )
        return BUS_DAYS_PER_YEAR
    alpha_an_factor = get_annualization_factor(freq=freq)
    return alpha_an_factor


def get_annualisation_conversion_factor(from_freq: str, to_freq: str) -> float:
    """
    Get factor to convert between pandas frequencies.

    Args:
        from_freq: Source frequency
        to_freq: Target frequency

    Returns:
        Conversion factor (multiply source data by this factor)

    Examples:
        >>> get_annualisation_conversion_factor('QE', 'ME')  # Quarterly to Monthly
        0.3333333333333333
        >>> get_annualisation_conversion_factor('ME', 'QE')  # Monthly to Quarterly
        3.0
        >>> get_annualisation_conversion_factor('B', 'ME')  # Business Daily to Monthly
        21.0
    """
    from_periods = get_annualization_factor(from_freq)
    to_periods = get_annualization_factor(to_freq)

    return from_periods / to_periods


# canonical periods-per-year tiers used to classify an *input data* index by median spacing
# and to build a display label. Keyed by tier so the same numbers drive both uses.
_TIER_FREQ_LABEL = {260.0: 'B', 52.0: 'W', 12.0: 'ME', 4.0: 'QE', 1.0: 'YE'}


def infer_data_periods_per_year(data: Union[pd.DataFrame, pd.Series, pd.DatetimeIndex]) -> float:
    """
    classify the native sampling frequency of a price/return index into a canonical
    periods-per-year tier (260 daily / 52 weekly / 12 monthly / 4 quarterly / 1 annual).

    Uses the *median* spacing between observations, so it is robust to holiday/weekend gaps
    where pd.infer_freq() returns None (unlike infer_annualisation_factor_from_df, which then
    silently falls back to BUS_DAYS_PER_YEAR and would treat monthly data as daily).
    """
    index = data.index if hasattr(data, 'index') else data
    index = pd.DatetimeIndex(index).dropna().sort_values()
    if len(index) < 3:
        raise ValueError("need at least 3 observations to infer the data sampling frequency")
    median_days = float(index.to_series().diff().dt.days.dropna().median())
    if median_days <= 3.0:
        return 260.0  # daily / business-daily (median weekday gap is 1, weekend bridges aside)
    if median_days <= 10.0:
        return 52.0  # weekly
    if median_days <= 45.0:
        return 12.0  # monthly
    if median_days <= 135.0:
        return 4.0  # quarterly
    return 1.0  # annual or coarser


def infer_data_frequency_label(data: Union[pd.DataFrame, pd.Series, pd.DatetimeIndex]) -> str:
    """
    best-effort pandas-style frequency label for display in panel titles.
    Prefers the exact pandas freq (e.g. 'B', 'W-WED') when the index is regular, otherwise
    falls back to the median-spacing tier label so a label is always shown.
    """
    index = pd.DatetimeIndex(data.index if hasattr(data, 'index') else data)
    freq = _infer_freq(index) if len(index) >= 3 else None
    if freq is not None:
        # drop the December/anchor suffix for quarterly/annual ('QE-DEC' -> 'QE') so the label
        # matches the un-anchored convention used elsewhere; keep weekly anchors ('W-WED').
        if freq[:1] in ('Q', 'Y', 'A') and '-' in freq:
            freq = freq.split('-')[0]
        return freq
    try:
        return _TIER_FREQ_LABEL.get(infer_data_periods_per_year(index), '')
    except ValueError:
        return ''
