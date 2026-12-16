"""
weights and prices in, a ``PortfolioData`` out: the total-return simulation of a rebalanced
portfolio.

``backtest_model_portfolio`` is the entry point and the only one most callers need. It accepts
target weights as a Dict, Series or DataFrame - aligned to ``prices.columns`` by name - or as a
list or array, which is positional. A fixed weight vector is applied on the calendar anchor in
``rebalancing_freq``; a DataFrame of weights supplies its own dates, is ordered chronologically,
and ignores the anchor.

The simulation holds units between rebalancings, not weights. Units are set at a rebalancing as
u_t = nav_t w_t / p_t and held until the next one, so realised weights drift with prices and the
reported turnover is what was actually traded. A weighted average of instrument returns is a
different number, and the difference is exactly this drift.

Costs are proportional to traded notional, in fractional units:

    cost_t = c_t p_t |Δu_t|,   c in fractional units: c = 0.0010 is 10 bp

The same formula applies when the opening target is traded on the first price date.
``rebalancing_costs`` takes a float applying everywhere, a Series indexed by ticker for a
per-instrument cost constant in time, or a (t, n) DataFrame of dates x tickers, forward filled
onto the price dates so a schedule stated on era boundaries applies from each boundary onward.
Dates before the first schedule row are costless. A date-indexed Series is rejected as
ambiguous. ``funding_rate`` accrues on the cash balance, ``management_fee`` on nav and
``instruments_carry`` per instrument, all annualised and converted to the price grid. Cash held
over (t-1, t] earns the funding rate known at the previous price date t-1, the convention of
``qis.compute_excess_returns``; carry uses the latest quote on or before t.

``weight_implementation_lag`` is a non-negative integer selecting the entry price for the units and
nothing else: the weight observed at t is traded at the price ``weight_implementation_lag``
observations of the price index later. It does not shift, resample or otherwise touch prices, so
instrument returns are the same under any lag.

Caller-owned dated inputs are never modified. Prices and dated schedules are ordered
chronologically on local copies, and the price index must contain unique, non-missing timestamps.
Missing quotes retain held units at the last observed valuation mark, with a warning. They
never enable trades: even a zero target cannot liquidate an unquoted holding. An unheld asset
without a quote stays unheld, leaving its allocation in cash. Available targets still use full
marked nav, without redistribution or a cash constraint. Supply explicit settlement prices and
exit targets for terminal events; a missing quote alone is neither a loss nor a liquidation.

``backtest_rebalanced_portfolio`` is the numba kernel underneath: a genuine recursion in nav and
cash balance, which is why it is not vectorized. Rolling an optimisation through time is
``optimalportfolios``; the reporting of what comes out is ``qis/portfolio/reports/``.
"""

# packages
from numbers import Integral
import warnings
import numpy as np
import pandas as pd
from numba import njit
from typing import Union, Dict, Tuple, List, Optional
# qis
from qis.utils.dates import generate_rebalancing_indicators, set_rebalancing_timeindex_on_given_timeindex
from qis.utils.df_freq import validate_calendar_index
from qis.utils.df_ops import multiply_df_by_dt
from qis.utils.df_to_weights import align_weights_to_columns
from qis.utils.np_ops import repeat_by_columns, repeat_by_rows
from qis.utils.struct_ops import assert_list_subset
from qis.portfolio.portfolio_data import PortfolioData


_NULLABLE_FLOATS = (pd.Float32Dtype, pd.Float64Dtype)
_PANEL_FLOATS = (np.dtype('float32'), np.dtype('float64'), pd.Float32Dtype(), pd.Float64Dtype())


def _backtest_panel_values(panel: Union[pd.DataFrame, pd.Series]) -> np.ndarray:
    """Export nullable floating panels with NumPy NaNs and their common precision."""
    if isinstance(panel, pd.DataFrame):
        dtypes = panel.dtypes
        if any(isinstance(dtype, _NULLABLE_FLOATS) for dtype in dtypes) and all(
                dtype in _PANEL_FLOATS for dtype in dtypes):
            numpy_dtypes = [getattr(dtype, 'numpy_dtype', dtype) for dtype in dtypes]
            common_dtype = np.result_type(*numpy_dtypes)
            return panel.to_numpy(dtype=common_dtype, na_value=np.nan)
    return panel.to_numpy()


def backtest_model_portfolio(prices: pd.DataFrame,
                             weights: Union[Dict[str, float], List[float], np.ndarray, pd.DataFrame, pd.Series],
                             rebalancing_freq: Optional[str] = 'QE',
                             initial_nav: float = 100,
                             funding_rate: pd.Series = None,  # annualised on positive / negative cash balances
                             management_fee: float = None,  # annualised
                             instruments_carry: pd.DataFrame = None,  # on nav
                             rebalancing_costs: Union[float, pd.Series, pd.DataFrame] = None,
                             weight_implementation_lag: Optional[int] = None,  # applies for weight is pd.Dataframe
                             constant_trade_level: float = None,
                             is_rebalanced_at_first_date: bool = False,
                             ticker: str = 'Portfolio'  # default ticker
                             ) -> PortfolioData:
    """
    simulate a rebalanced portfolio from prices and target weights.

    The simulation holds units, not weights: target weights are converted to units at each
    rebalancing and held until the next one, so the realised weights drift with prices in
    between and reported turnover is the turnover actually traded. ``PortfolioData.weights``
    returns those realised weights, not the targets.

    Args:
        prices: instrument prices, columns are tickers. Costs, carry and fees are applied on
            this grid. A nonempty input must use a ``DatetimeIndex`` with unique, non-missing
            timestamps. Float32 prices and pandas nullable Float32/Float64 panels are supported.
            Rows are ordered chronologically on a local copy before any portfolio
            state is constructed; the caller-owned object is not modified. Missing quotes use
            the last observed price for valuation and carry only; existing units cannot trade
            until a quoted rebalance. Leading missing prices never create positions
        weights: target weights. A Dict or pd.DataFrame is safest, since both are aligned to
            ``prices.columns`` by name; a list or array is positional and must match the
            column count. A fixed weight vector is applied at every date in
            ``rebalancing_freq``; a pd.DataFrame supplies its own rebalancing dates, which are
            ordered chronologically before validation and execution, and
            ``rebalancing_freq`` is then ignored. Dated panels support nullable Float32/Float64.
            The caller-owned object is not modified
        rebalancing_freq: calendar anchor for rebalancing when ``weights`` is a fixed vector,
            passed to :func:`generate_rebalancing_indicators`
        initial_nav: starting nav
        funding_rate: annualised rate applied to positive and negative cash balances. Dated rows
            are ordered chronologically on a local copy before alignment to ``prices``. The cash
            balance held over (t-1, t] earns the latest quote on or before the price date t-1
            times the ACT/365 fraction of the period, as ``qis.compute_excess_returns`` charges;
            a period with no quote known at its start leaves the nav missing, with a warning
        management_fee: annualised fee accrued on nav
        instruments_carry: per-instrument carry, expressed on nav. Complete panels with unique
            ticker columns are aligned to ``prices.columns`` by name. Dated rows are ordered
            chronologically on a local copy before alignment to ``prices``. Carry panels
            support nullable Float32/Float64
        rebalancing_costs: proportional cost on traded notional, fractional units (0.0010 is
            10 bp). A float applies to every instrument and date; a Series indexed by ticker
            is per-instrument and constant in time; a DataFrame of dates x tickers is
            reindexed to ``prices`` dates taking the last schedule row at or before each
            date, so a cost schedule stated on era boundaries applies from each boundary
            onward. Numeric pandas extension dtypes are accepted. Costs are read at every trade
            date, including an opening trade on the first price date; dates before the first
            schedule row are costless
        weight_implementation_lag: non-negative integer observations of the price index between a
            weight being observed and traded, so 1 on a business-day panel trades the next
            business day. None means zero. It selects the entry price for the units only and
            leaves prices and instrument returns untouched. Applies only when ``weights`` is a
            pd.DataFrame, since a fixed vector has no signal date. A weight whose traded date would
            fall past the end of the price history is dropped with a warning
        constant_trade_level: size each rebalancing off this notional rather than off current
            nav, so trade size does not compound with performance
        is_rebalanced_at_first_date: rebalance on the first price date as well as on the
            schedule
        ticker: name carried on the resulting portfolio

    Returns:
        PortfolioData holding the nav, realised weights, units, instrument pnl and realised
        costs, including costs charged on an opening trade

    Raises:
        TypeError: if a nonempty ``prices`` input does not use a ``DatetimeIndex``
        ValueError: if ``prices`` is not a pd.DataFrame, if its nonempty date index contains
            ``NaT`` or duplicate timestamps, if the dated-weight implementation lag is neither
            None nor a non-negative integer, if a weight vector does not match the number of
            price columns, if the price history starts after the weights do, if two weight dates
            resolve to the same traded date on the price index, if no weight date is traded at
            all, if a ``rebalancing_costs`` DataFrame is missing a price column, or if a
            ``rebalancing_costs`` Series is indexed by dates rather than tickers
        NotImplementedError: if ``weights`` is of an unsupported type
    """
    if not isinstance(prices, pd.DataFrame):
        raise ValueError(f"prices type={type(prices)} must be pd.Dataframe")

    validate_calendar_index(prices, argument_name="prices")
    # Two state transitions at one timestamp have no unambiguous economic order.
    if prices.index.has_duplicates:
        raise ValueError("prices index must be unique")

    # Each row is a portfolio state transition, so all validation and dated companions must use
    # one chronological grid rather than the caller's physical row order.
    if not prices.index.is_monotonic_increasing:
        prices = prices.sort_index(kind="stable")

    # The lag applies only to dated schedules; validate it before mapping decision dates
    # onto the price index.
    lag = 0
    if isinstance(weights, pd.DataFrame) and weight_implementation_lag is not None:
        if (isinstance(weight_implementation_lag, (bool, np.bool_))
                or not isinstance(weight_implementation_lag, Integral)
                or weight_implementation_lag < 0):
            raise ValueError("weight_implementation_lag must be a non-negative integer or None, "
                             f"got {weight_implementation_lag!r}")
        lag = int(weight_implementation_lag)

    if isinstance(weights, pd.DataFrame):
        assert_list_subset(large_list=prices.columns.to_list(),
                              list_sample=weights.columns.to_list(),
                              message=f"weights columns must be aligned with price columns")
        # Trade flags are chronological, so keep their consumed targets and reported input
        # schedule in the same order without mutating the caller-owned DataFrame.
        weights = weights.sort_index()
        if prices.index[0] > weights.index[0]:
            raise ValueError(f"price dates {prices.index[0]} are after weights start date {weights.index[0]}")
        portfolio_weights = weights[prices.columns]  # alighn

        # implementation lag is only valid for quant-generated weights. It is counted in
        # observations of the price index, not calendar days: searchsorted places a weight date
        # on the first price date at or after it, and the lag then moves the trade that many
        # observations on. Weights are consumed one row per rebalancing flag, so two weight dates
        # resolving to the same traded date would shift every later row and is an error, not a
        # collapse
        traded_positions = prices.index.searchsorted(portfolio_weights.index) + lag
        is_traded = traded_positions <= len(prices.index) - 1
        if not np.any(is_traded):
            raise ValueError(f"no weight date is traded: every one of the {len(is_traded)} weight "
                             f"dates falls past the end of the price history at "
                             f"weight_implementation_lag={lag}")
        if not np.all(is_traded):
            warnings.warn(f"{int(np.sum(is_traded == False))} of {len(is_traded)} weight dates "
                          f"trade past the end of the price history at "
                          f"weight_implementation_lag={lag} and are dropped, the last traded "
                          f"weight date is {portfolio_weights.index[is_traded][-1]:%d%b%Y}",
                          UserWarning, stacklevel=2)
            portfolio_weights = portfolio_weights.loc[is_traded, :]
            traded_positions = traded_positions[is_traded]
        if len(np.unique(traded_positions)) != len(traded_positions):
            raise ValueError(f"{len(traded_positions)} weight dates resolve to "
                             f"{len(np.unique(traded_positions))} traded dates on the price index: "
                             f"weights are consumed one row per rebalancing, so the rows after the "
                             f"first collision would be applied at the wrong dates. The weights "
                             f"index must not be denser than the price index")
        traded_index = prices.index[traded_positions]
        is_rebalancing = set_rebalancing_timeindex_on_given_timeindex(given_index=prices.index,
                                                                         rebalancing_index=traded_index)
    else:
        weights = align_weights_to_columns(weights=weights, columns=prices.columns).to_numpy()

        is_rebalancing = generate_rebalancing_indicators(df=prices,
                                                            freq=rebalancing_freq,
                                                            include_start_date=is_rebalanced_at_first_date)

        portfolio_rebalance_dates = is_rebalancing[is_rebalancing == True]
        portfolio_weights = pd.DataFrame(data=repeat_by_rows(weights, n=len(portfolio_rebalance_dates)),
                                         index=portfolio_rebalance_dates,
                                         columns=prices.columns)

    # Check execution availability at the traded date, including any implementation lag.
    traded_dates = is_rebalancing[is_rebalancing == True].index
    target_values = _backtest_panel_values(portfolio_weights)
    is_weighted = ~np.isclose(np.nan_to_num(target_values), 0.0)
    is_unfunded = np.logical_and(prices.loc[traded_dates, :].isna().to_numpy(), is_weighted)
    if np.any(is_unfunded):
        unfunded = prices.columns[np.any(is_unfunded, axis=0)].to_list()
        first_unfunded = traded_dates[np.any(is_unfunded, axis=1)][0]
        warnings.warn(f"weighted instruments {unfunded} have no price on their traded date, first "
                      f"at {first_unfunded:%d%b%Y}: these legs are not traded. Existing units "
                      f"are retained; an allocation to an unheld asset stays in the cash balance",
                      UserWarning, stacklevel=2)

    # Sort dated funding and carry before multiply_df_by_dt forward-fills them onto the price grid.
    if funding_rate is not None:
        # Cash held over (t-1, t] earns the rate known at t-1 on the price grid, the convention
        # of compute_excess_returns; the quote dated t is not yet known when the period starts.
        funding_rate_dt = multiply_df_by_dt(
            df=funding_rate.sort_index(kind="stable"), dates=prices.index, lag=1
        )
        is_unfunded_period = funding_rate_dt.iloc[1:].isna()
        if np.any(is_unfunded_period):
            first_unfunded = funding_rate_dt.index[1:][is_unfunded_period.to_numpy()][0]
            warnings.warn(f"funding_rate has no quote known at the start of the period ending "
                          f"{first_unfunded:%d%b%Y}: the cash accrual and the nav are missing "
                          f"from that date. Supply funding quotes from the first price date",
                          UserWarning, stacklevel=2)
    else:
        funding_rate_dt = pd.Series(0.0, index=prices.index)

    if management_fee is not None:
        management_fee_dt = multiply_df_by_dt(df=pd.Series(management_fee, index=prices.index), dates=prices.index, lag=0)
    else:
        management_fee_dt = pd.Series(0.0, index=prices.index)

    if instruments_carry is not None:
        # The kernel pairs rates with prices positionally after ticker labels are stripped.
        # Only complete, unique panels define a name mapping; keep legacy schemas untouched.
        if (isinstance(instruments_carry, pd.DataFrame)
                and prices.columns.is_unique and instruments_carry.columns.is_unique
                and len(instruments_carry.columns) == len(prices.columns)
                and prices.columns.isin(instruments_carry.columns).all()):
            instruments_carry = instruments_carry.loc[:, prices.columns]
        instruments_carry_dt = multiply_df_by_dt(
            df=instruments_carry.sort_index(kind="stable"), dates=prices.index, lag=0
        )
    else:
        instruments_carry_dt = pd.Series(0.0, index=prices.index)

    if rebalancing_costs is not None:
        if isinstance(rebalancing_costs, pd.DataFrame):
            missing_columns = prices.columns.difference(rebalancing_costs.columns)
            if len(missing_columns) > 0:
                raise ValueError(f"rebalancing_costs is missing price columns "
                                 f"{list(missing_columns)}")
            rebalancing_costs = rebalancing_costs.sort_index().reindex(index=prices.index,
                                                                       method='ffill')
            # Nullable DataFrame columns otherwise combine into an object array Numba cannot type.
            rebalancing_costs = rebalancing_costs[prices.columns].fillna(0.0).to_numpy(dtype=float)
        elif isinstance(rebalancing_costs, pd.Series):
            if isinstance(rebalancing_costs.index, pd.DatetimeIndex):
                raise ValueError("a date-indexed rebalancing_costs Series is ambiguous: "
                                 "pass a DataFrame of dates x tickers")
            costs_vector = rebalancing_costs[prices.columns].to_numpy()
            rebalancing_costs = np.tile(costs_vector, (len(prices.index), 1))
        else:
            rebalancing_costs = np.full((len(prices.index), len(prices.columns)),
                                        float(rebalancing_costs))

    working_prices = prices
    price_dtypes = prices.dtypes
    # Marks, held units, and costs share the price array's dtype in the compiled recurrence.
    if all(dtype in _PANEL_FLOATS for dtype in price_dtypes) and (
            any(isinstance(dtype, _NULLABLE_FLOATS) for dtype in price_dtypes)
            or all(dtype == np.dtype('float32') for dtype in price_dtypes)):
        working_prices = pd.DataFrame(prices.to_numpy(dtype=float, na_value=np.nan),
                                      index=prices.index, columns=prices.columns, copy=False)

    nav, units, effective_weights, realized_costs = backtest_rebalanced_portfolio(
        prices=working_prices.to_numpy(),
        weights=target_values,
        is_rebalancing=is_rebalancing.to_numpy(),
        funding_rate_dt=funding_rate_dt.to_numpy(),
        management_fee_dt=management_fee_dt.to_numpy(),
        instruments_carry_dt=_backtest_panel_values(instruments_carry_dt),
        initial_nav=initial_nav,
        constant_trade_level=constant_trade_level,
        rebalancing_costs=rebalancing_costs,
    )

    portfolio_nav = pd.Series(nav, index=prices.index)
    if ticker is not None:
        portfolio_nav = portfolio_nav.rename(ticker)

    stale_holdings = prices.isna().to_numpy() & (units != 0.0)
    if np.any(stale_holdings):
        stale = prices.columns[np.any(stale_holdings, axis=0)].to_list()
        first_stale = prices.index[np.any(stale_holdings, axis=1)][0]
        warnings.warn(f"held instruments {stale} have missing quotes, first at "
                      f"{first_stale:%d%b%Y}: using the last observed price for valuation only; "
                      f"units are retained without trading. Supply explicit settlement prices "
                      f"and exit targets for terminal events",
                      UserWarning, stacklevel=2)

    # Attribute the whole resumed price move to the units held through the gap. Keep the raw
    # execution panel in PortfolioData so missing quotes remain visible to callers.
    portfolio_units = pd.DataFrame(units, index=prices.index, columns=prices.columns)
    instrument_pnl = (working_prices.ffill().diff().multiply(portfolio_units.shift(1))
                      .divide(portfolio_nav.shift(1), axis=0).fillna(0.0))
    output_portfolio_data = PortfolioData(nav=portfolio_nav,
                                          units=portfolio_units,
                                          weights=pd.DataFrame(effective_weights, index=prices.index, columns=prices.columns),
                                          input_weights=weights,
                                          is_rebalancing=is_rebalancing,
                                          prices=prices,
                                          instrument_pnl=instrument_pnl,
                                          realized_costs=pd.DataFrame(realized_costs, index=prices.index, columns=prices.columns),
                                          ticker=ticker)

    return output_portfolio_data


@njit
def backtest_rebalanced_portfolio(prices: np.ndarray,
                                  weights: np.ndarray,
                                  is_rebalancing: np.ndarray,
                                  funding_rate_dt: np.ndarray = None,
                                  management_fee_dt: np.ndarray = None,
                                  instruments_carry_dt: np.ndarray = None,
                                  initial_nav: float = 100.0,
                                  constant_trade_level: float = None,
                                  rebalancing_costs: np.ndarray = None  # (t, n) proportional costs
                                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    path-dependent portfolio simulation kernel.

    The numba layer under :func:`backtest_model_portfolio`. Between rebalancings it holds
    units fixed and lets nav follow prices, so the effective weights it returns are those
    implied by the held units rather than the targets. This is a genuine recursion — each
    step depends on the previous nav and cash balance — which is why it is not vectorized.

    Args:
        prices: execution price panel, shape (t, n), time along the first axis. NaNs retain
            existing units and use the last observed mark for nav, carry and effective weights
        weights: target weights, shape (num_rebalancings, n), one row consumed per True in
            ``is_rebalancing``
        is_rebalancing: boolean flag per date, shape (t,)
        funding_rate_dt: per-period funding rate on the cash balance, shape (t,); zeros when
            None
        management_fee_dt: per-period fee on nav, shape (t,); zeros when None
        instruments_carry_dt: per-period carry per instrument, shape (t, n)
        initial_nav: starting nav
        constant_trade_level: size trades off this notional instead of current nav
        rebalancing_costs: proportional costs on traded notional, shape (t, n); the wrapper
            broadcasts the scalar and per-instrument forms to this shape. Costs apply to an
            opening trade as well as later trades; None trades costless

    Returns:
        (nav, units, effective_weights, realized_costs), with opening-trade costs recorded at
        index zero

    Raises:
        ValueError: if ``prices`` and ``is_rebalancing`` disagree on length, or if ``weights``
            and ``prices`` disagree on the number of instruments
    """
    if prices.shape[0] != is_rebalancing.shape[0]:
        raise ValueError(f"prices.shape[0] != is_rebalancing.shape[0]")
    if weights.shape[1] != prices.shape[1]:
        raise ValueError(f"weights.shape[1] != prices.shape[1]")

    if funding_rate_dt is None:
        funding_rate_dt = np.zeros(prices.shape[0])

    if management_fee_dt is None:
        management_fee_dt = np.zeros(prices.shape[0])

    # initialize
    current_rebalancing_idx = 0
    units = np.zeros_like(prices)
    realized_costs = np.zeros_like(prices)
    nav = np.zeros(prices.shape[0])
    cash_balances = np.zeros(prices.shape[0])
    valuation_prices = np.zeros_like(prices)

    # build initial portfolio
    current_prices = prices[0, :]
    # Before the first quote units are zero; the zero mark never permits execution.
    valuation_prices[0, :] = np.where(np.isnan(current_prices), 0.0, current_prices)
    if is_rebalancing[0]:
        if constant_trade_level is not None:
            current_units = (constant_trade_level * weights[current_rebalancing_idx]) / current_prices
        else:
            current_units = (initial_nav * weights[current_rebalancing_idx]) / current_prices

        current_units[np.isnan(current_units)] = 0
        current_cash_balance = initial_nav - np.nansum(current_units * current_prices)
        if rebalancing_costs is not None:
            # Opening targets are real trades; charge their executable absolute notionals.
            realized_costs_t = rebalancing_costs[0, :] * current_prices * np.abs(current_units)
            realized_costs_t[np.isnan(current_prices)] = 0.0
            realized_costs[0, :] = realized_costs_t
            current_cash_balance -= np.nansum(realized_costs_t)
        current_rebalancing_idx += 1
    else:
        current_units = np.zeros(prices.shape[1])
        current_cash_balance = initial_nav
    units[0, :] = current_units
    nav[0] = np.nansum(current_units * valuation_prices[0]) + current_cash_balance
    cash_balances[0] = current_cash_balance

    # loop over t
    for t in np.arange(1, prices.shape[0]):
        current_units = units[t - 1]
        current_prices = prices[t, :]
        missing_quote = np.isnan(current_prices)
        valuation_prices[t, :] = np.where(missing_quote, valuation_prices[t - 1], current_prices)
        current_marks = valuation_prices[t]
        management_fee = management_fee_dt[t]*nav[t-1]
        current_cash_balance = cash_balances[t-1] * (1.0 + funding_rate_dt[t]) - management_fee

        if instruments_carry_dt is not None:
            carry = np.nansum(current_units * current_marks * instruments_carry_dt[t])
            current_cash_balance += carry

        if is_rebalancing[t]:
            if constant_trade_level:
                current_nav0 = constant_trade_level
            else:
                current_nav0 = np.nansum(current_units * current_marks) + current_cash_balance
            current_units = (current_nav0 * weights[current_rebalancing_idx]) / current_prices
            current_units[np.isnan(current_units)] = 0
            current_units[missing_quote] = units[t - 1][missing_quote]
            units_change = current_units - units[t-1]
            change_in_cash = -np.nansum(units_change*current_prices)
            if rebalancing_costs is not None:
                realized_costs_t = rebalancing_costs[t, :]*current_prices*np.abs(units_change)
                realized_costs_t[missing_quote] = 0.0
                realized_costs[t, :] = realized_costs_t
                change_in_cash -= np.nansum(realized_costs_t)
            current_cash_balance = current_cash_balance + change_in_cash
            current_rebalancing_idx += 1

        # store
        units[t, :] = current_units
        nav[t] = np.nansum(current_units * current_marks) + current_cash_balance
        cash_balances[t] = current_cash_balance

    effective_weights = np.divide(units * valuation_prices,
                                  repeat_by_columns(a=nav, n=prices.shape[1]))

    return nav, units, effective_weights, realized_costs
