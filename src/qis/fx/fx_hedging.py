"""
how much of a foreign-currency exposure to hedge, and what the hedge costs.

Stateless: plain pandas objects in, plain pandas objects out, no container to construct. The
single-pair functions work on Series and the panel functions on frames. The container that holds
the spot and rate panels is ``FxRatesData`` in ``qis/fx/fx_rates_data.py``, and the
report built on these numbers is ``qis/fx/reports/fx_hedging_report.py``.

A holding in a foreign asset earns three things - the local return, the FX return on the cross,
and the forward premium given up on whatever fraction is hedged:

    R_hedged = R_local (1 + R_fx) + (1 - h) R_fx - h f / (1 + f)

with h the opening-value hedge ratio and f the local-over-reference cash-growth ratio minus one.
Both h and f enter
lagged one period, so the return realised over [t-1, t] uses the hedge decided and the forward
contracted at t-1 - the construction carries no look-ahead. The first period is set to zero so
the nav starts at 1.0 rather than inheriting the lag's NaN. The cross-product term
R_local * R_fx is kept: a forward hedges opening principal, not subsequent asset gains.
All payoff arithmetic uses simple returns; log output is log1p of the completed payoff.

``compute_fx_optimal_hedge`` is the mean-variance choice of h. From an EWMA FX variance and the
beta of the local return on the FX return it builds (k = f / (1 + f))

    carry ratio = (annualised k / var_fx) / (2 λ),  Optimal h = 1 - carry ratio + β_fx

alongside the two reference ratios it is read against: ``Max Carry`` = 1 - carry ratio, the pure
carry tilt, and ``Beta Hedge`` = 1 + β_fx, which removes only the exposure the beta implies. All
three are clipped to ``min_max_hedge``, (0, 1) by default; λ is ``risk_aversion_lambda``, and a
larger λ tilts less on carry.

Also here: ``compute_local_and_fx_return`` for the two-leg decomposition,
``compute_fx_vol_beta`` for the EWMA inputs, ``get_aligned_fx_spots`` to attach the right spot
series to each instrument in a panel, and ``compute_futures_fx_adjusted_returns`` /
``compute_cash_fx_adjusted_returns`` - which differ because a futures position converts only its
pnl while a cash position converts its whole notional.
"""
from __future__ import annotations

from datetime import date, timedelta
import numpy as np
import pandas as pd
import qis as qis
from typing import Tuple, Union, Optional, Dict
from qis.perfstats.returns import _price_observation_mask


def compute_local_and_fx_return(asset_price_local_ccy: pd.Series,
                                local_to_reference_fx_rate: pd.Series,
                                freq: str = 'ME',
                                is_log_returns: bool = False,
                                ffill_nans: bool = True,
                                max_price_age: str | timedelta | pd.Series | None = None,
                                delisting_date: str | date | pd.Series | None = None
                                ) -> Tuple[pd.Series, pd.Series]:
    """Decompose an asset's reference-currency return into its local and FX legs.

    Resamples the local-currency asset price and the reference-per-local FX rate
    to ``freq``, takes returns of both, and returns them separately. The
    reference-currency total return of an unhedged position is recovered as
    ``local_return * (1 + fx_return) + fx_return`` for simple returns, or
    ``local_return + fx_return`` for log returns.
    ``compute_performance_of_local_ccy_asset_in_reference_ccy`` requests simple legs and
    takes ``log1p`` of the completed payoff when log output is requested.

    Args:
        asset_price_local_ccy: Asset price quoted in its local currency.
        local_to_reference_fx_rate: Units of reference currency per 1 unit of the
            local currency (e.g. ``FxRatesData.get_local_to_reference_fx_rate``).
        freq: Resampling frequency for the returns (e.g. ``'ME'``, ``'QE'``, ``'B'``).
        is_log_returns: If True compute log returns, otherwise simple returns.
        ffill_nans: Forward-fill missing prices and FX rates before sampling them at ``freq``.
            False keeps a missing sampled observation missing, which leaves both adjacent
            returns of that leg missing. The legs are then aligned as-of by date, so a date
            quoted by the other leg alone is not a missing observation.
        max_price_age: Inclusive age limit for the local asset at both endpoints, measured
            from its original quotes. Accepts a duration or a Series by asset.
        delisting_date: Last eligible asset date, scalar or indexed by asset. A price on
            that date must be observed. Neither restriction masks the standalone FX leg.

    Returns:
        Tuple ``(local_return, fx_return)`` of period-return Series sampled at ``freq``.
    """
    price_data = pd.concat([asset_price_local_ccy, local_to_reference_fx_rate],
                           axis=1, sort=True)
    if ffill_nans:
        price_data = price_data.ffill()
    else:
        # Align by date label rather than by value: each leg carries its latest observation,
        # missing or not, onto the dates quoted by the other leg alone.
        price_data = pd.concat(
            [leg.sort_index().reindex(index=price_data.index, method='ffill')
             for leg in (asset_price_local_ccy, local_to_reference_fx_rate)],
            axis=1, sort=True)
    price_returns = qis.to_returns(prices=price_data, freq=freq, is_log_returns=is_log_returns,
                                   ffill_nans=ffill_nans)
    local_return = price_returns.iloc[:, 0]
    fx_return = price_returns.iloc[:, 1]
    if max_price_age is not None or delisting_date is not None:
        valid = _price_observation_mask(
            asset_price_local_ccy, local_return.index, max_price_age, delisting_date)
        local_return = local_return.where(valid & valid.shift(1, fill_value=False))
    return local_return, fx_return


def _compute_forward_hedge_cost(forward_premium: pd.Series,
                                is_log_returns: bool = False) -> pd.Series:
    """Convert the inverse-quote cash premium into the short-forward simple cost."""
    if is_log_returns:
        return -np.expm1(-forward_premium)
    if (forward_premium <= -1.0).any():
        raise ValueError("Forward gross factors must be strictly positive")
    return forward_premium / (1.0 + forward_premium)


def _hedged_simple_return(local_return: pd.Series, fx_return: pd.Series,
                          opening_hedge: pd.Series, opening_premium: pd.Series,
                          is_log_premium: bool = False) -> pd.Series:
    """Shared arithmetic principal-hedge kernel; all inputs are interval-end aligned."""
    cost = _compute_forward_hedge_cost(opening_premium, is_log_premium)
    # No forward was traded at an explicit zero hedge. Avoid 0 * NaN before
    # local rate inception without supplying a quote for any other payoff.
    hedge_cost = (opening_hedge * cost).mask(opening_hedge.eq(0.0).fillna(False), 0.0)
    return (local_return * (1.0 + fx_return) + (1.0 - opening_hedge) * fx_return
            - hedge_cost)


def compute_performance_of_local_ccy_asset_in_reference_ccy(asset_price_local_ccy: pd.Series,
                                                            local_to_reference_fx_rate: pd.Series,
                                                            forward_rate_for_local_ccy: pd.Series,
                                                            hedge_ratio: Union[float, pd.Series],
                                                            freq: str = 'ME',
                                                            is_log_returns: bool = False
                                                            ) -> Tuple[pd.Series, pd.Series]:
    """Reference-currency NAV and return of a local-currency asset at a given hedge ratio.

    The per-period hedged return is::

        hedged_return = local_return * (1 + fx_return)
                        + (1 - h) * fx_return
                        - h * forward_premium / (1 + forward_premium)

    This identity uses simple returns. ``h`` sells the opening local-currency
    asset value forward; local gains remain exposed to terminal FX. The supplied
    premium is the local/reference cash-growth ratio minus one, so the forward
    quoted as reference per local has ``F/S = 1/(1 + forward_premium)``.
    Payoffs are calculated in simple space and converted with ``log1p`` only
    after aggregation when log output is requested.
    Both ``h`` and the forward premium are lagged one period (``shift(1)``) so the
    return realised over ``[t-1, t]`` uses the hedge decided and the forward
    contracted at ``t-1`` — i.e. the construction is free of look-ahead. The first
    period is forced to 0 so the NAV starts at 1.0 rather than propagating a NaN
    from the lag.

    Args:
        asset_price_local_ccy: Asset price quoted in its local currency.
        local_to_reference_fx_rate: Units of reference currency per 1 unit of the
            local currency.
        forward_rate_for_local_ccy: Local/reference cash-growth ratio minus one
            in simple mode, or its log in log mode, at the same ``freq`` as the
            asset (see ``FxRatesData.get_forward_rate_for_local_ccy``).
        hedge_ratio: Fraction of opening local-currency asset value sold forward:
            ``0`` is unhedged, ``1`` hedges principal. A Python/NumPy integer or floating
            scalar, or a time-varying ``pd.Series``; ratios above one may hedge known income.
        freq: Resampling frequency for the returns (e.g. ``'ME'``).
        is_log_returns: If True return log performance and accept a log premium;
            otherwise return simple performance and accept a simple premium.

    Returns:
        Tuple ``(hedged_nav, hedged_return)`` — NAV levels (starting at 1.0) and the
        per-period reference-currency returns, both sampled at ``freq``.

    Raises:
        TypeError: Hedge ratio is not a supported numeric scalar or Series (bool is excluded).
        ValueError: A supplied simple forward gross factor is nonpositive, or a
            log-output payoff has nonpositive terminal wealth. A missing opening
            premium masks the return unless the opening hedge is exactly zero.
    """
    # Convert hedge_ratio to time series without changing the existing Series path.
    if isinstance(hedge_ratio, pd.Series):
        hedge_ratios = hedge_ratio
    elif (isinstance(hedge_ratio, (int, float, np.integer, np.floating))
          and not isinstance(hedge_ratio, (bool, np.bool_))):
        hedge_ratios = pd.Series(float(hedge_ratio), index=asset_price_local_ccy.index)
    else:
        raise TypeError(f"hedge_ratio must be a number or a pd.Series, got {hedge_ratio!r}")

    # Calculate local and FX return components
    local_return, fx_return = compute_local_and_fx_return(
        asset_price_local_ccy=asset_price_local_ccy,
        local_to_reference_fx_rate=local_to_reference_fx_rate,
        freq=freq,
        is_log_returns=False)

    # Fill the original quote grid before sampling; never use a future quote.
    h_ratio_1 = (
        hedge_ratios.ffill().reindex(index=local_return.index, method='ffill')
        .rename(asset_price_local_ccy.name).shift(1)
    )
    forward_rate_for_local_ccy = (
        forward_rate_for_local_ccy.ffill()
        .reindex(index=local_return.index, method='ffill')
        .rename(asset_price_local_ccy.name)
    )
    fx_return = fx_return.rename(asset_price_local_ccy.name)

    # F/S = 1/(1+f): the short-forward cost is f/(1+f), not f.
    if not is_log_returns and (forward_rate_for_local_ccy <= -1.0).any():
        raise ValueError("Forward gross factors must be strictly positive")
    hedged_return = _hedged_simple_return(
        local_return, fx_return, h_ratio_1, forward_rate_for_local_ccy.shift(1),
        is_log_premium=is_log_returns)
    # The lagged hedge and premium have no value at the first date. Set that return
    # to zero so the NAV starts at 1.0; typed compute_fx_returns results leave it missing.
    if len(hedged_return) > 0:
        hedged_return.iloc[0] = 0.0
    if is_log_returns:
        if (hedged_return <= -1.0).any():
            raise ValueError("Log returns require strictly positive terminal wealth")
        hedged_return = np.log1p(hedged_return)
    hedged_nav = qis.returns_to_nav(returns=hedged_return, is_log_returns=is_log_returns)
    return hedged_nav, hedged_return


def compute_fx_vol_beta(asset_price_local_ccy: pd.Series,
                        local_to_reference_fx_rate: pd.Series,
                        freq: str = 'ME',
                        span: int = 3 * 12
                        ) -> Tuple[pd.Series, pd.Series]:
    """EWMA FX volatility and the asset's beta to the FX leg.

    Decomposes the asset into local and FX log-return legs, then estimates the
    exponentially-weighted FX volatility and the EWMA beta of the local return on
    the FX return. The hedge uses this beta and retains its own historical
    decision scale for the carry tilt.

    Args:
        asset_price_local_ccy: Asset price quoted in its local currency.
        local_to_reference_fx_rate: Units of reference currency per 1 unit of the
            local currency.
        freq: Resampling frequency for the underlying returns (e.g. ``'ME'``).
        span: EWMA span in periods of ``freq`` (default 36, i.e. 3 years monthly).

    Returns:
        Tuple ``(fx_vol, fx_beta)`` of Series at ``freq``: annualised FX volatility
        and the EWMA beta of the local return on the FX return. Both are point in time: the
        beta's FX variance is seeded with the first squared FX return (up to qis 5.30.3 with
        the full-sample mean square) and its cross moment with zero. The reported volatility
        uses the observed EW weights and the current FX mean without an initial seed. It is
        missing until two returns are available.
    """
    return _fx_vol_beta(asset_price_local_ccy, local_to_reference_fx_rate, freq, span,
                        for_hedge=False)


def _fx_vol_beta(asset_price_local_ccy: pd.Series,
                 local_to_reference_fx_rate: pd.Series,
                 freq: str,
                 span: int,
                 *,
                 for_hedge: bool) -> Tuple[pd.Series, pd.Series]:
    """Share the return grid and beta, keeping the decision scale separate from reported risk."""
    local_return, fx_return = compute_local_and_fx_return(
        asset_price_local_ccy=asset_price_local_ccy,
        local_to_reference_fx_rate=local_to_reference_fx_rate,
        freq=freq,
        is_log_returns=True)

    fx_beta = qis.compute_ewm_cross_xy(x_data=fx_return.to_frame(),
                                       y_data=local_return.to_frame(),
                                       span=span,
                                       cross_xy_type=qis.CrossXyType.BETA,
                                       mean_adj_type=qis.MeanAdjType.EWMA,
                                       var_init_type=qis.InitType.X0)
    af = qis.get_annualization_factor(freq)
    data = fx_return.to_frame()
    if for_hedge:
        # Preserve the original carry denominator and the 8% annual prior.
        data = qis.compute_rolling_mean_adj(data=data, span=span,
                                            mean_adj_type=qis.MeanAdjType.EWMA,
                                            init_type=qis.InitType.X0)
    fx_vol = qis.compute_ewm_vol(
        data=data, span=span, annualize=True, annualization_factor=af,
        mean_adj_type=qis.MeanAdjType.NONE if for_hedge else qis.MeanAdjType.EWMA,
        init_value=0.08**2 / af if for_hedge else None,
    )

    return fx_vol.iloc[:, 0], fx_beta.iloc[:, 0]


def compute_fx_optimal_hedge(asset_price_local_ccy: pd.Series,
                             local_to_reference_fx_rate: pd.Series,
                             forward_rate_for_local_ccy: pd.Series,
                             freq: str = 'ME',
                             span: int = 3 * 12,
                             risk_aversion_lambda: float = 4.0 / 3.0,
                             min_max_hedge: Optional[Tuple[float, float]] = (0.0, 1.0)
                             ) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Mean-variance optimal FX hedge ratios, plus the carry and beta references.

    From the EWMA FX vol/beta and the annualised forward hedge cost, builds three
    per-period hedge-ratio series:

      * ``hedge_cost = forward_premium / (1 + forward_premium)``
      * ``carry_ratio = (annualised_hedge_cost / fx_var) / (2 * risk_aversion_lambda)``
      * ``Max Carry``    = ``1 - carry_ratio``  (pure carry tilt away from full hedge)
      * ``Beta Hedge``   = ``1 + fx_beta``      (removes the FX exposure implied by
        the local-return-on-FX beta)
      * ``Optimal``      = ``1 - carry_ratio + fx_beta`` (carry tilt plus beta hedge)

    All three are optionally clipped to ``min_max_hedge``. For continuity, the carry
    denominator uses squared deviations from each period's updated EW mean and
    an 8% annual volatility prior. Standalone ``compute_fx_vol_beta`` reports
    volatility centred at the estimation date without a prior.

    Args:
        asset_price_local_ccy: Asset price quoted in its local currency.
        local_to_reference_fx_rate: Units of reference currency per 1 unit of the
            local currency.
        forward_rate_for_local_ccy: Simple local/reference cash-growth ratio minus
            one. Its exact short-forward cost ``f/(1+f)`` is annualised internally
            using the ACT/365F year fraction from each decision date to its next
            scheduled reset. Premiums must price that same ``freq`` interval.
        freq: Reset and estimation cadence (e.g. ``'ME'``). Calendar days price
            cash; periods per year annualise only statistical risk estimates.
        span: EWMA span in periods of ``freq`` for the vol/beta estimates.
        risk_aversion_lambda: Mean-variance risk-aversion coefficient (larger ⇒
            smaller carry tilt).
        min_max_hedge: Optional ``(min, max)`` clip applied to every hedge ratio;
            ``None`` leaves them unclipped.

    Returns:
        Tuple ``(optimal_hedge, max_carry, beta_hedged)`` of hedge-ratio Series at ``freq``.
        With the container's default forward schedule, the last row is labelled at the
        scheduled reset on or after its final quote date. For a midperiod end or a final
        business day before a weekend period end, that label is after the observation:
        its volatility and beta remain those of the last completed return period. It is
        a scheduled decision label, not a new future observation. Supplied premium indices
        determine the available schedule when a different forward panel is used.
    """
    fx_vol, fx_beta = _fx_vol_beta(
        asset_price_local_ccy=asset_price_local_ccy,
        local_to_reference_fx_rate=local_to_reference_fx_rate,
        freq=freq, span=span, for_hedge=True,
    )
    aligned_data = pd.concat([fx_vol.rename('vol'),
                              fx_beta.rename('beta'),
                              forward_rate_for_local_ccy.rename('forward')],
                             axis=1, sort=True)
    # Keep the latest known quote when the decision date is not a trading day.
    aligned_data = aligned_data.ffill().asfreq(freq)
    fx_var = aligned_data['vol'] ** 2

    # Calculate carry ratio using mean-variance optimization
    # This opening-labelled premium prices the next reset, not the preceding return.
    # Calendar maturity is known at the decision date, including the final decision.
    offset = pd.tseries.frequencies.to_offset(freq)
    dt = pd.Series([(date + offset - date).total_seconds() / (365.0 * 86400.0)
                    for date in aligned_data.index], index=aligned_data.index)
    annualised_forward = _compute_forward_hedge_cost(aligned_data['forward']) / dt
    carry_ratio = ( annualised_forward / fx_var) / (2.0 * risk_aversion_lambda)
    fx_beta = aligned_data['beta']
    beta_hedged = 1.0 + fx_beta
    max_carry = 1.0 - carry_ratio
    optimal_hedge = 1.0 - carry_ratio + fx_beta

    # Apply hedge ratio constraints
    if min_max_hedge is not None:
        optimal_hedge = np.clip(optimal_hedge, a_min=min_max_hedge[0], a_max=min_max_hedge[1])
        max_carry = np.clip(max_carry, a_min=min_max_hedge[0], a_max=min_max_hedge[1])
        beta_hedged = np.clip(beta_hedged, a_min=min_max_hedge[0], a_max=min_max_hedge[1])
    return (optimal_hedge.rename('Optimal'), max_carry.rename('Max Carry'),
            beta_hedged.rename('Beta Hedge'))


def get_aligned_fx_spots(prices: pd.DataFrame,
                         asset_ccy_map: Union[pd.Series, Dict],
                         fx_prices: pd.DataFrame,
                         quote_currency: str = 'USD',
                         bfill_fx: bool = False
                         ) -> pd.DataFrame:
    """
    The FX spot series belonging to each instrument, on the index of its prices.

    An instrument panel is quoted in mixed currencies, and converting it needs a spot series per
    instrument rather than per currency. This maps each column of ``prices`` through its currency to
    the matching spot column, reindexes onto the price dates, and masks where the price is missing.
    By default, a spot remains missing until its first observation is available. Quotes are
    aligned as-of, retaining off-grid updates and using no future observation. Explicit
    ``bfill_fx=True`` fills leading gaps from a later aligned quote: this introduces look-ahead
    and is for descriptive historical replay only, not historical trading decisions.
    Previously backfilled input values cannot be distinguished from observed quotes here.

    Args:
        prices: instrument prices, one column per instrument
        asset_ccy_map: instrument to currency, as a Series indexed by instrument or a dict
        fx_prices: FX spots, one column per currency
        quote_currency: the numeraire, whose spot column is set to one
        bfill_fx: default False; True fills leading gaps using a later quote (look-ahead)

    Returns:
        spots with the same index, columns, shape, and row order as ``prices``
    """
    # Sort and pre-fill the source so row order cannot carry a later quote backward in time.
    fx_prices = fx_prices.sort_index().ffill()
    price_order = prices.index.argsort(kind='stable')
    fx_prices = fx_prices.reindex(index=prices.index[price_order], method='ffill')
    if bfill_fx:
        fx_prices = fx_prices.bfill()
    # Restore the caller's exact row order after performing all time-directed fills.
    fx_prices = fx_prices.iloc[np.argsort(price_order, kind='stable')]
    fx_prices.index = prices.index
    fx_prices[quote_currency] = 1.0

    mapped_currencies = [asset_ccy_map[asset] for asset in prices.columns]
    fx_spots = fx_prices.loc[:, mapped_currencies].copy()
    fx_spots.columns = prices.columns
    fx_spots = fx_spots.where(prices.notna())
    return fx_spots


def compute_futures_fx_adjusted_returns(prices: pd.DataFrame,
                                        fx_spots: pd.DataFrame,
                                        periods: int = 1,
                                        is_log_returns: bool = False
                                        ) -> pd.DataFrame:
    """
    returns of a futures position in a foreign currency, converted to the quote currency.

    For a future, only the margin flow is in the foreign currency, so the FX move applies to the
    return and not to the notional: ``r = r_local + r_local * r_fx``. Contrast
    :func:`compute_cash_fx_adjusted_returns`, where the notional is exposed as well.

    Args:
        prices: instrument prices in local currency
        fx_spots: spot per instrument, aligned with ``prices``; see :func:`get_aligned_fx_spots`
        periods: return horizon in index steps
        is_log_returns: return log returns rather than arithmetic ones

    Returns:
        Quote-currency returns in the shape of ``prices``. Simple futures P&L is returned
        directly and may be at or below -100%; log output requires a positive gross payoff.
    """
    price_return = prices / prices.shift(periods=periods) - 1.0
    fx_return = fx_spots / fx_spots.shift(periods=periods) - 1.0
    returns = price_return * (1.0 + fx_return)
    if is_log_returns:
        returns = np.log(1.0 + returns)
    return returns


def compute_cash_fx_adjusted_returns(prices: pd.DataFrame,
                                     fx_spots: pd.DataFrame,
                                     periods: int = 1,
                                     is_log_returns: bool = False
                                     ) -> pd.DataFrame:
    """
    returns of a cash position in a foreign currency, converted to the quote currency.

    For a cash instrument the whole notional sits in the foreign currency, so the FX move applies to
    the notional as well as to the return: ``r = r_fx + r_local + r_local * r_fx``. The extra
    ``r_fx`` term is the difference from :func:`compute_futures_fx_adjusted_returns`, and it is the
    whole of the unhedged currency exposure.

    Args:
        prices: instrument prices in local currency
        fx_spots: spot per instrument, aligned with ``prices``; see :func:`get_aligned_fx_spots`
        periods: return horizon in index steps
        is_log_returns: return log returns rather than arithmetic ones

    Returns:
        quote-currency returns in the shape of ``prices``
    """
    price_return = prices / prices.shift(periods=periods) - 1.0
    fx_return = fx_spots / fx_spots.shift(periods=periods) - 1.0
    returns = np.log(1.0 + fx_return + price_return + price_return * fx_return)
    if not is_log_returns:
        returns = np.expm1(returns)
    return returns
