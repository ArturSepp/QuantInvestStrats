"""Dated per-asset signal diagnostics on overlapping windows of daily log returns."""
from dataclasses import dataclass
from enum import Enum
from numbers import Integral

import numpy as np
import pandas as pd

from qis.models.linear.ewm import compute_ewm, compute_ewm_vol


HISTORICAL_LAGS = (("W", 7), ("2W", 14), ("3W", 21), ("1M", 30), ("2M", 60),
                   ("Q", 91), ("2Q", 182), ("3Q", 273), ("A", 365))


class RollingMonitorMode(str, Enum):
    """Historical uncentred cross-moment or point-in-time centred Pearson IC."""

    HISTORICAL = "historical"
    PEARSON = "pearson"


@dataclass
class RollingSignalMonitor:
    """Asset histories, daily cross-sectional medians and their distributions over dates."""

    mode: RollingMonitorMode
    assets: dict[str, pd.DataFrame]
    dated: pd.DataFrame
    boxes: pd.DataFrame


def _historical_moment(values, seed, span):
    # The archived recursion assigned its seed at row zero, before updating on row one.
    values.iloc[0] = seed
    return compute_ewm(values, span=span, init_value=seed)


def _historical_estimate(x, y, span):
    x2, y2 = x.pow(2), y.pow(2)
    vx = _historical_moment(x2, x2.mean().fillna(0).to_numpy(), span)
    vy = _historical_moment(y2, y2.mean().fillna(0).to_numpy(), span)
    cross = _historical_moment(x * y, np.zeros(x.shape[1]), span)
    scale = np.sqrt(vx * vy)
    return (cross / scale.mask(np.isclose(scale, 0))).where((x.notna() & y.notna()).cummax())


def _date_box(dates):
    values = dates.dropna()
    q1, med, q3 = values.quantile([0.25, 0.5, 0.75])
    width = 1.5 * (q3 - q1)
    return dict(n_dates=len(values), q1=q1, median=med, q3=q3,
                whisker_low=min(q1, values[values >= q1 - width].min()),
                whisker_high=max(q3, values[values <= q3 + width].max()))


def compute_rolling_signal_monitor(returns, signals, groups, *, mode, eligibility=None,
                                   lags=HISTORICAL_LAGS, start=None, as_of=None):
    """Compute rolling estimates and box one median per realisation date and group.

    Args:
        returns: Daily USD or other consistently denominated log returns, time by asset.
            Each index row is one step. A missing observation within a row keeps that step.
        signals: Formation scores keyed by date and ticker. The forecast at t-h predicts
            the sum of h daily volatility-scaled returns from t-h+1 through t.
        groups: Static group per common asset. Total is computed directly across assets.
        mode: Historical uses zero-filled source panels, last score snapshot, same-day
            horizon-span EW volatility and uncentred moments with sample mean-square seeds.
            It carries finite moments forward and starts at the first complete pair.
            Pearson uses same-row scores, prior-row EW volatility (decay 0.94), a complete
            return window and at least h matched pairs. Centred EW weights decay by elapsed
            grid rows, including gaps. Both modes use moment decay (h-1)/(h+1).
        eligibility: Optional boolean constituent snapshots for Pearson. The last snapshot
            at or before the formation date determines inclusion. Historical uses static groups.
        lags: Ordered (display label, input row count) pairs. Labels are descriptive.
        start: First displayed realisation date. Prior observations supply warm-up.
        as_of: Last permitted input date, applied before estimating all moments.

    Returns:
        Per-lag asset histories, daily valid asset counts and medians, and date box statistics.
    """
    mode = RollingMonitorMode(mode)
    lags = tuple(lags)
    if (not lags or len(dict(lags)) != len(lags)
            or any(not isinstance(h, Integral) or h < 2 for _, h in lags)):
        raise ValueError("supply unique lag labels and integer spans of at least two rows")
    panels = [returns, signals]
    if mode == RollingMonitorMode.PEARSON and eligibility is not None:
        panels.append(eligibility)
    for panel in panels:
        if (not isinstance(panel.index, pd.DatetimeIndex) or panel.index.hasnans
                or not panel.index.is_unique or not panel.index.is_monotonic_increasing
                or not panel.columns.is_unique):
            raise ValueError("supply sorted unique dates and unique asset columns")
    tickers = returns.columns.intersection(signals.columns, sort=False)
    daily = returns.loc[:as_of, tickers].replace([np.inf, -np.inf], np.nan)
    if daily.loc[start:].empty:
        raise ValueError("no common assets or return rows in the requested period")
    if not groups.index.is_unique:
        raise ValueError("group assignments must be unique per asset")
    classes = groups.reindex(tickers)
    if classes.isna().any() or classes.eq("Total").any():
        raise ValueError("supply a named group distinct from Total for each common asset")
    members = {"Total": tickers, **{g: classes.index[classes.eq(g)] for g in classes.unique()}}
    scores = signals.loc[:as_of, tickers].replace([np.inf, -np.inf], np.nan)
    historical = mode == RollingMonitorMode.HISTORICAL
    if historical:
        daily = daily.fillna(0)
        scores = scores.fillna(0).reindex(daily.index, method="ffill")
    else:
        scores = scores.reindex(daily.index)
        if eligibility is not None:
            if (len(tickers.difference(eligibility.columns))
                    or not eligibility[tickers].isin([True, False]).where(
                        eligibility[tickers].notna(), True).all().all()):
                raise ValueError("supply boolean membership for each common asset")
            included = eligibility[tickers].reindex(daily.index, method="ffill").eq(True)
            scores = scores.where(included)
        vol = compute_ewm_vol(daily, ewm_lambda=0.94, annualize=False).shift(1)
        scaled = daily / vol.mask(np.isclose(vol, 0))
    assets, dated, boxes = {}, [], []
    for label, h in lags:
        if historical:
            vol = compute_ewm_vol(daily, span=h, annualize=False)
            scaled = daily / vol.mask(np.isclose(vol, 0))
        x = scores.shift(h)
        y = scaled.rolling(h, min_periods=h).sum()
        if historical:
            estimate = _historical_estimate(x, y, h)
        else:
            paired = x.notna() & y.notna()
            ew = x.where(paired).ewm(span=h, min_periods=h, adjust=True, ignore_na=False)
            estimate = ew.corr(y.where(paired), pairwise=False).where(paired)
        estimate = estimate.loc[start:].where(np.isfinite(estimate.loc[start:]))
        estimate.index = estimate.index.rename("realisation_date")
        assets[label] = estimate
        for group, columns in members.items():
            part = estimate[columns]
            median = part.median(axis=1)
            identity = dict(group=group, lag=label, lag_rows=h)
            dated.append(pd.DataFrame(dict(**identity, n_assets=part.count(axis=1),
                                           median=median)).reset_index())
            boxes.append(dict(**identity, **_date_box(median)))
    return RollingSignalMonitor(mode, assets, pd.concat(dated, ignore_index=True),
                                pd.DataFrame(boxes))
