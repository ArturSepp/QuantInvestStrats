"""Drawdown calculations use the dates of a uniquely dated price history."""

import numpy as np
import pandas as pd
import pytest

from qis.perfstats.perf_stats import (
    compute_drawdowns_stats_table,
    compute_max_current_drawdown,
    compute_rolling_drawdown_time_under_water,
    compute_rolling_drawdowns,
)


@pytest.fixture
def prices() -> pd.Series:
    """A single open drawdown with its trough before the final observation."""
    dates = pd.bdate_range("2024-01-03", periods=6, name="Date")
    return pd.Series([100.0, 120.0, 90.0, 110.0, 80.0, 100.0], index=dates, name="Asset")


@pytest.fixture(params=[[0, 2, 4, 5, 1, 3], [5, 4, 3, 2, 1, 0]], ids=["shuffled", "descending"])
def date_order(request) -> list[int]:
    """Exercise non-monotonic and reverse chronological storage."""
    return request.param


def test_rolling_drawdowns_keep_input_order(prices, date_order) -> None:
    """Compute the path chronologically and attach values to the original labels."""
    shuffled = prices.iloc[date_order]
    expected = pd.Series(
        [0.0, 0.0, -0.25, -1.0 / 12.0, -1.0 / 3.0, -1.0 / 6.0],
        index=prices.index,
        name=prices.name,
    )
    pd.testing.assert_series_equal(compute_rolling_drawdowns(shuffled), expected.iloc[date_order])


def test_rolling_drawdowns_preserve_warmup_and_missing_levels(prices, date_order) -> None:
    """Apply the warm-up and forward-fill on the chronological panel."""
    ragged = pd.Series([pd.NA, 120.0, 90.0, pd.NA, 80.0, pd.NA],
                       index=prices.index, dtype="Float64", name="Ragged")
    panel = pd.concat([prices, ragged], axis=1)
    expected = compute_rolling_drawdowns(panel, min_periods=2).iloc[date_order]
    actual = compute_rolling_drawdowns(panel.iloc[date_order], min_periods=2)
    pd.testing.assert_frame_equal(actual, expected)


def test_current_drawdown_uses_latest_date(prices, date_order) -> None:
    """Select the latest dated drawdown for both Series and panel inputs."""
    prices = prices.iloc[date_order]
    np.testing.assert_allclose(compute_max_current_drawdown(prices), [-1.0 / 3.0, -1.0 / 6.0])
    panel = pd.DataFrame({"Asset": prices, "Cash": 100.0})
    maximum, current = compute_max_current_drawdown(panel)
    np.testing.assert_allclose(maximum, [-1.0 / 3.0, 0.0])
    np.testing.assert_allclose(current, [-1.0 / 6.0, 0.0])


@pytest.mark.parametrize(("freq", "days"), [(None, 4), ("B", 6), ("D", 6)])
def test_episode_dates_and_durations_are_order_invariant(prices, date_order, freq, days) -> None:
    """Keep the peak, trough, end, and duration on native and resampled grids."""
    expected = compute_drawdowns_stats_table(prices, freq=freq)
    actual = compute_drawdowns_stats_table(prices.iloc[date_order], freq=freq)
    pd.testing.assert_frame_equal(actual, expected)
    episode = actual.iloc[0]
    assert (episode["start"], episode["trough"], episode["end"]) == tuple(prices.index[[1, 4, 5]])
    assert episode["days_dd"] == days
    assert not episode["is_recovered"]
    assert episode["max_dd"] == pytest.approx(-1.0 / 3.0)


@pytest.mark.parametrize(("freq", "counts"), [("D", [0, 0, 1, 2, 3, 4, 5, 6]),
                                             ("B", [0, 0, 1, 2, 3, 4])])
def test_time_under_water_retains_the_chronological_grid(prices, date_order, freq, counts) -> None:
    """Keep the sampled calendar and underwater counts regardless of input row order."""
    expected_dd, expected_tuw = compute_rolling_drawdown_time_under_water(
        prices, sampling_freq=freq)
    actual_dd, actual_tuw = compute_rolling_drawdown_time_under_water(
        prices.iloc[date_order], sampling_freq=freq)
    pd.testing.assert_series_equal(actual_dd, expected_dd)
    pd.testing.assert_series_equal(actual_tuw, expected_tuw)
    assert list(actual_tuw) == counts
    assert actual_tuw.index.is_monotonic_increasing


@pytest.mark.parametrize(
    "index",
    [
        pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-01"]),
        pd.to_datetime(["2024-01-03", None, "2024-01-01"]),
        pd.Index([3, 1, 2]),
    ],
    ids=["duplicate-dates", "missing-date", "non-datetime"],
)
def test_native_drawdowns_keep_existing_order_for_ambiguous_indexes(index) -> None:
    """Preserve the established native-order calculation for other axes."""
    prices = pd.Series([100.0, 120.0, 90.0], index=index)
    drawdown = compute_rolling_drawdowns(prices)
    pd.testing.assert_index_equal(drawdown.index, index)
    np.testing.assert_allclose(drawdown, [0.0, 0.0, -0.25])
    np.testing.assert_allclose(compute_max_current_drawdown(prices), [-0.25, -0.25])
