"""Regression tests for long-history monthly-return heatmaps."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import qis.plots.derived.returns_heatmap as rhe


@pytest.mark.parametrize("last_close", ["2023-12-29", "2023-12-12", "2023-04-02", "2023-12-31"])
@pytest.mark.parametrize(("freq", "opening", "partial"), [("ME", "Jan", "Apr"), ("QE", "Q1", "Q2")])
def test_calendar_returns_keep_the_move_across_year_end(last_close, freq, opening, partial):
    """An unobserved year-end follows the native carry-forward rule, even after a long gap."""
    dates = pd.to_datetime(["2023-02-15", last_close, "2024-01-02", "2024-01-31",
                            "2024-03-28", "2024-04-10"])
    prices = pd.Series([80., 100., 110., 120., 120., 108.], index=dates)
    table = rhe.compute_periodic_returns_table(prices, column_period=freq)
    assert table.columns.is_unique  # Partial and completed quarters share a column.
    row = table.loc["2024"]
    assert row[opening] == pytest.approx(120 / 100 - 1)
    assert row[partial] == pytest.approx(108 / 120 - 1)
    assert row["YTD"] == pytest.approx(108 / 100 - 1)
    assert (1 + row.drop("YTD")).prod() == pytest.approx(108 / 100)
    assert table.loc["2023", "YTD"] == pytest.approx(100 / 80 - 1)

    fig, ax = plt.subplots()
    try:
        rhe.plot_returns_heatmap(prices, heatmap_column_freq=freq, ax=ax)
        columns = [label.get_text() for label in ax.get_xticklabels()]
        y = [label.get_text() for label in ax.get_yticklabels()].index("2024")
        labels = {text.get_position(): text.get_text() for text in ax.texts}
        assert labels[columns.index(opening) + 0.5, y + 0.5] == "20.0%"
        assert labels[columns.index(partial) + 0.5, y + 0.5] == "-10.0%"
    finally:
        plt.close(fig)


def test_calendar_returns_preserve_missing_month_end_price():
    """On a monthly grid QIS keeps the returns on both sides of a missing close missing."""
    prices = pd.Series([80., 100., np.nan, 120., 108.],
                       index=pd.date_range("2023-10-31", periods=5, freq="ME"))
    table = rhe.compute_periodic_returns_table(prices, is_add_annual_column=False)
    assert np.isnan(table.loc["2023", "Dec"])
    assert np.isnan(table.loc["2024", "Jan"])
    assert table.loc["2024", "Feb"] == pytest.approx(108 / 120 - 1)


def _make_monthly_prices() -> pd.Series:
    index = pd.date_range('2000-01-31', '2025-12-31', freq='ME')
    returns = 0.005 + 0.015 * np.sin(np.arange(len(index)) / 5.0)
    return pd.Series(100.0 * np.cumprod(1.0 + returns), index=index, name='Strategy')


def test_returns_heatmap_limits_inverse_order_to_latest_calendar_years() -> None:
    """The summary limit retains the newest rows after full-history returns are computed."""
    fig, ax = plt.subplots()
    try:
        rhe.plot_returns_heatmap(prices=_make_monthly_prices(),
                                 is_inverse_order=True,
                                 max_years=20,
                                 ax=ax)
        labels = [label.get_text() for label in ax.get_yticklabels()]
        assert labels == [str(year) for year in range(2025, 2005, -1)]
    finally:
        plt.close(fig)


def test_ytd_colors_are_scaled_independently_from_monthly_returns() -> None:
    """Monthly and YTD magnitudes each span their own symmetric colour scale.

    The reference divides each block by its own maximum absolute value; this is independent of
    the plotting path and guards against the larger annual returns washing out monthly colours.
    """
    returns = pd.DataFrame({'Jan': [0.01, -0.02],
                            'Feb': [0.02, 0.01],
                            'YTD': [0.20, -0.10]},
                           index=['2024', '2025'])
    actual = rhe._scale_returns_heatmap_colors(returns_table=returns, ytd_name='YTD')
    expected = pd.DataFrame({'Jan': [0.5, -1.0],
                             'Feb': [1.0, 0.5],
                             'YTD': [1.0, -0.5]},
                            index=returns.index)
    pd.testing.assert_frame_equal(actual, expected)
