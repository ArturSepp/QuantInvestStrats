"""Automatic two-axis legends must leave the caller's instrument labels intact."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import qis


@pytest.mark.parametrize("shared", [False, True], ids=["distinct", "same-frame"])
def test_two_axis_legends_preserve_input_frames_on_repeat(shared):
    """Keep the axis suffixes independent even when both axes use the same frame."""
    dates = pd.date_range("2025-01-01", periods=3, name="date")
    left = pd.DataFrame({"Fund": [100.0, 110.0, 120.0]}, index=dates)
    left.columns.name = "instrument"
    right = left if shared else pd.DataFrame({"Index": [200.0, 205.0, 210.0]}, index=dates)
    original_left, original_right = left.copy(), right.copy()
    right_label = "Fund (right): last=120" if shared else "Index (right): last=210"

    for _ in range(2):
        fig, ax = plt.subplots()
        try:
            qis.plot_time_series_2ax(left, right, ax=ax, legend_stats2=qis.LegendStats.LAST)
            labels = [text.get_text() for text in ax.get_legend().get_texts()]
            assert labels == ["Fund (left)", right_label]
        finally:
            plt.close(fig)

        pd.testing.assert_frame_equal(left, original_left, check_exact=True)
        pd.testing.assert_frame_equal(right, original_right, check_exact=True)
