"""Two-axis price plots must preserve instrument labels for subsequent calculations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import qis


def test_plot_prices_2ax_preserves_labels_and_portfolio_returns_on_repeat():
    """Reusing the same panels must keep both legends stable and weights aligned."""
    dates = pd.date_range("2025-01-01", periods=3, name="date")
    fund = pd.DataFrame({"Fund": [100.0, 110.0, 120.0]}, index=dates)
    index = pd.DataFrame({"Index": [200.0, 210.0, 220.0]}, index=dates)
    weights = pd.DataFrame({"Fund": 1.0}, index=dates)
    original_fund, original_index = fund.copy(), index.copy()

    for _ in range(2):
        fig = qis.plot_prices_2ax(fund, index, perf_stats_labels=[qis.PerfStat.TOTAL_RETURN])
        try:
            fig.canvas.draw()
            legend = fig.axes[0].get_legend()
            assert [text.get_text() for text in legend.get_texts()] == [
                "Fund (left): Total=20%",
                "Index (right): Total=10%",
            ]
            np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [1.0, 1.1, 1.2])
            np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(), [200, 210, 220])
        finally:
            plt.close(fig)

        # The original weights still identify the fund by its unsuffixed name.
        returns = qis.to_returns(fund, is_log_returns=False)
        portfolio = qis.to_portfolio_returns(weights=weights, returns=returns)
        np.testing.assert_allclose(portfolio, [np.nan, 0.1, 1 / 11])
        pd.testing.assert_frame_equal(fund, original_fund, check_exact=True)
        pd.testing.assert_frame_equal(index, original_index, check_exact=True)


@pytest.mark.parametrize("duplicate_side", [0, 1])
def test_plot_prices_2ax_preserves_both_panels_on_duplicate_rejection(duplicate_side):
    """A duplicate on either side must leave even the valid companion untouched."""
    dates = pd.date_range("2025-01-01", periods=3)
    panels = [pd.DataFrame({name: [100, 110, 120]}, index=dates) for name in ("Fund", "Index")]
    panels[duplicate_side] = pd.concat([panels[duplicate_side]] * 2, axis=1)
    originals = [panel.copy() for panel in panels]

    with pytest.raises(ValueError, match="duplicated|dublicated"):
        qis.plot_prices_2ax(*panels)
    for panel, original in zip(panels, originals):
        pd.testing.assert_frame_equal(panel, original, check_exact=True)
