"""Page and data checks for the standalone factor exposure report."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from qis.portfolio.stress.factor_exposure import compute_factor_exposure
from qis.portfolio.stress.factor_exposure_reporting import (
    FactorExposureReportConfig, iter_factor_exposure_pages,
)
from qis.portfolio.stress.tests.factor_exposure_test import _snapshot, _spec


def _history(ids):
    """Two non-overlapping native histories and one unavailable slope."""
    monthly = np.arange(len(ids)) < 14
    return pd.DataFrame({
        "frequency": np.where(monthly, "ME", "QE"),
        "last_return": np.where(monthly, "2026-08-31", "2026-06-30"),
        "periods": np.where(monthly, 60, 20),
        "observed": np.where(monthly, np.nan, -.1), "fitted": -.2,
    }, index=ids)


def _texts(fig):
    """Collect displayed words in figure, table and axis objects."""
    words = [t.get_text() for t in fig.findobj(plt.Text)]
    words.extend(cell.get_text().get_text() for ax in fig.axes for table in ax.tables
                 for cell in table.get_celld().values())
    return " ".join(words)


@pytest.mark.parametrize("count, expected", [(1, [1]), (15, [15]), (16, [15, 1]),
                                             (31, [15, 15, 1])])
def test_all_ids_and_stable_ties(market, count, expected):
    """Page boundaries preserve every modelled holding exactly once."""
    x = compute_factor_exposure(_snapshot(market, n=count), _spec())
    pages = iter_factor_exposure_pages(x, start_page=7)
    sizes, ids = [], []
    for num, (title, fig) in enumerate(pages, 7):
        try:
            assert any(t.get_text() == str(num) and t.get_position() == (.96, .027)
                       for t in fig.texts)
            if num == 7:
                continue
            assert "Current exposures" in title and "Monthly" not in _texts(fig)
            cells = fig.axes[0].tables[0].get_celld()
            block = [cell.get_text().get_text() for (i, j), cell in cells.items() if i and not j]
            sizes.append(len(block))
            ids.extend(block)
        finally:
            plt.close(fig)
    assert sizes == expected
    assert ids == list(x.holdings.total.abs().sort_values(ascending=False, kind="stable").index)


def test_native_pages_and_curve(market):
    """Check labels, actual data coordinates, precision and two reporting calendars."""
    x = compute_factor_exposure(_snapshot(market, n=23), _spec())
    history = _history(x.holdings.index)
    config = FactorExposureReportConfig(
        history=history, portfolio_name="Long " * 40, factor_label="An example " * 10,
        estimation_start="2020-01-31", estimation_end="2026-08-31",
        span_months=36, loading_spans={"ME": 36, "QE": 12})
    history.iloc[0, 0] = "QE"
    titles = []
    for i, (title, fig) in enumerate(iter_factor_exposure_pages(x, config)):
        try:
            fig.canvas.draw()
            titles.append(title)
            text = _texts(fig)
            assert "AI exposure" not in text and "31 Jan 2020" in text
            if not i:
                curve = fig.axes[-1]
                np.testing.assert_allclose(curve.lines[0].get_ydata(), x.grid.portfolio_return)
                assert curve.get_xlim() == pytest.approx((-.2, .2))
                assert "20.0%" in text and "+20.00%" in text
                widths = [bar.get_width() for bar in fig.axes[-2].patches]
                np.testing.assert_allclose(widths, [.20] * 8 + [-.05] * 2 + [-.08] * 8)
            elif i == 1:
                assert "14 holdings" in text and "Monthly returns" in title and "—" in text
                assert "+0.50" in text and "+20.00%" in text
            else:
                assert "9 holdings" in text and "Quarterly returns" in title
                assert "30 Jun 2026" in text and "Quarterly fit" in text
        finally:
            plt.close(fig)
    assert len(titles) == 3


def test_summary_only_and_partial_coverage(market):
    """Allow a one-page appendix and keep unknown exposure distinct from fixed cash."""
    x = compute_factor_exposure(_snapshot(market, n=1), replace(_spec(), channel_factor=None))
    coverage = pd.DataFrame({"name": ["One", "Cash", "Other"], "weight": [.4, .1, .5],
                             "status": ["modelled", "fixed_cash", "excluded"],
                             "reason": ["", "", "No history"]}, index=["H0", "H1", "H2"])
    config = FactorExposureReportConfig(coverage=coverage)
    before = plt.get_fignums()
    title, fig = next(iter_factor_exposure_pages(x, config))
    try:
        text = _texts(fig)
        assert "Modelled subtotal" in text and "Fixed cash" in text
        assert "Unknown exposure" in text and "40.00%" in text and "Via Market" not in text
        assert "1 position (" in text and "1 positions" not in text
        assert "1 holding " in text and "Modelled stress returns" in text
        assert len(fig.axes[-2].patches) == 1
    finally:
        plt.close(fig)
    assert plt.get_fignums() == before
    for bad in (coverage.iloc[1:], coverage.assign(weight=1.), coverage.drop(columns="reason")):
        with pytest.raises(ValueError):
            next(iter_factor_exposure_pages(x, replace(config, coverage=bad)))


def test_invalid_history_and_pagination(market):
    """Reject unsupported frequencies, incorrect IDs and forward return dates."""
    x = compute_factor_exposure(_snapshot(market), _spec())
    history = _history(x.holdings.index)
    for h in (history.assign(frequency="DAILY"), history.assign(last_return="2026-09-30"),
              history.rename(index={"H0": "X"}), history.assign(periods=2.5)):
        with pytest.raises(ValueError):
            next(iter_factor_exposure_pages(x, FactorExposureReportConfig(history=h)))
    with pytest.raises(ValueError):
        next(iter_factor_exposure_pages(x, start_page=0))
