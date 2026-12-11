"""Regression tests for reopening QIS-written portfolio CSV files."""

import pandas as pd
import pytest

from qis.portfolio.portfolio_data import PortfolioData


@pytest.mark.parametrize("class_labels", [None, ("NA", "Equity"), ("001", "")])
@pytest.mark.parametrize("tickers", [("NA", "001"), ("001", "002")])
def test_portfolio_data_load_restores_group_labels(tmp_path, monkeypatch, class_labels, tickers):
    """Reopening a save keeps the written group mapping and financial panels."""
    monkeypatch.chdir(tmp_path)
    dates = pd.date_range("2024-01-02", periods=4)
    nav = pd.Series([100.0, 103.0, 102.0, 105.0], index=dates, name="Strategy")
    prices = pd.DataFrame(
        {tickers[0]: [10.0, 11.0, 12.0, 13.0], tickers[1]: [21.0, 22.0, 23.0, 24.0]},
        index=dates,
    )
    groups = None if class_labels is None else pd.Series(class_labels, index=prices.columns)
    PortfolioData(nav=nav, prices=prices, group_data=groups).save("saved")
    reopened = PortfolioData.load("saved")
    pd.testing.assert_series_equal(reopened.nav, nav, check_freq=False)
    pd.testing.assert_frame_equal(reopened.prices, prices, check_freq=False)
    assert reopened.group_data.index.equals(prices.columns)
    expected_labels = list(prices.columns if class_labels is None else class_labels)
    for actual, expected in zip(reopened.group_data, expected_labels):
        if expected:
            assert actual == expected
        else:
            assert pd.isna(actual)


def test_portfolio_data_load_uses_default_groups_when_group_file_is_missing(tmp_path, monkeypatch):
    """A saved portfolio can still reopen without its optional group file."""
    monkeypatch.chdir(tmp_path)
    nav = pd.Series([100.0, 101.0], index=pd.date_range("2024-01-02", periods=2), name="Strategy")
    PortfolioData(nav=nav).save("saved")
    (tmp_path / "saved_group_data.csv").unlink()
    assert PortfolioData.load("saved").group_data.to_dict() == {"Strategy": "Strategy"}
