"""Calendar age is measured from each asset's actual quotes before any filling."""

import numpy as np
import pandas as pd
import pytest

import qis


@pytest.mark.parametrize("days", [7, 14, 45, 120])
def test_quote_age_is_inclusive_and_causal(days):
    """Filling a row cannot renew the age of the quote, even on irregular dates."""
    start = pd.Timestamp("2024-01-01")
    dates = start + pd.to_timedelta([0, 2, days, days + 1, days + 2, days + 3], unit="D")
    prices = pd.Series([100, None, None, None, 110, 121], index=dates, dtype="Float64")
    limit = pd.Timedelta(days=days)
    expected = pd.Series([100, 100, 100, None, 110, 121], index=dates, dtype="Float64")
    pd.testing.assert_series_equal(qis.prices_at_freq(prices[::-1], max_price_age=limit), expected)
    prefix = qis.prices_at_freq(prices.iloc[:4], max_price_age=limit)
    pd.testing.assert_series_equal(prefix, expected.iloc[:4])
    actual = qis.to_returns(prices, max_price_age=limit)
    np.testing.assert_allclose(actual.to_numpy(dtype=float, na_value=np.nan),
                               [np.nan, 0, 0, np.nan, np.nan, 0.1])


@pytest.mark.parametrize("fill", [False, True])
@pytest.mark.parametrize("log", [False, True])
def test_age_uses_source_dates_and_both_sampled_endpoints(fill, log):
    """A missing boundary can be filled only from a recent source quote."""
    dates = pd.to_datetime(["2024-01-31", "2024-02-22", "2024-03-20",
                            "2024-04-30", "2024-05-31"])
    prices = pd.Series([100.0, 110.0, 115.0, 125.0, 150.0], index=dates)
    actual = qis.to_returns(prices, freq="ME", max_price_age="7D",
                            ffill_nans=fill, is_log_returns=log)
    expected = np.array([np.nan, 0.1, np.nan, np.nan, 0.2])
    np.testing.assert_allclose(actual, np.log1p(expected) if log else expected)


def test_per_asset_limits_are_labelled_and_independent_of_return_frequency():
    """Use the same stale source for two reporting conventions and two quote ages."""
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="D")
    price = pd.Series(100.0, index=dates).where(dates <= "2024-03-21")
    prices = pd.DataFrame({"daily": price, "monthly": price, "quarterly": price})
    ages = pd.Series({"quarterly": "120D", "monthly": "45D", "daily": "7D"})
    freqs = pd.Series({"daily": "ME", "monthly": "ME", "quarterly": "QE"})
    actual = qis.compute_asset_returns_dict(prices, freqs, max_price_age=ages,
                                            is_first_zero=False)
    assert actual["ME"].loc["2024-03-31":, "daily"].isna().all()
    assert actual["ME"].loc["2024-04-30", "monthly"] == 0.0
    assert actual["ME"].loc["2024-05-31":, "monthly"].isna().all()
    assert actual["QE"].loc["2024-06-30", "quarterly"] == 0.0


def test_known_delisting_keeps_only_observed_final_price():
    """A reported settlement survives, while an old price cannot stand in for one."""
    dates = pd.date_range("2024-02-01", periods=4, tz="Europe/Zurich")
    panel = pd.DataFrame({"paid": [100., 80., 90., 95.], "missing": [50., np.nan, 60., 70.],
                          "live": [50., 55., 66., 77.]}, index=dates)
    end = pd.Series({"paid": dates[1], "missing": dates[1], "live": pd.NaT})
    result = qis.to_returns(panel, max_price_age="7D", delisting_date=end)
    np.testing.assert_allclose(result["paid"], [np.nan, -0.2, np.nan, np.nan])
    assert result["missing"].isna().all()
    np.testing.assert_allclose(result["live"], [np.nan, 0.1, 0.2, 77 / 66 - 1])


def test_age_never_reenables_explicit_missing_or_backfilled_prices():
    """The new cap only restricts the existing fill policy."""
    prices = pd.Series([100., np.nan, 110.], index=pd.date_range("2024-01-01", periods=3))
    for kwargs in ({"ffill_nans": False}, {"freq": "D"}, {"max_price_age": "0D"}):
        options = {"max_price_age": "7D", **kwargs}
        pd.testing.assert_series_equal(qis.prices_at_freq(prices, **options), prices)
    with pytest.raises(ValueError, match="bfill"):
        qis.prices_at_freq(prices, max_price_age="7D", fill_na_method="bfill")


@pytest.mark.parametrize("limit", ["-1D", "NaT", "bad", 7, True, pd.NaT])
def test_invalid_price_age_is_rejected(limit):
    """Durations must be explicit and nonnegative."""
    prices = pd.Series([1., 2.], index=pd.date_range("2024-01-01", periods=2))
    with pytest.raises((TypeError, ValueError), match="max_price_age"):
        qis.to_returns(prices, max_price_age=limit)
