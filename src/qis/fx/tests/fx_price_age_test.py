"""FX updates never refresh an underlying asset's quote date."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import qis


@pytest.mark.parametrize("fill", [False, True])
@pytest.mark.parametrize("log", [False, True])
def test_fx_only_dates_cannot_renew_a_quote(fill, log):
    """Keep the prior Friday at Sunday month-end, then expire an unquoted asset."""
    dates = pd.to_datetime(["2024-02-29", "2024-03-29"])
    prices = pd.Series([100., 110.], index=dates)
    spots = pd.Series([1., 1.02, 1.04, 1.08],
                      index=pd.date_range("2024-02-29", periods=4, freq="ME"))
    local, fx = qis.compute_local_and_fx_return(
        prices, spots, "ME", log, fill, max_price_age="7D")
    expected = np.array([np.nan, 0.1, np.nan, np.nan])
    spot_returns = spots.pct_change(fill_method=None)
    np.testing.assert_allclose(local, np.log1p(expected) if log else expected)
    np.testing.assert_allclose(fx, np.log1p(spot_returns) if log else spot_returns)


@pytest.mark.parametrize("coordinate", list(qis.FxReturnCoordinate))
def test_typed_asset_limits_preserve_fx_cash_and_observed_returns(coordinate):
    """A per-asset age cap applies to both local and translated excess payoffs."""
    dates = pd.date_range("2024-01-01", "2024-04-30", freq="D")
    prices = pd.Series(100.0 + dates.day_of_year, index=dates).where(dates <= "2024-02-20")
    panel = pd.DataFrame({"local": prices, "foreign": prices, "slow": prices})
    data = qis.FxRatesData(pd.DataFrame({"USD": 1., "EUR": 1.01 ** dates.month}, index=dates),
                           pd.DataFrame({"USD": 0.03, "EUR": 0.01}, index=dates))
    ages = pd.Series({"slow": "45D", "foreign": "7D", "local": "7D"})
    request = qis.FxAssetReturnsRequest(
        panel, pd.Series({"local": "USD", "foreign": "EUR", "slow": "EUR"}),
        qis.FxReturnType.REFERENCE_EXCESS, coordinate, "USD", hedge_ratios=0.5,
        diagnostics=True, max_price_age=ages)
    ages[:] = "365D"
    bounded = qis.compute_fx_returns(data, request)["ME"]
    baseline = qis.compute_fx_returns(data, replace(request, max_price_age=None))["ME"]
    assert bounded.values[["local", "foreign"]].isna().all().all()
    pd.testing.assert_series_equal(bounded.values.slow.iloc[:3], baseline.values.slow.iloc[:3])
    assert np.isnan(bounded.values.slow.iloc[-1])
    pd.testing.assert_frame_equal(bounded.periods, baseline.periods)
    for name, leg in baseline.diagnostics.items():
        pd.testing.assert_frame_equal(bounded.diagnostics[name], leg)


def test_known_delisting_stops_fx_translation_after_observed_settlement():
    """The last real payment earns the FX move and there is no subsequent FX-only return."""
    dates = pd.date_range("2024-04-01", periods=4)
    data = qis.FxRatesData(pd.DataFrame({"EUR": [1., 1.1, 1.2, 1.3], "USD": 1.}, index=dates),
                           pd.DataFrame({"USD": 0., "EUR": 0.}, index=dates))
    prices = pd.DataFrame({"asset": [100., 80.]}, index=dates[:2])
    request = qis.FxAssetReturnsRequest(
        prices, "EUR", qis.FxReturnType.REFERENCE_TOTAL, qis.FxReturnCoordinate.SIMPLE,
        "USD", frequency="D", delisting_date=dates[1])
    result = qis.compute_fx_returns(data, request)["D"]
    np.testing.assert_allclose(result.values.asset, [np.nan, 0.8 * 1.1 - 1, np.nan, np.nan])
