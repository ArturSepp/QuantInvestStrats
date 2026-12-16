"""A zero principal hedge has no forward cost, even before local rate inception."""

import numpy as np
import pandas as pd
import pytest

import qis


@pytest.mark.parametrize("coordinate", list(qis.FxReturnCoordinate))
def test_unhedged_reference_excess_before_local_rates(coordinate):
    """Compare with translated prices and reference cash across a dated hedge change."""
    dates = pd.date_range("2024-01-31", periods=3, freq="ME")
    prices = pd.DataFrame({"equity": [100., 102., 99.]}, index=dates)
    spots = pd.DataFrame({"USD": 1., "EUR": [1.1, 1.2, 1.15]}, index=dates)
    rates = pd.DataFrame({"USD": 0.05, "EUR": [np.nan, 0.03, 0.04]}, index=dates)
    data = qis.FxRatesData(spots, rates)
    request = qis.FxAssetReturnsRequest(
        prices, "EUR", qis.FxReturnType.REFERENCE_EXCESS, coordinate,
        reference_ccy="USD", diagnostics=True,
        hedge_ratios=pd.DataFrame({"equity": [0., 0.5, 0.]}, index=dates),
    )
    result = qis.compute_fx_returns(data, request)["ME"]
    total = (prices.equity * spots.EUR).pct_change(fill_method=None)
    # The second interval sells half the principal forward at the then-known strike.
    strike = 1.2 * (1 + 0.05 * 31 / 365) / (1 + 0.03 * 31 / 365)
    total.iloc[2] += 0.5 * (strike - 1.15) / 1.2
    cash = 0.05 * dates.to_series().diff().dt.days / 365
    expected = {
        qis.FxReturnCoordinate.SIMPLE: total - cash,
        qis.FxReturnCoordinate.LOG: np.log1p(total) - np.log1p(cash),
        qis.FxReturnCoordinate.CASH_RELATIVE_SIMPLE: (1 + total) / (1 + cash) - 1,
    }[coordinate]
    np.testing.assert_allclose(result.values.equity, expected, atol=1e-15, rtol=0)
    assert pd.isna(result.diagnostics["hedge_cost"].EUR.iloc[1])
    assert pd.isna(data.domestic_rates.EUR.iloc[0])


@pytest.mark.parametrize("is_log", [False, True])
def test_zero_hedge_ignores_only_unused_premiums(is_log):
    """A missing, tiny or full hedge must never be treated as an explicit zero."""
    dates = pd.date_range("2024-01-31", periods=6, freq="ME")
    price = pd.Series([100., 101., 102., 103., 104., 105.], index=dates, name="A")
    spot = pd.Series([1.2, 1.1, 1.15, 1.2, 1.3, 1.25], index=dates)
    premium = pd.Series(np.nan, index=dates)
    hedge = pd.Series([np.nan, 1e-14, 1., 0.5, 0., 1.], index=dates)
    nav, actual = qis.compute_performance_of_local_ccy_asset_in_reference_ccy(
        price, spot, premium, 0., is_log_returns=is_log)
    translated = price * spot
    expected = translated / translated.iloc[0]
    np.testing.assert_allclose(nav, expected, atol=1e-15, rtol=0)
    returns = expected.pct_change(fill_method=None).fillna(0.)
    np.testing.assert_allclose(actual, np.log1p(returns) if is_log else returns, atol=1e-15, rtol=0)
    _, mixed = qis.compute_performance_of_local_ccy_asset_in_reference_ccy(
        price, spot, premium, hedge, is_log_returns=is_log)
    assert mixed.iloc[1:5].isna().all()
    assert mixed.iloc[5] == actual.iloc[5]


def test_only_forward_leg_is_optional_at_zero_hedge():
    """Preserve the cash requirement of excess, translated local and forward payoffs."""
    dates = pd.date_range("2024-01-31", periods=3, freq="ME")
    prices = pd.DataFrame({"a": [100., 102., 104.]}, index=dates)
    spots = pd.DataFrame({"USD": 1., "EUR": [1.1, 1.2, 1.15]}, index=dates)
    rates = pd.DataFrame({"USD": [np.nan, .05, .05], "EUR": [np.nan, .03, .03]}, index=dates)
    data = qis.FxRatesData(spots, rates)
    kinds = qis.FxReturnType
    for kind in (kinds.REFERENCE_TOTAL, kinds.REFERENCE_EXCESS, kinds.LOCAL_EXCESS,
                 kinds.LOCAL_EXCESS_TRANSLATED):
        request = qis.FxAssetReturnsRequest(
            prices, "EUR", kind, qis.FxReturnCoordinate.SIMPLE,
            reference_ccy=None if kind is kinds.LOCAL_EXCESS else "USD",
        )
        got = qis.compute_fx_returns(data, request)["ME"].values.a
        if kind is kinds.REFERENCE_TOTAL:
            assert got.iloc[1] == pytest.approx(102. * 1.2 / (100. * 1.1) - 1.)
        else:
            assert pd.isna(got.iloc[1])
        assert pd.notna(got.iloc[2])
    forward = qis.FxCurrencyReturnsRequest(("EUR",), "USD", kinds.FX_FORWARD)
    payoff = qis.compute_fx_returns(data, forward)["ME"].values.EUR
    assert pd.isna(payoff.iloc[1])
    assert pd.notna(payoff.iloc[2])
