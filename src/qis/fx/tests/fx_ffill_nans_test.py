"""Missing-price policy for typed FX asset returns and the local/FX return kernel.

Month-end references are calculated directly from fixed price and spot levels, so no provider
data or random sample is needed to check which returns the fill policy leaves missing.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import qis
from qis.fx import FxRatesData


def _inputs() -> tuple[FxRatesData, qis.FxAssetReturnsRequest]:
    """Daily USD and EUR assets gaining 10% a month, with EUR gaining 2% a month on USD."""
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="D")
    months = pd.Series(dates.month - 1, index=dates)
    live = 100.0 * 1.1 ** months
    local = pd.DataFrame({
        "live": live,
        "delisted": live.where(months < 2),
        "gap": live.where(months != 1),
        "late": live.where(months >= 2),
    })
    prices = pd.concat([local.add_suffix("_USD"), local.add_suffix("_EUR")], axis=1)
    data = FxRatesData(
        fx_spots=pd.DataFrame({"USD": 1.0, "EUR": 1.02 ** months}, index=dates),
        domestic_rates=pd.DataFrame({"USD": 0.03, "EUR": 0.01}, index=dates),
    )
    request = qis.FxAssetReturnsRequest(
        prices=prices,
        local_ccys=pd.Series({asset: asset[-3:] for asset in prices.columns}),
        return_type=qis.FxReturnType.REFERENCE_TOTAL,
        coordinate=qis.FxReturnCoordinate.SIMPLE,
        reference_ccy="USD",
    )
    return data, request


@pytest.mark.parametrize("ffill_nans", [False, True])
@pytest.mark.parametrize(
    "coordinate", [qis.FxReturnCoordinate.SIMPLE, qis.FxReturnCoordinate.LOG]
)
def test_fill_policy_against_fixed_levels(
    ffill_nans: bool, coordinate: qis.FxReturnCoordinate
) -> None:
    """Domestic and foreign assets match independent arithmetic, including missing endpoints."""
    data, request = _inputs()
    request = replace(request, coordinate=coordinate, ffill_nans=ffill_nans)
    actual = qis.compute_fx_returns(data, request)["ME"].values

    nan = np.nan
    local = pd.DataFrame(
        {
            "live": [nan, 0.1, 0.1, 0.1, 0.1, 0.1],
            "delisted": ([nan, 0.1, 0.0, 0.0, 0.0, 0.0] if ffill_nans
                         else [nan, 0.1, nan, nan, nan, nan]),
            "gap": ([nan, 0.0, 0.21, 0.1, 0.1, 0.1] if ffill_nans
                    else [nan, nan, nan, 0.1, 0.1, 0.1]),
            "late": [nan, nan, nan, 0.1, 0.1, 0.1],
        },
        index=pd.date_range("2024-01-31", periods=6, freq="ME"),
    )
    # Unhedged in USD, a EUR asset compounds its local return with the 2% spot return.
    foreign = (1.0 + local) * 1.02 - 1.0
    expected = pd.concat([local.add_suffix("_USD"), foreign.add_suffix("_EUR")], axis=1)
    if coordinate is qis.FxReturnCoordinate.LOG:
        expected = np.log1p(expected)
    pd.testing.assert_frame_equal(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "kind",
    [
        dict(return_type=qis.FxReturnType.LOCAL_EXCESS, reference_ccy=None),
        dict(return_type=qis.FxReturnType.REFERENCE_EXCESS, hedge_ratios=0.5),
        dict(return_type=qis.FxReturnType.LOCAL_EXCESS_TRANSLATED),
    ],
    ids=lambda kind: kind["return_type"].value,
)
def test_no_fill_only_removes_returns_that_used_a_filled_price(kind: dict) -> None:
    """Every asset kind keeps the default grid and its returns between observed prices."""
    data, request = _inputs()
    request = replace(request, **kind)
    assert request.ffill_nans is True
    filled = qis.compute_fx_returns(data, request)["ME"]
    unfilled = qis.compute_fx_returns(data, replace(request, ffill_nans=False))["ME"]

    pd.testing.assert_frame_equal(unfilled.periods, filled.periods)
    observed = request.prices.reindex(filled.values.index).notna()
    both_ends = observed & observed.shift(1, fill_value=False)
    assert (filled.values.notna() & ~both_ends).any().any()
    pd.testing.assert_frame_equal(unfilled.values, filled.values.where(both_ends))


@pytest.mark.parametrize("missing_leg", ["local", "fx"])
def test_kernel_reads_each_leg_as_of_without_filling(missing_leg: str) -> None:
    """A date quoted by the other leg alone is not a gap; a missing observation stays one."""
    days = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    months = pd.Series(days.month - 1, index=days)
    weekdays = pd.bdate_range(days[0], days[-1])
    levels = {"local": (100.0 * 1.1 ** months).loc[weekdays], "fx": 1.02 ** months}
    expected = pd.DataFrame(
        {"local": [np.nan, 0.1, 0.1], "fx": [np.nan, 0.02, 0.02]},
        index=pd.date_range("2024-01-31", periods=3, freq="ME"),
    )

    def legs(**options: bool) -> pd.DataFrame:
        """Return both legs of the kernel as one month-end frame."""
        local, fx = qis.compute_local_and_fx_return(levels["local"], levels["fx"], "ME", **options)
        return pd.DataFrame({"local": local, "fx": fx})

    # March 31 is a Sunday quoted by the daily FX rate only: the price is read as of Friday.
    pd.testing.assert_frame_equal(legs(), expected)
    pd.testing.assert_frame_equal(legs(ffill_nans=False), expected)

    # The default carries February 28 into a missing month-end; no fill leaves that leg missing.
    levels[missing_leg].loc["2024-02-29"] = np.nan
    pd.testing.assert_frame_equal(legs(), expected)
    expected[missing_leg] = np.nan
    pd.testing.assert_frame_equal(legs(ffill_nans=False), expected)
