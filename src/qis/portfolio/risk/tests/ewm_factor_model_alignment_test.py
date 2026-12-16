"""Regression tests for EWM factor-model input alignment and representation."""

import numpy as np
import pandas as pd
import pytest

import qis


def _make_literal_factor_relation() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return aligned panels satisfying the independent relation ``y = 2x``."""
    index = pd.date_range(
        "2024-01-31",
        periods=6,
        freq="ME",
        tz="UTC",
        name="date",
    )
    factor_returns = pd.DataFrame(
        {"factor": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
        index=index,
    )
    asset_returns = pd.DataFrame(
        {"asset": 2.0 * factor_returns["factor"].to_numpy()},
        index=index,
    )
    return factor_returns, asset_returns


@pytest.mark.parametrize("dtype", ["float64", "Float32", "Float64"])
def test_ewm_factor_model_preserves_aligned_literal_beta(dtype: str) -> None:
    """Keep the exact beta control for valid identically indexed panels."""
    factor_returns, asset_returns = _make_literal_factor_relation()
    model = qis.EwmLinearModel(x=factor_returns.astype(dtype), y=asset_returns.astype(dtype))

    model.fit(span=3, mean_adj_type=qis.MeanAdjType.NONE, warmup_period=0)

    # The first loading is unavailable by construction; every estimable beta stays exactly two.
    expected = pd.DataFrame(
        {"asset": [float("nan"), 2.0, 2.0, 2.0, 2.0, 2.0]},
        index=factor_returns.index,
    )
    pd.testing.assert_frame_equal(model.get_factor_loadings("factor"), expected)


@pytest.mark.parametrize(
    ("mismatch", "as_series"),
    (
        ("reordered", False),
        ("missing_extra", False),
        ("different_length", False),
        ("duplicate_multiplicity", False),
        ("timezone", False),
        ("reordered", True),
    ),
    ids=("reordered", "missing-extra", "different-length", "duplicates", "timezone", "series"),
)
def test_ewm_factor_model_rejects_misaligned_indexes_without_mutating_state(
    mismatch: str,
    as_series: bool,
) -> None:
    """Reject incompatible factor and asset dates before fitting or state assignment.

    Args:
        mismatch: Index incompatibility exercised by the regression cell.
        as_series: Use the constructor's Series-to-DataFrame normalization path.
    """
    factor_returns, asset_returns = _make_literal_factor_relation()
    if mismatch == "reordered":
        asset_returns = asset_returns.iloc[::-1]
    elif mismatch == "missing_extra":
        asset_returns.index = asset_returns.index[:-1].append(
            pd.DatetimeIndex([asset_returns.index[-1] + pd.offsets.MonthEnd()])
        )
    elif mismatch == "different_length":
        asset_returns = asset_returns.iloc[:-1]
    elif mismatch == "duplicate_multiplicity":
        factor_returns.index = pd.DatetimeIndex(
            [factor_returns.index[0], factor_returns.index[0], *factor_returns.index[1:-1]],
            name="date",
        )
        asset_returns.index = pd.DatetimeIndex(
            [
                asset_returns.index[0],
                asset_returns.index[1],
                asset_returns.index[1],
                *asset_returns.index[2:-1],
            ],
            name="date",
        )
    elif mismatch == "timezone":
        asset_returns.index = asset_returns.index.tz_convert("America/New_York")
    else:
        raise AssertionError(f"unsupported test mismatch: {mismatch}")

    x = factor_returns.iloc[:, 0] if as_series else factor_returns
    y = asset_returns.iloc[:, 0] if as_series else asset_returns
    model = qis.EwmLinearModel(x=x, y=y)
    # Snapshot normalized state to prove rejection happens before fitting mutates the model.
    original_x = model.x.copy(deep=True)
    original_y = model.y.copy(deep=True)

    with pytest.raises(
        ValueError, match="x and y pandas index labels and order must match exactly"
    ):
        model.fit(span=3, mean_adj_type=qis.MeanAdjType.NONE, warmup_period=0)

    assert model.loadings is None
    pd.testing.assert_frame_equal(model.x, original_x)
    pd.testing.assert_frame_equal(model.y, original_y)


@pytest.mark.parametrize("mean_adj_type", [qis.MeanAdjType.NONE, qis.MeanAdjType.EWMA])
@pytest.mark.parametrize("nullable_side", ["factors", "assets", "both", "float16", "ordinary"])
def test_ewm_factor_model_fits_floating_panels_through_an_observation_gap(
    mean_adj_type: qis.MeanAdjType, nullable_side: str
) -> None:
    dates = pd.date_range("2024-01-31", periods=7, freq="ME", tz="UTC", name="date")
    factors = pd.DataFrame(
        {"f": [1, 2, -2, np.nan, 4, -1, 2], "g": [-2, 1, 4, np.nan, -1, 2, -3]},
        index=dates,
    ) / 64
    assets = pd.DataFrame(
        {"a": 2 * factors["f"] - factors["g"] / 2,
         "b": factors["f"] / 4 + factors["g"]},
        index=dates,
    )
    if nullable_side in ("factors", "both"):
        factors = factors.astype({"f": "Float32", "g": "Float64"})
    if nullable_side in ("assets", "both"):
        assets = assets.astype({"a": "Float64", "b": "Float32"})
    if nullable_side == "float16":
        factors = factors.astype({"f": "float16", "g": "Float32"})
        assets = assets.astype({"a": "Float64", "b": "float16"})
    before_factors, before_assets = factors.copy(deep=True), assets.copy(deep=True)
    model = qis.EwmLinearModel(x=factors, y=assets)
    model.fit(span=8, mean_adj_type=mean_adj_type, warmup_period=2)

    # The exact linear relations determine the betas for both mean paths. When the entire
    # observation is missing, the preceding moment estimates still imply the same loadings.
    for factor, coefficients in {"f": [2.0, 0.25], "g": [-0.5, 1.0]}.items():
        expected = pd.DataFrame([coefficients] * len(dates), index=dates, columns=assets.columns)
        expected.iloc[:3] = np.nan
        result = model.get_factor_loadings(factor)
        pd.testing.assert_frame_equal(result, expected, rtol=0, atol=1e-10)
    pd.testing.assert_frame_equal(factors, before_factors)
    pd.testing.assert_frame_equal(assets, before_assets)
    pd.testing.assert_frame_equal(model.x, before_factors)
    pd.testing.assert_frame_equal(model.y, before_assets)


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Float32"])
def test_estimate_ewm_factor_model_fits_nullable_prices(dtype: str) -> None:
    dates = pd.date_range("2021-01-31", periods=32, freq="ME", name="date")
    # Powers of two keep the supplied price levels exact in both storage precisions.
    f = np.tile([4, -4, 8, -8], 8)
    g = np.tile([2, 4, -2, -4], 8)
    factor_prices = pd.DataFrame({"f": np.exp2(np.cumsum(f)), "g": np.exp2(np.cumsum(g))},
                                 index=dates).astype(dtype)
    asset_prices = pd.DataFrame(
        {"a": np.exp2(np.cumsum(2 * f - g / 2)), "b": np.exp2(np.cumsum(f / 4 + g))},
        index=dates,
    ).astype(dtype)
    before_factors = factor_prices.copy(deep=True)
    before_assets = asset_prices.copy(deep=True)

    model = qis.estimate_ewm_factor_model(asset_prices, factor_prices, freq="ME", span=8)

    # The price wrapper drops the first log return, then masks the first 21 fitted rows.
    # Log returns computed from Float32 prices can differ in the last few bits.
    tolerance = 2e-6 if dtype == "Float32" else 1e-10
    for factor, coefficients in {"f": [2.0, 0.25], "g": [-0.5, 1.0]}.items():
        expected = pd.DataFrame([coefficients] * (len(dates) - 1), index=dates[1:],
                                columns=asset_prices.columns)
        expected.iloc[:21] = np.nan
        result = model.get_factor_loadings(factor)
        pd.testing.assert_frame_equal(result, expected, rtol=0, atol=tolerance)
    pd.testing.assert_frame_equal(factor_prices, before_factors)
    pd.testing.assert_frame_equal(asset_prices, before_assets)
