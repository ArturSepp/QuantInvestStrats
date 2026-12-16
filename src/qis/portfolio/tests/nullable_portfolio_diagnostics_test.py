"""Diagnostics on the labelled panels retained by the backtester and EWM fit."""

import numpy as np
import pandas as pd
import pytest

import qis


@pytest.fixture(params=["Float32", "Float64", {"A": "Float32", "B": "float64"}],
                ids=["nullable32", "nullable64", "mixed"])
def panel_dtype(request):
    """Exercise homogeneous nullable panels and a nullable/native combination."""
    return request.param


def test_realized_pnl_after_nullable_backtest(panel_dtype):
    """Sell half of both positions after a missing quote and check the cash amounts."""
    dates = pd.date_range("2026-01-01", periods=4, name="date")
    prices = pd.DataFrame({"A": [100.0, np.nan, 120.0, 110.0], "B": [50.0, 48.0, 60.0, 54.0]},
                          index=dates).astype(panel_dtype)
    original = prices.copy()
    weights = pd.DataFrame({"A": [0.5, 0.25], "B": [0.5, 0.25]}, index=dates[[0, 2]])
    with pytest.warns(UserWarning, match="held instruments"):
        portfolio = qis.backtest_model_portfolio(prices, weights)

    costs, realized, mtm, total, trades = portfolio.compute_realized_pnl()

    # Initial units (0.5, 1) halve at NAV 120, realising 0.25 * 20 and 0.5 * 10.
    expected = pd.DataFrame({"A": [0.0, 0.0, 5.0, 5.0], "B": [0.0, 0.0, 5.0, 5.0]},
                            index=dates)
    pd.testing.assert_frame_equal(realized, expected, check_dtype=False)
    np.testing.assert_allclose(costs, [[100.0, 50.0]] * 4)
    np.testing.assert_allclose(trades, [[0, 0], [0, 0], [-0.25, -0.5], [0, 0]])
    np.testing.assert_allclose(mtm, [[0, 0], [np.nan, -2], [5, 5], [2.5, 2]])
    np.testing.assert_allclose(total, [[0, 0], [np.nan, -2], [10, 10], [7.5, 7]])
    pd.testing.assert_frame_equal(portfolio.prices, original)
    pd.testing.assert_frame_equal(prices, original)


@pytest.fixture
def fitted_model(panel_dtype):
    """Fit non-collinear asset returns with a gap after the warm-up."""
    dates = pd.date_range("2026-01-01", periods=9, name="date")
    x = pd.DataFrame({"market": [1, 2, -1, 3, 2, -3, 1, -1, 2]}, index=dates) / 64
    y = pd.DataFrame({"A": [1, 3, 0, 2, 1, np.nan, -1, -2, 1],
                      "B": [2, 0, 1, -1, 3, 2, 0, 1, -2]}, index=dates) / 64
    model = qis.EwmLinearModel(x=x, y=y.astype(panel_dtype))
    model.fit(span=5, warmup_period=1)
    return model


def test_smoothed_alpha_after_nullable_fit(fitted_model):
    """Compare lagged residual smoothing with pandas, including the missing observation."""
    model = fitted_model
    original = model.y.copy()
    predicted = model.get_factor_loadings("market").ffill().shift(1).mul(model.x.market, axis=0)
    residual = original.astype(float) - predicted
    expected = residual.ewm(span=3, adjust=False, ignore_na=True).mean()

    alpha, explained = model.get_factor_alpha(span=3)

    pd.testing.assert_frame_equal(alpha, expected)
    pd.testing.assert_frame_equal(explained, predicted)
    pd.testing.assert_frame_equal(model.y, original)


def test_residual_correlations_after_nullable_fit(fitted_model):
    """Use a direct weighted cross-product of the contemporaneous residuals."""
    model = fitted_model
    original = model.y.copy()
    predicted = model.get_factor_loadings("market").ffill().mul(model.x.market, axis=0)
    residual = (original.astype(float) - predicted).fillna(0.0).to_numpy()
    # Span 3 gives decay 1/2. Missing returns contribute zero to the second moments.
    weights = 0.5 ** np.arange(len(residual) - 1, -1, -1)
    moments = residual.T @ (weights[:, None] * residual)
    scale = np.sqrt(np.diag(moments))
    expected = pd.DataFrame(moments / np.outer(scale, scale),
                            index=original.columns, columns=original.columns)

    corr, average = model.get_model_residuals_corrs(span=3)

    pd.testing.assert_frame_equal(corr, expected)
    expected_average = pd.Series(expected.loc["A", "B"], index=original.columns)
    pd.testing.assert_series_equal(average, expected_average)
    pd.testing.assert_frame_equal(model.y, original)
