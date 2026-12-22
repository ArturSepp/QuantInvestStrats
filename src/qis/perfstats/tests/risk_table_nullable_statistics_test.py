"""Verify that undefined nullable reductions do not hide defined portfolio statistics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import qis


def _prices(dtype):
    return pd.DataFrame(
        {
            "Healthy": [100, 110, 99, 120],
            "Short": [np.nan, np.nan, 100, 110],
            "Gap": [100, np.nan, np.nan, 110],
            "Single": [np.nan, np.nan, np.nan, 100],
            "Absent": [np.nan] * 4,
            "Constant": [100] * 4,
        },
        index=pd.date_range("2024-01-31", periods=4, freq="ME", name="date"),
        dtype=dtype,
    )


@pytest.mark.parametrize("dtype", ["Float64", "Float32", "Int64"])
@pytest.mark.parametrize("return_type", [qis.ReturnTypes.LOG, qis.ReturnTypes.RELATIVE])
def test_compute_risk_table_preserves_defined_nullable_statistics(dtype, return_type):
    """One realised return defines a mean but cannot estimate sample volatility."""
    prices = _prices(dtype)
    before = prices.copy(deep=True)
    params = qis.PerfParams(freq="ME", return_type=return_type)
    risk = qis.compute_risk_table(prices, params)
    ordinary = qis.compute_risk_table(_prices("float64"), params)
    pd.testing.assert_frame_equal(risk, ordinary, check_dtype=False, rtol=1e-5, atol=1e-6)

    stat = qis.PerfStat
    ratios = np.array([1.1, 0.9, 120 / 99])
    simple = ratios - 1.0
    selected = np.log(ratios) if return_type == qis.ReturnTypes.LOG else simple
    expected_vol = np.sqrt(12 * ((selected - selected.mean()) ** 2).sum() / 2)
    for table in (risk, qis.compute_ra_perf_table(prices, params)):
        assert table.index.tolist() == prices.columns.tolist()
        assert table.loc["Healthy", stat.VOL.to_str()] == pytest.approx(expected_vol, abs=1e-6)
        assert table.loc["Short", stat.AVG_ARITH_RETURN.to_str()] == pytest.approx(0.1, abs=1e-6)
        assert table.loc["Short", stat.AN_ARITH_RETURN.to_str()] == pytest.approx(1.2, abs=1e-5)
        assert table.loc["Short", stat.NUM_OBS.to_str()] == 1
        assert pd.isna(table.loc["Short", stat.VOL.to_str()])
        assert pd.isna(table.loc["Short", stat.SHARPE_ARITH.to_str()])
        assert pd.isna(table.loc["Gap", stat.AVG_ARITH_RETURN.to_str()])
        assert table.loc["Constant", stat.VOL.to_str()] == 0.0
        assert pd.isna(table.loc["Constant", stat.MAX_DD_VOL.to_str()])
        assert table.loc[["Single", "Absent"], stat.NUM_OBS.to_str()].tolist() == [0, 0]
    pd.testing.assert_frame_equal(prices, before)


@pytest.mark.parametrize("dtype", ["Float32", "float32"])
@pytest.mark.parametrize("return_type", [qis.ReturnTypes.LOG, qis.ReturnTypes.RELATIVE])
def test_risk_table_float32_sample_moments(dtype, return_type):
    """Compare both bias-corrected moments with pandas on the same realised returns."""
    prices = pd.DataFrame(
        {"Asset": [np.nan, 100, 110, 99, 120, 115, 119]},
        index=pd.date_range("2024-01-31", periods=7, freq="ME"),
        dtype=dtype,
    )
    params = qis.PerfParams(freq="ME", return_type=return_type)
    risk = qis.compute_risk_table(prices, params)
    levels = prices["Asset"].dropna()
    if return_type == qis.ReturnTypes.LOG:
        returns = np.log(levels).diff()
    else:
        returns = levels.pct_change(fill_method=None)
    reference = returns.dropna().astype("float64")
    assert risk.loc["Asset", qis.PerfStat.SKEWNESS.to_str()] == pytest.approx(reference.skew())
    assert risk.loc["Asset", qis.PerfStat.KURTOSIS.to_str()] == pytest.approx(reference.kurt())


@pytest.mark.parametrize("dtype", ["Float64", "Float32", "Int64"])
def test_compute_risk_table_keeps_gross_risk_when_cash_is_unobservable(dtype):
    """Future-only cash cannot supply an observable funding return."""
    prices = _prices(dtype)[["Healthy"]]
    before = prices.copy(deep=True)
    cash = pd.Series(0.04, index=pd.to_datetime(["2025-01-31"]))
    params = qis.PerfParams(freq="ME", return_type=qis.ReturnTypes.RELATIVE, rates_data=cash)
    result = qis.compute_risk_table(prices, params)
    stat = qis.PerfStat
    returns = np.array([0.1, -0.1, 120 / 99 - 1])
    expected_vol = np.sqrt(12 * ((returns - returns.mean()) ** 2).sum() / 2)
    assert result.loc["Healthy", stat.VOL.to_str()] == pytest.approx(expected_vol, abs=1e-6)
    assert result.loc["Healthy", stat.AVG_ARITH_RETURN.to_str()] == pytest.approx(
        returns.mean(), abs=1e-6
    )
    for field in (
        stat.AVG_ARITH_EXCESS_RETURN,
        stat.AN_ARITH_EXCESS_RETURN,
        stat.SHARPE_ARITH_EXCESS,
    ):
        assert pd.isna(result.loc["Healthy", field.to_str()])
    pd.testing.assert_frame_equal(prices, before)


def test_plot_ra_perf_table_displays_known_and_undefined_nullable_statistics():
    prices = _prices("Float64")[["Healthy", "Short"]]
    params = qis.PerfParams(freq="ME", return_type=qis.ReturnTypes.RELATIVE)
    fig = qis.plot_ra_perf_table(
        prices,
        perf_params=params,
        perf_columns=[qis.PerfStat.AVG_ARITH_RETURN, qis.PerfStat.VOL],
    )
    try:
        fig.canvas.draw()
        table = fig.axes[0].tables[0]
        assert table[2, 0].get_text().get_text() == "Short"
        assert table[2, 1].get_text().get_text() == "10.00%"
        assert not table[2, 2].get_text().get_text().strip()
    finally:
        plt.close(fig)
