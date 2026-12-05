"""Chronological cadence inference for dated risk statistics."""

import numpy as np
import pandas as pd
import pytest

import qis


@pytest.mark.parametrize("positions", [[5, 4, 3, 2, 1, 0], [2, 5, 0, 3, 1, 4]])
def test_compute_te_ir_errors_uses_monthly_cadence_in_any_row_order(positions):
    """Six monthly returns have mean 1% and sample variance 0.00072 in either order."""
    dates = pd.date_range("2024-01-31", periods=6, freq="ME", name="date")
    returns = pd.DataFrame({"active": [-0.02, -0.02, 0.01, 0.01, 0.04, 0.04]}, index=dates)
    unordered = returns.iloc[positions]
    original = unordered.copy()

    te, ir = qis.compute_te_ir_errors(unordered)

    np.testing.assert_allclose(te, [np.sqrt(12 * 0.00072)])
    np.testing.assert_allclose(ir, [np.sqrt(12) * 0.01 / np.sqrt(0.00072)])
    pd.testing.assert_frame_equal(unordered, original)


def test_infer_annualisation_factor_from_df_retains_reversed_semimonth_metadata():
    """Three semi-month ends can resemble a regular 15-day grid."""
    dates = pd.date_range("2024-04-15", periods=3, freq="SME-15")[::-1]
    assert qis.infer_annualisation_factor_from_df(pd.Series(0.0, index=dates)) == 24
