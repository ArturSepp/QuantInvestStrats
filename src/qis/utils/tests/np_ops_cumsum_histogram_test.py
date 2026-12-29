"""Regression tests for the cumulative sum and histogram helpers."""

import numpy as np
import pytest

from qis.utils.np_ops import compute_histogram_data, np_cumsum


@pytest.mark.parametrize("axis", [0, 1])
def test_np_cumsum_matches_numpy(axis: int) -> None:
    """Every element is accumulated, not only the first column."""
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_allclose(np_cumsum(a, axis=axis), np.cumsum(a, axis=axis))


def test_np_cumsum_default_axis() -> None:
    """The default accumulates along the rows."""
    a = np.array([[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(np_cumsum(a), [[1.0, 3.0, 6.0]])


def test_histogram_does_not_contain_the_grid_start() -> None:
    """The shares sum to one wherever the grid starts."""
    a = np.array([85.0, 95.0, 95.0, 115.0])
    hist = compute_histogram_data(a, x_grid=np.array([80.0, 90.0, 100.0, 110.0, 120.0]))
    np.testing.assert_allclose(hist.to_numpy(), [0.0, 0.25, 0.5, 0.0, 0.25])
    np.testing.assert_allclose(hist.index, [80.0, 90.0, 100.0, 110.0, 120.0])
