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
    """In-range samples have unit total share even when the grid starts above zero."""
    a = np.array([85.0, 95.0, 95.0, 115.0])
    hist = compute_histogram_data(a, x_grid=np.array([80.0, 90.0, 100.0, 110.0, 120.0]))
    np.testing.assert_allclose(hist.to_numpy(), [0.0, 0.25, 0.5, 0.0, 0.25])
    np.testing.assert_allclose(hist.index, [80.0, 90.0, 100.0, 110.0, 120.0])


def test_histogram_nonuniform_grid() -> None:
    """Use each supplied edge and keep shares relative to the entire sample."""
    grid = np.array([0.0, 1.0, 10.0])
    a = np.array([0.5, 2.0, 4.0, 8.0])
    hist = compute_histogram_data(a, x_grid=grid)
    np.testing.assert_array_equal(hist.index, grid)
    np.testing.assert_allclose(hist.to_numpy(), [0.0, 0.25, 0.75])


def test_histogram_boundaries_and_outliers() -> None:
    """Interior edges start bins, the final edge is included and outliers reduce the sum."""
    a = np.array([-1.0, 0.0, 1.0, 10.0, 11.0])
    hist = compute_histogram_data(a, x_grid=np.array([0.0, 1.0, 10.0]))
    np.testing.assert_allclose(hist.to_numpy(), [0.0, 0.2, 0.4])


def test_histogram_requires_a_bin() -> None:
    """A single edge cannot define a bin."""
    with pytest.raises(ValueError):
        compute_histogram_data(np.array([1.0]), x_grid=np.array([0.0]))
