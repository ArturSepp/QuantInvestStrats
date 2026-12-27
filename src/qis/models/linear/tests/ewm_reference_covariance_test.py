"""Test adjusted EW covariance against pandas on common and ragged calendars."""

import numpy as np
import pandas as pd
import pytest

from qis.models.linear.ewm import (
    MeanAdjType, NanBackfill, compute_ewm_covar, compute_ewm_covar_tensor,
)


@pytest.mark.parametrize("span", [12, 52, 260])
def test_complete_matrices(span):
    """The two APIs agree with the pandas covariance at early and mature dates."""
    x = np.random.default_rng(42).normal(0.01, 0.04, (320, 4))
    expected = pd.DataFrame(x).ewm(span=span).cov()
    path = compute_ewm_covar_tensor(x, span=span, mean_adj_type=MeanAdjType.EWMA)
    for t in (0, 1, 12, 51, 319):
        final = compute_ewm_covar(x[:t + 1], span=span, mean_adj_type=MeanAdjType.EWMA)
        np.testing.assert_allclose(path[t], expected.loc[t], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(final, path[t])


@pytest.mark.parametrize("policy", list(NanBackfill))
def test_ragged_covariance(policy):
    """Missing values age the state, and only NAN_FILL hides an established column."""
    x = np.random.default_rng(7).normal(size=(80, 5))
    x[:45, 1] = np.nan
    x[10:20, 2:4] = np.nan
    x[30] = np.nan
    x[-1, 0] = np.nan
    frame = pd.DataFrame(x)
    expected = frame.ewm(span=12).var().to_numpy(copy=True)
    pair = frame[[2, 3]].ewm(span=12).cov()
    if policy == NanBackfill.NAN_FILL:
        expected[~np.isfinite(x)] = np.nan
    options = dict(span=12, nan_backfill=policy, mean_adj_type=MeanAdjType.EWMA)
    path = compute_ewm_covar_tensor(x, **options)
    np.testing.assert_array_equal(compute_ewm_covar(x, **options), path[-1])
    for t, matrix in enumerate(path):
        np.testing.assert_allclose(matrix.diagonal(), expected[t], rtol=0, atol=1e-12)
        valid = np.isfinite(expected[t])
        assert np.isnan(matrix[~valid]).all() and np.isnan(matrix[:, ~valid]).all()
        block = matrix[np.ix_(valid, valid)]
        if block.size:
            np.testing.assert_array_equal(block, block.T)
            assert np.linalg.eigvalsh(block).min() >= -1e-12
        if valid[2]:
            np.testing.assert_allclose(matrix[2:4, 2:4], pair.loc[t], rtol=0, atol=1e-12)


def test_reference_variance_level():
    """Average independent diagonals in batches to avoid a 2000 by 2000 tensor."""
    rng = np.random.default_rng(12)
    total = np.zeros(3)
    for _ in range(50):
        x = rng.standard_normal((52, 40))
        path = compute_ewm_covar_tensor(x, span=52, mean_adj_type=MeanAdjType.EWMA)
        total += np.trace(path[[3, 12, 51]], axis1=1, axis2=2)
    assert np.all(np.abs(total / 2000 - 1.0) < [0.05, 0.03, 0.03])


def test_reference_correlation_and_location():
    """Large constant offsets cannot create variation or a spurious correlation."""
    x = np.array([[1., 4., 1.], [3., 1., 1.], [5., 8., 1.], [2., 7., 1.]])
    expected = pd.DataFrame(x).ewm(alpha=0.25).corr().loc[3]
    options = dict(ewm_lambda=0.75, is_corr=True, mean_adj_type=MeanAdjType.EWMA)
    shifted = x + 1.e9
    for actual in (compute_ewm_covar(shifted, **options),
                   compute_ewm_covar_tensor(shifted, **options)[-1]):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kernel", [compute_ewm_covar_tensor, compute_ewm_covar])
@pytest.mark.parametrize("options", [
    dict(mean_adj_type=MeanAdjType.INSAMPLE),
    dict(mean_adj_type=MeanAdjType.EXPANDING),
    dict(mean_adj_type=MeanAdjType.EWMA, covar0=np.eye(2)),
    dict(mean_adj_type=MeanAdjType.EWMA, span=1),
    dict(mean_adj_type=MeanAdjType.EWMA, span=np.array([12., 36.])),
])
def test_invalid_adjustment(kernel, options):
    with pytest.raises(ValueError):
        kernel(np.ones((4, 2)), **options)


def test_no_second_panel():
    x = np.ones((4, 2))
    with pytest.raises(ValueError):
        compute_ewm_covar(x, b=x, mean_adj_type=MeanAdjType.EWMA)


def test_raw_mode_identity():
    """Explicit NONE retains all existing seeded second moments."""
    x = np.random.default_rng(82).normal(size=(12, 3))
    x[4, 0] = np.nan
    for kernel in (compute_ewm_covar, compute_ewm_covar_tensor):
        for policy in NanBackfill:
            opts = dict(covar0=np.eye(3), nan_backfill=policy)
            expected = kernel(x, **opts)
            actual = kernel(x, mean_adj_type=MeanAdjType.NONE, **opts)
            np.testing.assert_array_equal(actual, expected)
