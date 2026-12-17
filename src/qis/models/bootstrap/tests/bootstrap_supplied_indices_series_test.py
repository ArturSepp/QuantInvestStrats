"""Series inputs, supplied index arrays and random state of the bootstrap entry points.

Each test guards one defect and fails on it alone:

  - ``bootstrap_data`` on a Series with the default ``DF_TO_LIST_ARRAYS`` output raised a numba
    ``TypingError``, because the kernel indexes a two-dimensional array;
  - ``bootstrap_price_data`` with ``SERIES_TO_DF`` repeated the anchor ``num_samples`` times, so
    supplied indices with another number of columns raised a broadcast ``ValueError``;
  - supplied indices outside the rows of the data were read by an ``@njit`` kernel without
    bounds checking and returned adjacent memory as data;
  - a supplied index vector was interpreted as independent scalar draws.

The seed contract is pinned too: ``seed`` drives numba's generator, and numpy's global
generator is neither read nor changed.
"""

# packages
import numpy as np
import pandas as pd
import pytest
# qis / project
from qis.models.bootstrap.bootstrap_numba import (BootstrapOutput,
                                                  BootstrapType,
                                                  bootstrap_data,
                                                  bootstrap_price_data,
                                                  generate_bootstrapped_indices)

DATES = pd.date_range('2024-01-01', periods=8, freq='D')
PRICES = pd.Series([100.0, 101.0, 99.0, 102.0, 104.0, 103.0, 105.0, 107.0], index=DATES,
                   name='asset')
INDICES = np.array([[0, 6], [3, 2], [5, 5], [1, 0], [6, 4]], dtype=np.int64)


@pytest.mark.parametrize('dtype', ['float64', 'Float32', 'Float64'])
def test_bootstrap_data_accepts_a_series_for_list_output(dtype):
    """A Series resamples as a one-column panel."""
    ordinary = PRICES.pct_change().dropna().astype(dtype.lower())
    returns = ordinary.astype(dtype)
    sample = bootstrap_data(data=returns, bootstrapped_indices=INDICES)
    assert len(sample) == INDICES.shape[1]
    for m, path in enumerate(sample):
        assert path.shape == (INDICES.shape[0], 1)
        assert path.dtype == ordinary.dtype
        np.testing.assert_array_equal(path[:, 0], ordinary.to_numpy()[INDICES[:, m]])


def test_series_price_paths_follow_the_supplied_index_columns():
    """The anchor is repeated once per supplied path, whatever ``num_samples`` says."""
    paths = bootstrap_price_data(prices=PRICES, bootstrap_output=BootstrapOutput.SERIES_TO_DF,
                                 bootstrapped_indices=INDICES)
    assert isinstance(paths, pd.DataFrame)
    assert paths.columns.tolist() == ['path_1', 'path_2']
    levels = PRICES.to_numpy()
    returns = levels[1:] / levels[:-1] - 1.0
    for m in range(INDICES.shape[1]):
        # row 0 is the anchor; row k compounds the returns drawn at index rows 1..k
        growth = np.cumprod(1.0 + returns[INDICES[1:, m]])
        expected = levels[-1] * np.concatenate([[1.0], growth])
        np.testing.assert_allclose(paths.iloc[:, m].to_numpy(), expected, rtol=1e-13)


@pytest.mark.parametrize('bootstrap_output', list(BootstrapOutput))
@pytest.mark.parametrize('rank', [0, 1, 3])
def test_bootstrap_data_rejects_supplied_indices_without_two_axes(bootstrap_output, rank):
    """Require explicit row and draw axes in both output modes."""
    indices = {0: np.array(0), 1: INDICES[:, 0], 3: INDICES[..., None]}[rank]
    with pytest.raises(ValueError, match=r'bootstrapped_indices must have shape'):
        bootstrap_data(data=PRICES, bootstrap_output=bootstrap_output,
                       bootstrapped_indices=indices)


@pytest.mark.parametrize(
    'left_dtype,right_dtype,output_dtype',
    [
        ('float64', 'float64', np.float64),
        ('Float32', 'Float32', np.float32),
        ('Float64', 'Float64', np.float64),
        pytest.param('float64', 'Float32', np.float64, id='mixed'),
    ],
)
def test_bootstrap_data_preserves_paired_rows_in_one_supplied_draw(
    left_dtype, right_dtype, output_dtype,
):
    """A paired draw preserves missing positions and common floating precision."""
    level = 3.0 + 2.0 ** -32  # Distinguishes float64 output from an intermediate float32 cast.
    panel = pd.DataFrame({
        'a': pd.Series([1.0, 2.0, level], dtype=left_dtype),
        'b': pd.Series([10.0, np.nan, 30.0], dtype=right_dtype),
    })
    original = panel.copy(deep=True)
    indices = np.array([[2, 0], [1, 0], [2, 0]], dtype=np.int32)[:, :1]
    sample = bootstrap_data(data=panel, num_samples=8, bootstrapped_indices=indices)

    assert len(sample) == 1
    assert sample[0].dtype == np.dtype(output_dtype)
    expected = [[output_dtype(level), 30.0], [2.0, np.nan], [output_dtype(level), 30.0]]
    np.testing.assert_array_equal(sample[0], expected)
    np.testing.assert_array_equal(indices, [[2], [1], [2]])
    pd.testing.assert_frame_equal(panel, original)


def test_bootstrap_price_data_rejects_supplied_index_vector():
    """Price reconstruction uses the same supplied-index shape contract."""
    with pytest.raises(ValueError, match=r'bootstrapped_indices must have shape'):
        bootstrap_price_data(prices=PRICES, bootstrapped_indices=INDICES[:, 0])


@pytest.mark.parametrize('bootstrap_output', list(BootstrapOutput))
@pytest.mark.parametrize('bad', [7, 12, -1])
def test_supplied_indices_outside_the_data_are_refused(bootstrap_output, bad):
    returns = PRICES.pct_change().dropna()
    indices = INDICES.copy()
    indices[2, 1] = bad
    with pytest.raises(ValueError, match='bootstrapped_indices'):
        bootstrap_data(data=returns, bootstrap_output=bootstrap_output,
                       bootstrapped_indices=indices)


def test_seed_does_not_touch_numpy_global_state():
    """numba keeps its own generator: numpy's seed neither changes nor is changed by a draw."""
    kwargs = dict(num_data_index=50, bootstrap_type=BootstrapType.STATIONARY, num_samples=3,
                  index_length=40, block_size=5, seed=9)
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    first = generate_bootstrapped_indices(**kwargs)
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    np.random.seed(456)
    second = generate_bootstrapped_indices(**kwargs)
    np.testing.assert_array_equal(first, second)
