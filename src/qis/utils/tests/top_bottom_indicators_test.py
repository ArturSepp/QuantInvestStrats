"""Regression tests for top and bottom indicators of rows with missing values."""

import numpy as np
import pandas as pd
import pytest

from qis.utils.df_to_weights import df_to_top_bottom_n_indicators

NAN = np.nan


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([5.0, 4.0, 3.0, 2.0, 1.0], [1.0, 1.0, 0.0, -1.0, -1.0]),
        ([5.0, 4.0, 3.0, 2.0, NAN], [1.0, 1.0, -1.0, -1.0, NAN]),
        ([5.0, 4.0, 3.0, NAN, NAN], [1.0, 0.0, -1.0, NAN, NAN]),
        ([5.0, NAN, NAN, NAN, 1.0], [1.0, NAN, NAN, NAN, -1.0]),
        ([NAN, NAN, 7.0, NAN, NAN], [NAN, NAN, 0.0, NAN, NAN]),
        ([NAN, NAN, NAN, NAN, NAN], [NAN, NAN, NAN, NAN, NAN]),
    ],
    ids=["five", "four", "three", "two", "one", "none"],
)
def test_top_and_bottom_do_not_overlap(values: list[float], expected: list[float]) -> None:
    """The best assets of a sparse row must not get the weight of the bottom assets."""
    df = pd.DataFrame([values], columns=list("ABCDE"))
    result = df_to_top_bottom_n_indicators(df, num_top_assets=2)
    pd.testing.assert_frame_equal(result, pd.DataFrame([expected], columns=df.columns))


@pytest.mark.parametrize(
    ("is_top_and_bottom", "expected"),
    [(True, [-1.0, 0.0, 1.0]), (False, [0.0, 0.0, 1.0])],
)
def test_series_input(is_top_and_bottom: bool, expected: list[float]) -> None:
    """A Series is one row and keeps its index order."""
    scores = pd.Series([1.0, 2.0, 3.0], index=["C", "B", "A"])
    result = df_to_top_bottom_n_indicators(
        scores, num_top_assets=1, is_top_and_bottom=is_top_and_bottom)
    pd.testing.assert_series_equal(result, pd.Series(expected, index=scores.index))
