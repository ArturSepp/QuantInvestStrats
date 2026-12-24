"""Check attribution identities and the module's import layer."""
import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from qis.perfstats.signal_ic_attribution import decompose_rank_ic


def test_rank_attribution_with_ties_and_excluded_date():
    dates = pd.date_range('2020-01-31', periods=3, freq='ME')
    scores = pd.DataFrame([[0, 0, 1], [1, 1, 0], [np.nan]*3], index=dates, columns=list('abc'))
    outcome = scores[['c', 'a', 'b']].iloc[::-1]
    weights = pd.Series([3., 1., np.nan], index=dates)
    result = decompose_rank_ic(scores, outcome, weights)
    # Opposite score directions, identical score/outcome rankings on each date.
    # The weighted mean unit rank is half the first unit vector.
    np.testing.assert_allclose(result[['persistent', 'within']].sum(), [.25, .75])
    np.testing.assert_allclose(result.mean_score_rank, [1.75, 1.75, 2.5])
    with pytest.raises(ValueError, match='complete fixed basket'):
        decompose_rank_ic(scores, outcome, weights.fillna(1))


@pytest.mark.parametrize('dtype', ['float64', 'Float64', 'Float32', 'Int64'])
@pytest.mark.parametrize('missing_in', ['scores', 'outcomes'])
def test_rank_attribution_requires_finite_pairs_on_selected_dates(dtype, missing_in):
    """A missing score or outcome invalidates the fixed basket only on a selected date."""
    dates = pd.date_range('2024-01-31', periods=3, freq='ME')
    scores = pd.DataFrame([[1, 2, 3], [1, 2, 3], [3, 1, 2]],
                          index=dates, columns=list('abc'), dtype=dtype)
    outcomes = pd.DataFrame([[3, 2, 1], [1, 3, 2], [1, 3, 2]],
                            index=dates, columns=list('abc'), dtype=dtype)
    weights = pd.Series([1., 2., 1.], index=dates)
    # The complete basket has dated ICs -1, 1/2, -1.
    complete = decompose_rank_ic(scores, outcomes, weights)
    np.testing.assert_allclose(complete[['persistent', 'within']].sum().sum(), -0.25)

    panel = scores if missing_in == 'scores' else outcomes
    panel.loc[dates[1], 'c'] = np.nan
    with pytest.raises(ValueError, match='complete fixed basket'):
        decompose_rank_ic(scores, outcomes, weights)

    # Excluding the incomplete date leaves two perfectly reversed rankings.
    for excluded in (0., np.nan):
        selected = weights.copy()
        selected.loc[dates[1]] = excluded
        parts = decompose_rank_ic(scores, outcomes, selected)
        np.testing.assert_allclose(parts[['persistent', 'within']].sum().sum(), -1.)

    # With varying membership, the middle date ranks only a and b. The three ICs
    # are -1, +1, -1. Asset c has half the date weight for its conditional means.
    parts = decompose_rank_ic(scores, outcomes, weights, varying_membership=True)
    expected = pd.DataFrame(
        [[1.5, 1.5, 1 / 8, -1 / 8], [1.75, 2.25, 3 / 32, 1 / 32],
         [2.5, 1.5, -1 / 16, -1 / 16]],
        index=pd.Index(list('abc'), name='asset'),
        columns=['mean_score_rank', 'mean_outcome_rank', 'persistent', 'within'],
    )
    # Pandas versions differ in whether the within contribution retains a nullable dtype.
    pd.testing.assert_frame_equal(parts, expected, check_dtype=False, rtol=1e-12, atol=1e-15)


def test_varying_membership_conditions_asset_means_on_matched_dates():
    scores = pd.DataFrame([[1., 2., np.nan], [9., 1., 2.]], columns=list('abc'))
    outcomes = pd.DataFrame([[1., 2., 5.], [np.nan, 1., 2.]], columns=list('abc'))
    weights = pd.Series([3., 1.])
    parts = decompose_rank_ic(scores, outcomes, weights, varying_membership=True)
    np.testing.assert_allclose(parts.persistent, [.375, .125, .125])
    np.testing.assert_allclose(parts.within, [0., .375, 0.], atol=1e-15)
    np.testing.assert_allclose(parts.mean_score_rank, [1., 1.75, 2.])
    with pytest.raises(ValueError, match='nonconstant'):
        decompose_rank_ic(scores, outcomes * 0, weights, varying_membership=True)


def test_no_module_level_import_from_the_portfolio_layer():
    # qis/__init__ loads perfstats before portfolio. A module-level import from qis.portfolio
    # would make a re-export of this module from qis.perfstats fail as a circular import.
    module = ast.parse(inspect.getsource(inspect.getmodule(decompose_rank_ic)))
    imported = [node.module for node in module.body if isinstance(node, ast.ImportFrom)]
    imported += [alias.name for node in module.body if isinstance(node, ast.Import)
                 for alias in node.names]
    assert [name for name in imported if name and name.startswith('qis.portfolio')] == []
