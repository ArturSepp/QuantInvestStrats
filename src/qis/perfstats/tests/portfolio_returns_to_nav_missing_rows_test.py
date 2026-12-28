"""Fully missing rows of ``qis.portfolio_returns_to_nav`` follow ``qis.to_portfolio_returns``.

A date on which every contribution is missing has a missing portfolio return in both functions,
rather than a zero return in one and a missing return in the other. The NAV starts at one on
the first row, is carried flat through an interior missing row, and ends at the last date with
an observed contribution. Direct ``qis.returns_to_nav`` retains the full calendar with a missing
final value. Expected paths are hand products.
"""

import numpy as np
import pandas as pd
import pytest

import qis


_DATES = pd.date_range('2024-01-31', periods=6, freq='ME')


def _contributions() -> pd.DataFrame:
    """Per-asset contributions with missing first, interior and trailing rows."""
    return pd.DataFrame({'a': [np.nan, 0.01, 0.02, np.nan, -0.01, np.nan],
                         'b': [np.nan, 0.03, np.nan, np.nan, 0.02, np.nan]}, index=_DATES)


def test_fully_missing_rows_are_missing_in_both_aggregations() -> None:
    """The two NAVs agree through the last contribution and differ on the final date."""
    contributions = _contributions()
    weights = pd.DataFrame(1.0, index=_DATES, columns=contributions.columns)
    portfolio_returns = qis.to_portfolio_returns(weights=weights, returns=contributions)

    nav = qis.portfolio_returns_to_nav(returns=contributions)

    expected = pd.Series([1.0, 1.04, 1.04 * 1.02, 1.04 * 1.02, 1.04 * 1.02 * 1.01],
                         index=_DATES[:5])
    pd.testing.assert_series_equal(nav, expected, check_exact=False, rtol=1e-14,
                                   check_names=False, check_freq=False)
    assert portfolio_returns.iloc[[0, 3, 5]].isna().all()
    reference = qis.returns_to_nav(
        returns=portfolio_returns.fillna({_DATES[0]: 0.0}), init_period=None
    )
    pd.testing.assert_series_equal(
        nav, reference.loc[: _DATES[4]], check_names=False, check_freq=False
    )
    pd.testing.assert_index_equal(reference.index, _DATES)
    assert pd.isna(reference.loc[_DATES[5]])


def test_first_row_contribution_is_discarded() -> None:
    """With init_period=1 the NAV is one on the first row whether or not it is observed."""
    contributions = _contributions().fillna({'a': 0.0, 'b': 0.0}).iloc[1:3]

    nav = qis.portfolio_returns_to_nav(returns=contributions)

    np.testing.assert_allclose(nav.to_numpy(), [1.0, 1.02], rtol=1e-14)


@pytest.mark.parametrize('asset_dtype,cash_dtype', [
    ('Float32', 'Float32'), ('Float64', 'Float64'), ('Float32', 'float64'),
])
def test_portfolio_returns_to_nav_aggregates_nullable_floats(
    asset_dtype: str, cash_dtype: str,
) -> None:
    """Keep carry and trailing-gap behavior for nullable floating contributions."""
    dates = _DATES[:5]
    contributions = pd.DataFrame({
        'asset': pd.array([None, 0.125, None, -0.25, None], dtype=asset_dtype),
        'cash': pd.array([None, None, None, 0.125, None], dtype=cash_dtype),
    }, index=dates)
    original = contributions.copy()
    dtype = 'float32' if asset_dtype == cash_dtype == 'Float32' else 'float64'
    expected = pd.Series([1., 1.125, 1.125, 0.984375], index=dates[:4], dtype=dtype, name=0)

    nav = qis.portfolio_returns_to_nav(contributions)

    pd.testing.assert_series_equal(nav, expected, check_exact=True)
    pd.testing.assert_frame_equal(contributions, original, check_exact=True)


def test_nullable_contributions_export_once_without_an_object_matrix(monkeypatch) -> None:
    """Avoid boxing an entire portfolio before exporting the numeric values."""
    contributions = _contributions().astype({'a': 'Float32', 'b': 'Float64'})
    export = contributions.to_numpy
    dtypes = []

    def record_export(*args, **kwargs):
        values = export(*args, **kwargs)
        dtypes.append(values.dtype)
        return values

    monkeypatch.setattr(contributions, 'to_numpy', record_export)
    qis.portfolio_returns_to_nav(contributions)

    assert dtypes == [np.dtype('float64')]
