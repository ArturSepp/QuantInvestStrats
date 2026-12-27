"""EWM covariance on a rebalancing schedule around each asset's inception.

``estimate_rolling_ewma_covar`` returns one full matrix per rebalancing date. For an asset without
data its row and column are missing (NaN) in both the direct and the vol-normalised estimator;
they used to be zero in the direct path, which reads as a riskless asset. On an asset's first
return date adjusted covariance remains unavailable. Both adjusted estimators
require two observed returns. The raw variants keep their first-return rules.
``warmup_period=k`` additionally masks each asset until it has
more than ``k`` returns.
"""

# packages
import numpy as np
import pandas as pd
import pytest

# qis
import qis

_SPAN = 12
_DATES = pd.date_range('2020-01-31', periods=24, freq='ME')
_LATE_START = 6  # position of the late asset's first price


def _prices() -> pd.DataFrame:
    """Two month-end price paths; ``late`` starts at position ``_LATE_START``."""
    rng = np.random.default_rng(11)
    returns = rng.normal(0.0, 0.04, size=(len(_DATES), 2))
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + returns, axis=0), index=_DATES,
                          columns=['early', 'late'])
    prices.iloc[:_LATE_START, 1] = np.nan
    return prices


def _covars(normalised: bool, **kwargs) -> dict:
    return qis.estimate_rolling_ewma_covar(prices=_prices(), returns_freq='ME',
                                           rebalancing_freq='ME', span=_SPAN,
                                           is_apply_vol_normalised_returns=normalised,
                                           apply_an_factor=False, **kwargs)


@pytest.mark.parametrize('normalised', [False, True])
def test_entries_are_missing_before_inception(normalised: bool) -> None:
    """Before the late asset's first return its row and column are NaN, not zero."""
    covars = _covars(normalised)
    first_return_date = _DATES[_LATE_START + 1]
    for date, matrix in covars.items():
        if date < first_return_date:
            assert matrix.loc['late'].isna().all() and matrix['late'].isna().all()
            if date > _DATES[1]:
                assert np.isfinite(matrix.loc['early', 'early'])


@pytest.mark.parametrize('normalised', [False, True])
def test_first_return_is_unavailable_until_the_second_return(normalised: bool) -> None:
    """One return gives no degrees of freedom. Two give the pandas marginal variance."""
    covars = _covars(normalised)
    first, second = _DATES[_LATE_START + 1:_LATE_START + 3]
    assert covars[first].loc['late'].isna().all() and covars[first]['late'].isna().all()
    expected = np.log(_prices()['late']).diff().ewm(span=_SPAN).var()
    np.testing.assert_allclose(covars[second].loc['late', 'late'], expected[second], atol=1e-15)


@pytest.mark.parametrize('normalised', [False, True])
def test_matrices_after_inception_are_finite_and_psd(normalised: bool) -> None:
    """From the late asset's second return on, every matrix is finite and PSD."""
    for date, matrix in _covars(normalised).items():
        if date >= _DATES[_LATE_START + 2]:
            values = matrix.to_numpy()
            assert np.all(np.isfinite(values))
            assert np.linalg.eigvalsh(values).min() > -1e-15


@pytest.mark.parametrize('normalised', [False, True])
def test_warmup_period_masks_each_asset_until_it_has_enough_returns(normalised: bool) -> None:
    """With warmup_period=3 an asset is missing until its fourth return, counted per asset."""
    covars = _covars(normalised, warmup_period=3)
    early_first_warm = _DATES[1 + 3]           # early's first return is at position 1
    late_first_warm = _DATES[_LATE_START + 1 + 3]
    for date, matrix in covars.items():
        assert np.isnan(matrix.loc['early', 'early']) == (date < early_first_warm)
        assert np.isnan(matrix.loc['late', 'late']) == (date < late_first_warm)
        if date < late_first_warm:
            assert np.isnan(matrix.loc['early', 'late'])


@pytest.mark.parametrize('dtype', ['Float32', 'Float64'])
@pytest.mark.parametrize('normalised', [False, True])
@pytest.mark.parametrize('demean', [False, True])
def test_estimate_rolling_ewma_covar_accepts_nullable_prices(dtype, normalised, demean):
    """Nullable storage preserves the first covariance and a late asset's complete history."""
    dates = pd.date_range('2024-01-31', periods=6, freq='ME')
    increments = np.array([0.1, -0.05, 0.025])
    prices = pd.DataFrame(
        100.0 * np.exp(np.outer(np.arange(len(dates)), increments)),
        index=dates,
        columns=[7, 'hedge', 'late'],
    ).astype(dtype)
    prices.loc[dates[:2], 'late'] = pd.NA
    prices.loc[dates[4], 'late'] = pd.NA
    before = prices.copy(deep=True)
    options = dict(
        returns_freq='ME', rebalancing_freq='ME', span=3, demean=demean,
        is_apply_vol_normalised_returns=normalised, apply_an_factor=False,
    )

    actual = qis.estimate_rolling_ewma_covar(prices, **options)
    ordinary = qis.estimate_rolling_ewma_covar(prices.astype(dtype.lower()), **options)
    assert list(actual) == list(ordinary) == list(dates[1:])

    # One observation supports only a raw moment.
    first = np.full((3, 3), np.nan)
    if not demean:
        scale = 1.0 if normalised else 0.5
        first[:2, :2] = scale * np.outer(increments[:2], increments[:2])
    pd.testing.assert_frame_equal(
        actual[dates[1]], pd.DataFrame(first, index=prices.columns, columns=prices.columns),
        rtol=3e-5, atol=1e-10,
    )
    for date in dates[1:]:
        pd.testing.assert_frame_equal(actual[date], ordinary[date])
    pd.testing.assert_frame_equal(prices, before)
