"""Cross-check both axes of a matched panel and the changing-basket null."""
import itertools

import numpy as np
import pandas as pd
import pytest

from qis.perfstats.signal_ic import compute_dated_ic_dispersion, compute_per_asset_ic
from qis.perfstats.signal_ic_attribution import decompose_signal_covariance


def _observations():
    dates = pd.date_range('2024-01-31', periods=7, freq='ME')
    panel = pd.DataFrame({
        'formation_date': dates[:-1], 'realisation_date': dates[1:], 'horizon': 1,
        'asset': 'A', 'eligible': [True, True, True, True, False, True],
        'score': [3, 1, 1, 4, 0, 9], 'other': [0, 1, 1, 2, 9, 0],
        'raw': [4, 1, 3, 2, 5, 9], 'hedge': [3, 2, 1, np.nan, 6, -8]})
    return pd.concat([panel, panel.assign(asset='B', score=1),
                      panel.assign(asset='C', hedge=0)])


@pytest.mark.parametrize('method', ['pearson', 'spearman'])
def test_per_asset_common_dates_and_cutoff(method):
    panel = _observations()
    options = dict(signals=['score', 'other'], targets=['raw', 'hedge'], reference_target='raw',
                   method=method, min_dates=3, as_of='2024-06-30')
    table = compute_per_asset_ic(panel, **options).query("signal == 'score'")
    rows = table.set_index(['asset', 'sample', 'target'])
    raw = rows.loc['A', 'common', 'raw']
    assert raw.n_dates == 3
    assert raw.ic == pytest.approx(pd.Series([3, 1, 1]).corr(pd.Series([4, 1, 3]), method=method))
    adjusted = rows.loc['A', 'common', 'hedge']
    assert adjusted.ic_minus_reference == pytest.approx(adjusted.ic - raw.ic)
    assert rows.loc['A', 'available_raw', 'raw'].n_dates == 4
    assert rows.loc['B', 'common', 'raw'].status == 'constant_score'
    assert rows.loc['C', 'common', 'hedge'].status == 'constant_target'
    short = compute_per_asset_ic(panel, **{**options, 'min_dates': 4})
    assert short.query("asset == 'A' and sample == 'common'").status.eq('insufficient_dates').all()


def test_two_way_covariance_matches_conditional_covariances():
    s = pd.DataFrame([[1, 4, -2], [6, 1, -1], [2, 3, 9], [1, 5, -3]])
    r = pd.DataFrame([[3, -2, 9], [3, 5, 1], [4, 2, 0], [1, 1, 2]])
    result = decompose_signal_covariance(s, r.iloc[::-1, ::-1])

    def cov(a, b):
        return np.cov(a, b, ddof=0)[0, 1]

    total = cov(s.to_numpy().ravel(), r.to_numpy().ravel())
    cs = np.mean([cov(s.loc[t], r.loc[t]) for t in s.index])
    ts = np.mean([cov(s[i], r[i]) for i in s])
    assert result[['pooled', 'persistent', 'common', 'within']].to_numpy() == pytest.approx(
        [total, total - ts, total - cs, cs + ts - total])
    with pytest.raises(ValueError, match='finite'):
        decompose_signal_covariance(s, r.mask(r == 0))
    with pytest.raises(ValueError, match='labels'):
        decompose_signal_covariance(s, r.rename(columns={0: 'different'}))


def test_dispersion_null_matches_enumerated_permutations():
    sizes = [3, 4, 6]
    dated = pd.DataFrame({'n_assets': [*sizes, 0], 'ic': [-.5, .25, .1, np.nan],
                          'realisation_date': pd.date_range('2024-01-31', periods=4, freq='ME'),
                          'sample': 'common', 'signal': 'score', 'target': 'raw', 'horizon': 1})
    out = compute_dated_ic_dispersion(dated).iloc[0]
    null = []
    for n in sizes:
        ranks = np.arange(n) - (n - 1) / 2
        null.append(np.mean([(ranks @ order / (ranks @ ranks)) ** 2
                             for order in itertools.permutations(ranks)]))
    assert out.n_dates == 3
    assert out.null_std == pytest.approx(np.sqrt(np.mean(null)))
    assert out.observed_std == pytest.approx(np.std([-.5, .25, .1], ddof=1))
    assert out.dispersion_ratio == pytest.approx(out.observed_std / out.null_std)
    assert np.isnan(compute_dated_ic_dispersion(dated.iloc[:1]).iloc[0].dispersion_ratio)
    constant = compute_dated_ic_dispersion(dated.assign(ic=[.1, .1, .1, np.nan]))
    assert constant.iloc[0].dispersion_ratio == 0
    with pytest.raises(ValueError, match='n_assets'):
        compute_dated_ic_dispersion(dated.assign(n_assets=2.5))
