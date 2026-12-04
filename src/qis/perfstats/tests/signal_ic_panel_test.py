"""Cross-check both axes of a matched panel and the changing-basket null."""
import itertools
import json
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from qis.perfstats.signal_ic import (
    compute_dated_ic_dispersion, compute_matched_signal_ic, compute_per_asset_ic,
)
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


@pytest.mark.parametrize('method', ['pearson', 'spearman'])
def test_ts_slopes_use_the_matched_original_units_and_audit_exclusions(method):
    panel = _observations().query("asset == 'A'").copy()
    panel['payoff'] = panel.raw - panel.hedge
    # Overlapping defects count once. A missing sibling score affects every target sample.
    panel.loc[panel.index[-1], ['other', 'raw']] = np.nan
    options = dict(signals=['score', 'other'], targets=['raw', 'hedge', 'payoff'],
                   reference_target='raw', min_dates=3, method=method)
    table = compute_per_asset_ic(panel, **options, slopes=True)
    default = compute_per_asset_ic(panel, **options)
    pd.testing.assert_frame_equal(table.drop(columns=['slope', 'slope_status']), default)
    assert (table.n_windows == 6).all() and (table.n_eligible == 5).all()
    excluded = table.n_missing_score + table.n_missing_target
    assert (table.n_eligible == excluded + table.n_dates).all()
    rows = table.query("signal == 'score'").set_index(['sample', 'target'])
    sample_targets = {'common': options['targets'], 'available_raw': ['raw'],
                      'raw_vs_hedge': ['raw', 'hedge'], 'raw_vs_payoff': ['raw', 'payoff']}
    for key, row in rows.iterrows():
        sample, target = key
        assert json.loads(row.score_family) == options['signals']
        assert json.loads(row.sample_targets) == sample_targets[sample]
        valid = panel.iloc[:4] if sample == 'available_raw' else panel.iloc[:3]
        assert (row.n_dates, row.n_missing_score, row.n_missing_target) == (
            len(valid), 1, 4 - len(valid))
        design = np.column_stack([np.ones(len(valid)), valid.score])
        expected = np.linalg.lstsq(design, valid[target], rcond=None)[0][1]
        assert row.slope_status == 'ok' and row.slope == pytest.approx(expected)
        assert row.ic == pytest.approx(valid.score.corr(valid[target], method=method))
    common = rows.loc['common']
    assert common.at['raw', 'slope'] == pytest.approx(
        common.at['hedge', 'slope'] + common.at['payoff', 'slope'])
    restored = pd.read_csv(StringIO(table.to_csv(index=False)), parse_dates=['as_of'])
    pd.testing.assert_frame_equal(restored, table, check_dtype=False)


def test_ts_slope_status_and_zero_coverage():
    panel = _observations()
    panel = pd.concat([panel, panel.query("asset == 'A'").assign(asset='D', eligible=False)])
    options = dict(signals=['score'], targets=['raw', 'hedge'], reference_target='raw',
                   min_dates=3, as_of='2024-06-30', slopes=True)
    rows = compute_per_asset_ic(panel, **options).query(
        "sample == 'common' and target == 'hedge'").set_index('asset')
    assert rows.at['B', 'slope_status'] == 'constant_score' and np.isnan(rows.at['B', 'slope'])
    assert rows.at['C', 'status'] == 'constant_target' and np.isnan(rows.at['C', 'ic'])
    assert rows.at['C', 'slope_status'] == 'ok' and rows.at['C', 'slope'] == 0
    assert rows.at['D', 'slope_status'] == 'insufficient_dates' and np.isnan(rows.at['D', 'slope'])
    assert rows.loc['D', ['n_windows', 'n_eligible', 'n_dates']].tolist() == [5, 0, 0]
    empty = compute_per_asset_ic(panel.iloc[:0], **options)
    assert empty.empty and {'slope', 'slope_status', 'n_eligible', 'n_missing_target'} <= set(empty)


def test_ts_slope_extreme_score_units():
    panel = _observations().query("asset == 'A'").copy()
    panel['score'] = np.arange(len(panel)) * 1e-220
    panel['raw'] = 5 + 2 * np.arange(len(panel))
    options = dict(signals=['score'], targets=['raw'], reference_target='raw', min_dates=3,
                   slopes=True)
    estimates = compute_per_asset_ic(panel, **options)
    assert estimates.slope_status.eq('ok').all()
    np.testing.assert_allclose(estimates.slope, 2e220)
    overflow = compute_per_asset_ic(panel.assign(raw=panel.raw * 1e100), **options)
    assert overflow.slope_status.eq('nonfinite_slope').all() and overflow.slope.isna().all()
    np.testing.assert_allclose(overflow.ic, 1)


def test_ts_slope_is_invariant_to_a_large_score_offset():
    panel = _observations().query("asset == 'A'").iloc[:2].copy()
    panel['score'] = [1e16, 1e16 + 2]
    panel['raw'] = [5., 11.]
    result = compute_per_asset_ic(panel, signals=['score'], targets=['raw'],
                                  reference_target='raw', min_dates=2, slopes=True)
    np.testing.assert_allclose(result.slope, 3.)


def test_ts_slopes_by_formation_group_and_realisation_cutoff():
    dates = pd.date_range('2024-01-31', periods=8, freq='ME')
    panel = pd.DataFrame(dict(formation_date=dates[:-1], realisation_date=dates[1:], asset='A',
                              horizon=1, eligible=True, score=[0, 1, 2, 0, 1, 2, 8],
                              raw=[2, 5, 8, 11, 7, 3, 90],
                              sector=['Old'] * 3 + ['New'] * 3 + [None]))
    opts = dict(signals=['score'], targets=['raw'], reference_target='raw', min_dates=3,
                slopes=True, as_of=dates[-1])
    grouped = compute_per_asset_ic(panel, group_by=['sector'], **opts).query("sample == 'common'")
    defined = grouped.dropna(subset=['slope']).set_index('sector')
    assert defined.slope.to_dict() == pytest.approx({'Old': 3., 'New': -4.})
    assert defined.n_dates.to_dict() == {'Old': 3, 'New': 3}
    missing = grouped[grouped.sector.isna()].iloc[0]
    assert missing.n_dates == 1 and missing.slope_status == 'insufficient_dates'
    total = compute_per_asset_ic(panel, **opts)
    assert (total.n_dates == 7).all()
    assert total.slope.iloc[0] == pytest.approx(panel.score.cov(panel.raw) / panel.score.var())
    late = panel.iloc[[0]].assign(formation_date=dates[-1] - pd.Timedelta(days=1),
                                  realisation_date=dates[-1] + pd.Timedelta(days=1), raw=-1e5)
    pd.testing.assert_frame_equal(total, compute_per_asset_ic(pd.concat([panel, late]), **opts))


def test_ts_slopes_have_a_different_axis_from_dated_slopes():
    dates = pd.date_range('2024-01-31', periods=5, freq='ME')
    panel = pd.concat([pd.DataFrame(dict(asset=asset, horizon=1, eligible=True,
                                         formation_date=dates[:-1], realisation_date=dates[1:],
                                         score=level + np.arange(4),
                                         raw=.01 * (level - np.arange(4))))
                       for level, asset in enumerate('ABC')])
    opts = dict(signals=['score'], targets=['raw'], reference_target='raw', slopes=True)
    ts = compute_per_asset_ic(panel, min_dates=3, **opts)
    cs = compute_matched_signal_ic(panel, min_obs_per_date=3, **opts)
    np.testing.assert_allclose(ts.ic, -1)
    np.testing.assert_allclose(cs.ic, 1)
    np.testing.assert_allclose(ts.slope, -.01)
    np.testing.assert_allclose(cs.slope, .01)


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
