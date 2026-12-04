"""Numerical and timing contracts for matched cross-sectional ICs on public synthetic data."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qis.perfstats.signal_diagnostics import compute_ic_timeseries, estimate_signal_diagnostics
from qis.perfstats.signal_ic import compute_matched_signal_ic, compute_signal_ic_summary


def _window():
    return pd.DataFrame({
        'horizon': 1, 'formation_date': '2021-01-31', 'realisation_date': '2021-02-28',
        'asset': list('ABCDEFGHIJ'),
        'eligible': pd.array([True] * 7 + [False, True, None], dtype='boolean'),
        'low_beta': [2, 2, 6, 1, 4, 5, 3, 8, 9, 10],
        'momentum': [2, 5, 4, 1, 6, 3, np.nan, 7, 8, 10],
        'raw': [3, 1, 2, 5, 4, 6, 7, 8, -np.inf, 10],
        'market': [2, 4, 4, 1, 6, np.nan, 5, 2, 1, 2],
        'factor': [8, 4, 9, 5, np.inf, 7, 6, 3, 2, 1],
    })


def _report(frame, **kwargs):
    return compute_matched_signal_ic(
        frame, signals=['low_beta', 'momentum'], targets=['market', 'raw', 'factor'],
        reference_target='raw', **kwargs)


def _correlation(values, outcomes, method):
    """Enumerate average ranks and form the centered cosine independently of scipy."""
    def centered(series):
        x = np.asarray(series, dtype=float)
        if method == 'spearman':
            x = np.array([1 + (x < v).sum() + ((x == v).sum() - 1) / 2 for v in x])
        return x - x.mean()

    x, y = centered(values), centered(outcomes)
    return np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y))


@pytest.mark.parametrize('method', ['spearman', 'pearson'])
def test_samples_ties_breadth_and_paired_differences(method):
    frame = _window().sample(frac=1, random_state=14)
    original = frame.copy(deep=True)
    result = _report(frame, min_obs_per_date=3, method=method)
    result = result.set_index(['sample', 'signal', 'target'])
    names = frame.set_index('asset')
    samples = {
        'common': ('ABCD', ['raw', 'market', 'factor']),
        'raw_vs_market': ('ABCDE', ['raw', 'market']),
        'raw_vs_factor': ('ABCDF', ['raw', 'factor']),
        'available_raw': ('ABCDEF', ['raw']),
    }
    expected_keys = set()
    for sample, (assets, targets) in samples.items():
        section = names.loc[list(assets)]
        for signal in ['low_beta', 'momentum']:
            reference = _correlation(section[signal], section.raw, method)
            for target in targets:
                expected_keys.add((sample, signal, target))
                row = result.loc[(sample, signal, target)]
                ic = _correlation(section[signal], section[target], method)
                assert row.n_assets == len(assets)
                assert (row.status, row.reference_target, row.method) == ('ok', 'raw', method)
                assert row.ic == pytest.approx(ic, abs=1e-12)
                if target == 'raw':
                    assert pd.isna(row.ic_minus_reference)
                else:
                    assert row.ic_minus_reference == pytest.approx(ic - reference, abs=1e-12)
    assert set(result.index) == expected_keys and result.index.is_unique
    pd.testing.assert_frame_equal(frame, original)


def test_one_gap_at_one_horizon_preserves_other_groups_samples_and_dates():
    base = _window().iloc[:5].copy()
    base['factor'] = [2, 5, 3, 1, 4]
    blocks = []
    for fund in ('A', 'B'):
        for horizon, end in [(1, '2021-02-28'), (3, '2021-04-30')]:
            window = base.assign(fund=fund, horizon=horizon, realisation_date=end)
            if fund == 'B':
                window['raw'] *= -1
            blocks.append(window)
    panel = pd.concat(blocks)  # repeated DataFrame index across windows
    options = dict(group_by=['fund'], min_obs_per_date=3)
    complete = _report(panel, **options)
    key = (panel.fund == 'A') & (panel.horizon == 3) & (panel.asset == 'A')
    panel.loc[key, 'market'] = np.nan
    with_gap = _report(panel, **options)

    def affected(table):
        return ((table.fund == 'A') & (table.horizon == 3)
                & table['sample'].isin(['common', 'raw_vs_market']))

    assert complete.loc[affected(complete), 'n_assets'].eq(5).all()
    assert with_gap.loc[affected(with_gap), 'n_assets'].eq(4).all()
    pd.testing.assert_frame_equal(complete.loc[~affected(complete)],
                                  with_gap.loc[~affected(with_gap)])
    for _, group in with_gap.groupby(['fund', 'horizon']):
        assert set(group['sample']) == {'common', 'raw_vs_market', 'raw_vs_factor', 'available_raw'}
    summary = compute_signal_ic_summary(with_gap, group_by=['fund']).summary
    assert len(summary) == len(with_gap)
    assert summary.n_windows.eq(1).all()
    assert summary.n_valid.eq(1).all()

    later = panel.assign(formation_date='2022-01-31', realisation_date='2022-04-30', low_beta=-1)
    combined = _report(pd.concat([panel, later]), **options)
    earlier = combined[combined.formation_date < '2022-01-01'].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier, with_gap)


def test_reasons_are_ordered_and_reference_scale_detects_factor_cancellation():
    frame = _window().iloc[:5].copy()
    frame['momentum'] = 1
    frame['raw'] = [0.25, 0.5, 0.75, 1, 0.75]
    threshold = 8 * np.finfo(float).eps
    frame['market'] = [0, threshold / 4, threshold / 2, threshold, 0]
    frame['factor'] = frame.raw - frame.raw

    def common(data, **kwargs):
        out = _report(data, **kwargs)
        return out.loc[out['sample'] == 'common'].set_index(['signal', 'target'])

    values = common(frame)
    assert values.loc[('momentum', 'market'), 'status'] == 'constant_score'
    assert values.loc[('low_beta', 'market'), 'status'] == 'constant_target'
    assert values.loc[('low_beta', 'factor'), 'status'] == 'constant_target'
    assert values.loc[('low_beta', 'raw'), 'status'] == 'ok'
    assert values.loc[('low_beta', 'market'), ['ic', 'ic_minus_reference']].isna().all()
    frame.loc[frame.index[3], 'market'] = np.nextafter(threshold, np.inf)
    assert common(frame).loc[('low_beta', 'market'), 'status'] == 'ok'
    assert common(frame, min_obs_per_date=6).status.eq('insufficient_assets').all()

    frame['raw'] = 1
    undefined_ref = common(frame)
    row = undefined_ref.loc[('low_beta', 'market')]
    assert row.status == 'ok' and np.isfinite(row.ic) and pd.isna(row.ic_minus_reference)
    none = _report(frame.assign(eligible=False))
    assert len(none) == 16 and none.n_assets.eq(0).all()
    assert none.status.eq('insufficient_assets').all() and none.ic.isna().all()


@pytest.mark.parametrize('method', ['spearman', 'pearson'])
def test_formation_scores_agree_with_legacy_one_period_ic(method):
    rng = np.random.default_rng(4329)
    dates = pd.date_range('2020-01-31', periods=12, freq='ME')
    assets = list('ABCDEFGH')
    scores = pd.DataFrame(rng.normal(size=(len(dates), len(assets))), index=dates, columns=assets)
    noise = rng.normal(size=scores.shape)
    returns = 0.025 * scores.shift(1).fillna(0.0) + 0.02 * noise
    legacy_result = estimate_signal_diagnostics({'ME': returns}, scores, horizons=(1,))
    legacy = compute_ic_timeseries(legacy_result, method=method)['1']
    blocks = [pd.DataFrame({
        'asset': assets, 'horizon': 1, 'formation_date': start, 'realisation_date': end,
        'eligible': True, 'score': scores.loc[start].to_numpy(), 'raw': returns.loc[end].to_numpy(),
    }) for start, end in zip(dates[:-1], dates[1:])]
    dated = compute_matched_signal_ic(pd.concat(blocks), signals=['score'], targets=['raw'],
                                      reference_target='raw', method=method)
    common = dated.loc[dated['sample'] == 'common'].set_index('realisation_date')
    assert common.index.tolist() == legacy.index.tolist() == list(dates[1:])
    np.testing.assert_array_equal(common.n_assets, legacy.n)
    np.testing.assert_allclose(common.ic, legacy.IC, atol=1e-12, rtol=1e-12)
    assert dated.ic_minus_reference.isna().all()


def test_scale_and_breadth_are_specific_to_each_matched_sample():
    frame = _window().iloc[:3].assign(raw=[1.0, 2.0, 1e14], market=[0.0, 0.01, np.nan])
    args = dict(signals=['momentum'], targets=['market', 'raw'], reference_target='raw',
                min_obs_per_date=2)
    rows = compute_matched_signal_ic(frame, **args).set_index(['sample', 'target'])
    assert rows.at[('raw_vs_market', 'market'), 'n_assets'] == 2
    assert rows.at[('raw_vs_market', 'market'), 'ic'] == pytest.approx(1.0)
    assert rows.at[('available_raw', 'raw'), 'n_assets'] == 3
    unavailable = compute_matched_signal_ic(frame.assign(market=np.nan), **args)
    assert unavailable.loc[unavailable['sample'] == 'available_raw', 'status'].item() == 'ok'
    assert unavailable.loc[unavailable['sample'] != 'available_raw', 'n_assets'].eq(0).all()


def test_single_arbitrary_reference_and_empty_input():
    frame = _window().rename(columns={'raw': 'total_return', 'momentum': 'signal'})
    args = dict(signals=['signal'], targets=['total_return'], reference_target='total_return')
    result = compute_matched_signal_ic(frame, **args)
    assert result['sample'].tolist() == ['common', 'available_total_return']
    empty = compute_matched_signal_ic(frame.iloc[:0], **args)
    assert empty.empty and empty.columns.tolist() == result.columns.tolist()
    assert compute_signal_ic_summary(empty).summary.empty


SIGNALS, TARGETS = ['value', 'quality'], ['raw', 'hedged']


def _thirty_windows():
    """30 monthly windows of 12 assets with correlated scores and two special windows."""
    rng = np.random.default_rng(20261201)
    dates = pd.date_range('2021-01-31', periods=31, freq='ME')
    rows = []
    for start, end in zip(dates[:-1], dates[1:]):
        value = rng.normal(size=12)
        quality = 0.6 * value + 0.8 * rng.normal(size=12)  # correlated scores
        raw = 0.02 * value - 0.01 * quality + 0.05 * rng.normal(size=12)
        hedged = raw - 0.01 * rng.normal(size=12)
        rows += [(1, start, end, f'a{i:02d}', True, value[i], quality[i], raw[i], hedged[i])
                 for i in range(12)]
    panel = pd.DataFrame(rows, columns=['horizon', 'formation_date', 'realisation_date', 'asset',
                                        'eligible', *SIGNALS, *TARGETS])
    panel.loc[panel.asset.eq('a11'), 'eligible'] = False  # never investable
    panel.loc[panel.asset.eq('a00') & (panel.formation_date < dates[5]), 'hedged'] = np.nan
    panel.loc[panel.formation_date.eq(dates[7]), 'value'] = 1.0  # constant score
    two = panel.formation_date.eq(dates[9])  # two score levels
    panel.loc[two, 'value'] = np.where(panel.loc[two, 'asset'] < 'a06', 0.0, 1.0)
    common_names = panel[panel.eligible & panel[[*SIGNALS, *TARGETS]].notna().all(axis=1)]
    return dates, panel, common_names


@pytest.mark.parametrize('method', ['pearson', 'spearman'])
def test_hedge_slopes_add_even_when_the_hedge_ic_is_undefined(method):
    panel = _window().iloc[:5].copy()
    panel['hedge'] = 0.125
    panel['adjusted'] = panel.raw - panel.hedge
    args = dict(signals=['low_beta', 'momentum'], targets=['raw', 'adjusted', 'hedge'],
                reference_target='raw', method=method, slopes=True)
    rows = compute_matched_signal_ic(panel, **args).query("sample == 'common'")
    hedge = rows.loc[rows.target == 'hedge']
    assert hedge.status.eq('constant_target').all() and hedge.ic.isna().all()
    assert (hedge[['slope', 'joint_slope']] == 0.0).all().all()
    for field in ['slope', 'joint_slope']:
        wide = rows.pivot(index='signal', columns='target', values=field)
        np.testing.assert_allclose(wide.raw, wide.adjusted + wide.hedge)

    # IC's numerical target tolerance must not erase a small, identifiable slope.
    panel['hedge'] = panel.low_beta * 1e-18
    tiny = compute_matched_signal_ic(panel, **args).query(
        "sample == 'common' and target == 'hedge' and signal == 'low_beta'").iloc[0]
    assert tiny.status == 'constant_target'
    np.testing.assert_allclose([tiny.slope, tiny.joint_slope], 1e-18, atol=0, rtol=1e-12)

    panel['momentum'] = panel.low_beta
    collinear = compute_matched_signal_ic(panel, **args).query("target == 'hedge'")
    assert collinear.slope.notna().all() and collinear.joint_slope.isna().all()


def test_slopes_against_direct_regressions():
    dates, panel, names = _thirty_windows()
    args = dict(signals=SIGNALS, targets=TARGETS, reference_target='raw')
    dated = compute_matched_signal_ic(panel, slopes=True, **args)
    assert dated.columns[-3:].tolist() == ['ic_minus_reference', 'slope', 'joint_slope']
    pearson = compute_matched_signal_ic(panel, method='pearson', **args)
    pearson = pearson.loc[pearson['sample'] == 'common'].set_index(
        ['formation_date', 'signal', 'target']).ic
    common = dated.loc[dated['sample'] == 'common']
    compared = 0
    for row in common.itertuples(index=False):
        if pd.isna(row.slope):
            continue
        window = names.loc[names.formation_date == row.formation_date]
        x, y = window[row.signal].to_numpy(), window[row.target].to_numpy()
        assert row.slope == pytest.approx(stats.linregress(x, y).slope, abs=1e-10, rel=0)
        ratio = y.std(ddof=1) / x.std(ddof=1)
        ic = pearson.loc[(row.formation_date, row.signal, row.target)]
        assert row.slope == pytest.approx(ic * ratio, abs=1e-10, rel=0)
        if row.formation_date == dates[7]:
            assert pd.isna(row.joint_slope)
        else:
            design = np.column_stack([np.ones(len(window)), window[SIGNALS].to_numpy()])
            joint = np.linalg.lstsq(design, y, rcond=None)[0][1 + SIGNALS.index(row.signal)]
            assert row.joint_slope == pytest.approx(joint, abs=1e-9, rel=0)
            assert abs(row.joint_slope - row.slope) > 1e-6
        compared += 1
    assert compared == 118
    constant = common.loc[common.formation_date == dates[7]]
    assert constant.loc[constant.signal == 'value', 'slope'].isna().all()
    assert constant.joint_slope.isna().all() and len(constant) == 4
    undefined = dated.status.isin(['constant_score', 'insufficient_assets'])
    assert dated.loc[undefined, ['slope', 'joint_slope']].isna().all().all()

    single = compute_matched_signal_ic(panel, signals=['quality'], targets=TARGETS,
                                       reference_target='raw', slopes=True)
    assert single.slope.notna().sum() > 0
    pd.testing.assert_series_equal(single.joint_slope, single.slope, check_names=False,
                                   check_exact=True)

    doubled = compute_matched_signal_ic(panel.assign(double=2 * panel.value), slopes=True,
                                        signals=['value', 'double'], targets=TARGETS,
                                        reference_target='raw')
    assert doubled.joint_slope.isna().all()
    slopes = doubled.set_index(['formation_date', 'sample', 'target', 'signal']).slope.unstack()
    defined = slopes.value.notna()
    assert defined.sum() > 100
    np.testing.assert_allclose(slopes.double[defined], slopes.value[defined] / 2, rtol=1e-12)


def test_bucket_returns_against_qcut():
    dates, panel, names = _thirty_windows()
    dated = compute_matched_signal_ic(panel, signals=SIGNALS, targets=TARGETS,
                                      reference_target='raw', n_quantiles=5)
    columns = [f'quantile_{k}' for k in range(1, 6)] + ['quantile_spread']
    assert dated.columns[-6:].tolist() == columns
    common = dated.loc[dated['sample'] == 'common']
    special = common.formation_date.isin(dates[[7, 9]]) & common.signal.eq('value')
    compared = 0
    for row in common.loc[~special].itertuples(index=False):
        window = names.loc[names.formation_date == row.formation_date]
        means = window.groupby(pd.qcut(window[row.signal], 5, labels=False))[row.target].mean()
        buckets = [getattr(row, f'quantile_{k}') for k in range(1, 6)]
        np.testing.assert_allclose(buckets, means.sort_index().to_numpy(), atol=1e-12, rtol=0)
        assert row.quantile_spread == pytest.approx(buckets[4] - buckets[0], abs=1e-15, rel=0)
        compared += 1
    assert compared == 116
    assert common.loc[special, columns].isna().all().all() and special.sum() == 4
    assert common.loc[special & common.formation_date.eq(dates[9]), 'ic'].notna().all()
    assert dated.loc[dated.status != 'ok', columns].isna().all().all()
    for invalid in (1, 2.5, True, '5'):
        with pytest.raises(ValueError):
            compute_matched_signal_ic(panel, signals=SIGNALS, targets=TARGETS,
                                      reference_target='raw', n_quantiles=invalid)


@pytest.mark.parametrize('settings', [
    {'signals': []}, {'signals': 'momentum'}, {'targets': []}, {'targets': ['raw', 'raw']},
    {'signals': ['raw']}, {'reference_target': 'missing'}, {'signals': ['unavailable']},
    {'group_by': ['signal']}, {'group_by': 'fund'}, {'method': 'kendall'},
    {'min_obs_per_date': True}, {'min_obs_per_date': 1}, {'min_obs_per_date': 2.5},
])
def test_invalid_parameters(settings):
    args = dict(signals=['momentum'], targets=['raw'], reference_target='raw')
    with pytest.raises(ValueError):
        compute_matched_signal_ic(_window(), **{**args, **settings})


def test_invalid_observations():
    frame = _window()
    invalid = [
        pd.concat([frame, frame.iloc[:1]]), frame.assign(realisation_date=frame.formation_date),
        frame.assign(formation_date=pd.NaT), frame.assign(asset=None),
        frame.drop(columns='eligible'), frame.assign(factor=complex(0, 1)),
        frame.assign(low_beta='not a score'),
        pd.concat([frame, frame[['raw']]], axis=1),
    ]
    for panel in invalid:
        with pytest.raises(ValueError):
            _report(panel)
