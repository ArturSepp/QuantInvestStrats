"""Check attribution identities, cross-fitted fold pairing and the module's import layer."""
import ast
import inspect

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from qis.perfstats.forward_return_targets import ForwardReturnAdjustment
from qis.perfstats.signal_ic import compute_signal_ic_summary
from qis.perfstats.signal_ic_attribution import (
    compute_beta_reuse_ic, compute_cross_fit_ic, decompose_rank_ic,
)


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


def test_alternating_month_hedges_against_direct_weighted_least_squares():
    rng = np.random.default_rng(427196)
    dates = pd.date_range('2010-01-31', periods=64, freq='ME')
    x = pd.DataFrame(rng.normal(size=(64, 2)), index=dates, columns=['market', 'bond'])
    y = pd.DataFrame(rng.normal(size=(64, 7)), index=dates, columns=list('abcdefg'))
    decisions = dates[25:]
    report, folds = compute_beta_reuse_ic(
        y, x, decisions, score_factor='market', beta_ewma_span=8, rolling_span=4, horizons=[3])
    for row in folds.itertuples():
        t = dates.get_loc(row.formation_date)
        n = np.arange(t + 1)
        w = np.sqrt((7 / 9) ** (t - n))
        fits = []
        for mask in (n % 2 == 0, n % 2 == 1, n >= 0):
            fits.append(np.linalg.lstsq(x.iloc[n[mask]].values * w[mask, None],
                                        y.iloc[n[mask]].values * w[mask, None], rcond=None)[0])
        k = 0 if row.score_fold == 'A' else 1
        score = -fits[k][0]
        f = x.iloc[t+1:t+4].sum().values
        raw = y.iloc[t+1:t+4].sum().values
        expected = []
        for loadings in (fits[k], fits[1-k]):
            bond = fits[2][1] if row.hedge == 'score_factor' else loadings[1]
            expected.append(spearmanr(score, raw - f[0]*loadings[0] - f[1]*bond).statistic)
        np.testing.assert_allclose([row.same, row.disjoint], expected, atol=1e-12)
    for row in report.summary.query("target == 'same'").itertuples():
        recent = folds.loc[folds.hedge.eq(row.hedge)].groupby('realisation_date')[
            ['same', 'disjoint']].mean().tail(4)
        assert row.n_selected == 4
        delta = recent.same - recent.disjoint
        np.testing.assert_allclose(row.mean_ic_minus_reference, delta.mean())
        assert pd.isna(row.difference_lower)  # Four selected dates are below the default warmup.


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


def _ragged_design():
    rng = np.random.default_rng(20261130)
    dates = pd.date_range('2020-01-31', periods=30, freq='ME')
    assets = [f'a{i}' for i in range(10)] + ['late', 'gone', 'one_fold', 'barred']
    f = pd.DataFrame(rng.normal(0.01, 0.04, (30, 1)), index=dates, columns=['Market'])
    r = pd.DataFrame(rng.normal(0, 0.05, (30, len(assets))), index=dates, columns=assets)
    r.loc[dates[:12], 'late'] = np.nan  # lists after twelve months
    r.loc[dates[20:], 'gone'] = np.nan  # delists after twenty months
    load = {fold: {t: pd.DataFrame({'Market': rng.normal(1, 0.4, len(assets))}, index=assets)
                   for t in dates[:-1]} for fold in 'AB'}
    for t in dates[:-1]:
        load['B'][t].loc['one_fold', 'Market'] = np.nan  # no loading in fold B
    scores = tuple(pd.DataFrame({t: -m['Market'] for t, m in load[fold].items()}).T
                   for fold in 'AB')
    eligible = pd.DataFrame(True, index=dates[:-1], columns=assets)
    eligible['barred'] = False
    hedges = {'Market': tuple(ForwardReturnAdjustment({'ME': f}, load[fold]) for fold in 'AB')}
    return dates, f, r, load, scores, eligible, hedges


def test_cross_fit_ic_on_a_ragged_panel_against_direct_spearman():
    # T1: listings, delistings, a loading missing in one fold and an ineligible name.
    dates, f, r, load, scores, eligible, hedges = _ragged_design()
    report, folds = compute_cross_fit_ic(dates, {'ME': r}, scores, hedges, horizons=[1, 3],
                                         eligible=eligible)
    assert len(folds) == 76
    assert set(folds.n_assets) == {11, 12}
    for row in folds.itertuples():
        t, u = row.formation_date, row.realisation_date
        window = (r.index > t) & (r.index <= u)
        raw = r.loc[window].sum(skipna=False)
        factor = f.loc[window, 'Market'].sum()
        names = [a for a in r.columns if eligible.loc[t, a] and np.isfinite(raw[a])
                 and np.isfinite(load['A'][t].loc[a, 'Market'])
                 and np.isfinite(load['B'][t].loc[a, 'Market'])]
        assert row.n_assets == len(names)
        assert 'one_fold' not in names and 'barred' not in names
        other_fold = 'B' if row.score_fold == 'A' else 'A'
        own = load[row.score_fold][t].loc[names, 'Market']
        other = load[other_fold][t].loc[names, 'Market']
        expected = [spearmanr(-own, raw[names] - own * factor).statistic,
                    spearmanr(-own, raw[names] - other * factor).statistic]
        np.testing.assert_allclose([row.same, row.disjoint], expected, atol=1e-12)
    assert set(report.summary.signal) == {'score'}


def _shared_error_design():
    rng = np.random.default_rng(0)
    n, T = 200, 73
    dates = pd.date_range('2019-12-31', periods=T, freq='ME')
    assets = [f'a{i:03d}' for i in range(n)]
    beta = rng.normal(1.0, 0.3, n)
    f = pd.DataFrame(rng.normal(0.03, 0.02, (T, 1)), index=dates, columns=['Market'])
    r = pd.DataFrame(np.outer(f['Market'], beta) + rng.normal(0, 0.05, (T, n)),
                     index=dates, columns=assets)  # zero alpha by construction
    err = {k: rng.normal(0, 0.4, (T, n)) for k in 'ABCD'}
    snap = {k: {t: pd.DataFrame({'Market': beta + err[k][j]}, index=assets)
                for j, t in enumerate(dates[:-1])} for k in 'ABCD'}
    adj = {k: ForwardReturnAdjustment({'ME': f}, snap[k]) for k in 'ABCD'}
    scores = tuple(pd.DataFrame({t: -m['Market'] for t, m in snap[k].items()}).T for k in 'AB')
    return dates, r, adj, scores


def test_shared_loading_error_against_an_independent_control():
    # T2: zero alpha, so any same-minus-disjoint IC comes from the error shared with the score.
    dates, r, adj, scores = _shared_error_design()
    reuse, _ = compute_cross_fit_ic(dates, {'ME': r}, scores, {'Market': (adj['A'], adj['B'])},
                                    horizons=[1])
    same = reuse.summary.query("target == 'same'").iloc[0]
    disjoint = reuse.summary.query("target == 'disjoint'").iloc[0]
    assert same.n_valid == 72
    assert same.difference_lower > 0.05
    assert abs(disjoint.mean_ic) < 0.05
    # Neither control hedge shares an error with a score.
    control, _ = compute_cross_fit_ic(dates, {'ME': r}, scores,
                                      {'Market': (adj['C'], adj['D'])}, horizons=[1])
    same = control.summary.query("target == 'same'").iloc[0]
    assert abs(same.mean_ic_minus_reference) < 0.02


def test_window_without_both_orientations_is_excluded():
    # T3: a constant fold-B score leaves orientation B undefined on one formation date.
    dates, r, adj, scores = _shared_error_design()
    fold_b = scores[1].copy()
    fold_b.loc[dates[10]] = 0.0
    report, _ = compute_cross_fit_ic(dates, {'ME': r}, (scores[0], fold_b),
                                     {'Market': (adj['A'], adj['B'])}, horizons=[1])
    same = report.summary.query("target == 'same'").iloc[0]
    assert same.n_windows == 72
    assert same.n_valid == 71
    excluded = report.dated.loc[report.dated.formation_date.eq(dates[10])]
    assert len(excluded) == 2
    assert excluded.ic.isna().all() and excluded.weight.isna().all()


def _drop_index(frame):
    return frame.reset_index(drop=True)


def _repeat_date(frame):
    return frame.iloc[[0, 0, *range(1, len(frame))]]


def _repeat_column(frame):
    return frame.iloc[:, [0, 0, *range(1, frame.shape[1])]]


def _shift_off_calendar(frame):
    return frame.set_axis(frame.index + pd.Timedelta(days=1))


_VALIDATION_CASES = [
    # fold_scores is not a pair of DataFrames
    (lambda a: dict(a, fold_scores=a['fold_scores'][0]), TypeError, 'pair of DataFrames'),
    (lambda a: dict(a, fold_scores=(a['fold_scores'][0], a['fold_scores'][1]['a0'])),
     TypeError, r'tuple of \(DataFrame, Series\)'),
    # a score panel lacks a unique datetime index, unique columns or a decision-date row
    (lambda a: dict(a, fold_scores=(_drop_index(a['fold_scores'][0]), a['fold_scores'][1])),
     ValueError, 'fold A scores: expected a DatetimeIndex'),
    (lambda a: dict(a, fold_scores=(a['fold_scores'][0], _repeat_date(a['fold_scores'][1]))),
     ValueError, 'fold B scores: duplicate formation date 2020-01-31'),
    (lambda a: dict(a, fold_scores=(a['fold_scores'][0], _repeat_column(a['fold_scores'][1]))),
     ValueError, "fold B scores: duplicate asset 'a0'"),
    (lambda a: dict(a, fold_scores=(_shift_off_calendar(a['fold_scores'][0]),
                                    a['fold_scores'][1])),
     ValueError, 'fold A scores: no row on a decision date, index spans 2020-02-01'),
    # fold_adjustments is empty or names a hedge with a non-string or empty name
    (lambda a: dict(a, fold_adjustments={}), ValueError, 'at least one hedge'),
    (lambda a: dict(a, fold_adjustments={'': a['fold_adjustments']['Market']}),
     ValueError, "nonempty strings, got ''"),
    (lambda a: dict(a, fold_adjustments={1: a['fold_adjustments']['Market']}),
     ValueError, 'nonempty strings, got 1'),
    # a hedge value is not a pair of ForwardReturnAdjustment
    (lambda a: dict(a, fold_adjustments={'Market': a['fold_adjustments']['Market'][:1]}),
     TypeError, r"hedge 'Market' needs a pair .* got tuple of \(ForwardReturnAdjustment\)"),
    # eligible is not a DataFrame with a unique datetime index and unique columns
    (lambda a: dict(a, eligible=a['eligible'].values), TypeError, 'got ndarray'),
    (lambda a: dict(a, eligible=_repeat_date(a['eligible'])),
     ValueError, 'eligible: duplicate formation date'),
    (lambda a: dict(a, eligible=_repeat_column(a['eligible'])),
     ValueError, "eligible: duplicate asset 'a0'"),
    # signal_name is not a nonempty string
    (lambda a: dict(a, signal_name=''), ValueError, "signal_name .* got ''"),
    (lambda a: dict(a, signal_name=None), ValueError, 'signal_name .* got None'),
]


@pytest.mark.parametrize('modify, error, message', _VALIDATION_CASES)
def test_cross_fit_ic_validation(modify, error, message):
    # T4: every row of the validation table, with the offending value in the message.
    dates, _, r, _, scores, eligible, hedges = _ragged_design()
    arguments = dict(decision_dates=dates, asset_increments_by_freq={'ME': r},
                     fold_scores=scores, fold_adjustments=hedges, horizons=[1],
                     eligible=eligible)
    with pytest.raises(error, match=message):
        compute_cross_fit_ic(**modify(arguments))


def test_inference_settings_reach_the_summary():
    # T5: hac_lags and confidence_level are forwarded to compute_signal_ic_summary.
    dates, r, adj, scores = _shared_error_design()
    hedges = {'Market': (adj['A'], adj['B'])}
    default, _ = compute_cross_fit_ic(dates, {'ME': r}, scores, hedges, horizons=[1])
    narrow, _ = compute_cross_fit_ic(dates, {'ME': r}, scores, hedges, horizons=[1],
                                     hac_lags=0, confidence_level=0.90)
    reference = compute_signal_ic_summary(default.dated, group_by=['hedge'], hac_lags=0,
                                          confidence_level=0.90)
    pd.testing.assert_frame_equal(narrow.summary, reference.summary, check_exact=True)
    pd.testing.assert_frame_equal(narrow.dated, reference.dated, check_exact=True)
    assert not narrow.summary.difference_lower.equals(default.summary.difference_lower)
