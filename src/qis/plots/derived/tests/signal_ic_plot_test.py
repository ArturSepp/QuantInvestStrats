"""Drawn artists of the matched IC report layer, checked against hand-worked literals."""
import functools
from io import StringIO

import matplotlib

matplotlib.use('Agg')
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from qis.perfstats.forward_return_targets import (  # noqa: E402
    ForwardReturnAdjustment, compute_forward_return_targets,
)
from qis.perfstats.signal_ic import (  # noqa: E402
    SignalICReport, compute_matched_signal_ic, compute_per_asset_ic, compute_signal_ic_summary,
)
from qis.plots.derived.signal_ic_plot import (  # noqa: E402
    NO_INTERVAL, UNAVAILABLE, SignalICMetric, generate_signal_ic_factsheet,
    plot_signal_ic_by_horizon, plot_signal_ic_grid, plot_signal_ic_page,
    plot_signal_quantile_returns, plot_signal_return_page,
)

nan = float('nan')

# F1: grid cells
GRID = pd.DataFrame(
    [('alpha', 1, 0.082, 0.010, 0.150), ('alpha', 3, -0.040, -0.100, 0.020),
     ('beta', 1, -0.120, -0.200, -0.030), ('beta', 3, 0.031, nan, nan),
     ('gamma', 1, nan, nan, nan),  # gamma has no row at horizon 3
     ('delta', 1, 0.050, 0.000, 0.100), ('delta', 3, 0.0004, -0.010, 0.010)],
    columns=['signal', 'horizon', 'mean_ic', 'ic_lower', 'ic_upper'])


def _lines():
    """F2: lines and intervals."""
    rows = []
    for target, level in [('raw', 0.10), ('market', 0.06), ('factor', 0.03)]:
        for h in (1, 2, 4):
            ic = level + 0.01 * h
            d = nan if target == 'raw' else level - 0.10
            rows.append((target, h, ic, ic - 0.05, ic + 0.05, d, d - 0.02, d + 0.02))
    lines = pd.DataFrame(rows, columns=['target', 'horizon', 'mean_ic', 'ic_lower', 'ic_upper',
                                        'mean_ic_minus_reference', 'difference_lower',
                                        'difference_upper'])
    lines.loc[(lines.target == 'factor') & (lines.horizon == 4), ['ic_lower', 'ic_upper']] = nan
    return lines


LINES = _lines()
COLORS = ['#254c77', '#b45520', '#007a72']

# F3: one page
STATS = pd.DataFrame({'horizon': [1, 2, 4], 'n_selected': [23, 22, 20],
                      'effective_n': [16.84, 16.2, nan], 'mean_n_assets': [11.5, 11.5, 11.3],
                      'ic_ir': [0.127, -0.204, 0.5], 'hit_rate': [0.5652, 0.5, 0.45]})
PAGE_SUMMARY = LINES.merge(STATS, on='horizon')
_DATES = pd.date_range('2020-01-31', periods=24, freq='ME')
PAGE_DATED = pd.DataFrame(
    [(h, target, t, 0.5 * np.sin(k + shift), 'raw')
     for shift, target in enumerate(['raw', 'market', 'factor'])
     for h in (1, 2, 4) for k, t in enumerate(_DATES[h:])],
    columns=['horizon', 'target', 'realisation_date', 'ic', 'reference_target'])
LABELS = {'raw': 'Raw', 'market': 'Market-adjusted', 'factor': 'Residual'}


@functools.lru_cache(maxsize=2)
def _f4_observations():
    """Synthetic asset windows shared by the dated and per-asset estimators."""
    rng = np.random.default_rng(20261130)
    dates = pd.date_range('2019-01-31', periods=48, freq='ME')
    assets = [f'a{i}' for i in range(8)]
    f = pd.DataFrame(rng.normal(0.01, 0.04, (48, 1)), index=dates, columns=['Market'])
    r = pd.DataFrame(rng.normal(0, 0.05, (48, 8)), index=dates, columns=assets)
    beta = pd.DataFrame({'Market': rng.normal(1, 0.3, 8)}, index=assets)
    panel = compute_forward_return_targets(
        dates, {'ME': r}, horizons=[1, 3],
        adjustments={'hedged': ForwardReturnAdjustment({'ME': f}, {dates[0]: beta})})
    for name in ('s1', 's2'):
        score = pd.DataFrame(rng.normal(size=(48, 8)), index=dates, columns=assets)
        panel = panel.join(score.rename_axis(index='formation_date', columns='asset').stack()
                           .rename(name), on=['formation_date', 'asset'])
    panel['eligible'] = True
    return panel


@functools.lru_cache(maxsize=2)
def _f4_dated(**options):
    return compute_matched_signal_ic(_f4_observations(), signals=['s1', 's2'],
                                     targets=['raw', 'hedged'], reference_target='raw', **options)


def _f4_dated_with_returns():
    return _f4_dated(slopes=True, n_quantiles=4)


def _f4_report():
    return compute_signal_ic_summary(_f4_dated(), ewma_span=12, warmup_periods=6)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def _cells(ax):
    return {(int(text.get_position()[1]), int(text.get_position()[0])): text.get_text()
            for text in ax.texts}


def _segments(ax):
    return [segment for collection in ax.collections for segment in collection.get_segments()]


def test_grid_strings_and_markers():
    fig, ax = plt.subplots()
    assert plot_signal_ic_grid(GRID, ax=ax) is None
    assert _cells(ax) == {
        (0, 0): '+0.082*', (0, 1): '-0.040',
        (1, 0): '-0.120*', (1, 1): '+0.031' + NO_INTERVAL,
        (2, 0): UNAVAILABLE, (2, 1): UNAVAILABLE,
        (3, 0): '+0.050', (3, 1): '+0.000',
    }
    assert [label.get_text() for label in ax.get_yticklabels()] == [
        'alpha', 'beta', 'gamma', 'delta']
    assert [label.get_text() for label in ax.get_xticklabels()] == ['1', '3']
    assert ax.get_xlabel() == 'Forward horizon (periods)'

    missing = plot_signal_ic_grid(GRID.assign(mean_ic=nan))
    assert set(_cells(missing.axes[0]).values()) == {UNAVAILABLE}
    assert len(missing.axes[0].texts) == 8


def test_grid_colour_limits():
    fig, axes = plt.subplots(1, 3)
    plot_signal_ic_grid(GRID, ax=axes[0])
    plot_signal_ic_grid(GRID.assign(mean_ic=GRID.mean_ic / 4), ax=axes[1])
    plot_signal_ic_grid(GRID, color_limit=0.3, ax=axes[2])
    assert axes[0].collections[0].get_clim() == pytest.approx((-0.12, 0.12))
    assert axes[1].collections[0].get_clim() == pytest.approx((-0.10, 0.10))
    assert axes[2].collections[0].get_clim() == pytest.approx((-0.3, 0.3))


def test_lines_intervals_and_colour_by_entity():
    fig, (ic_ax, paired_ax) = plt.subplots(1, 2)
    plot_signal_ic_by_horizon(LINES, colors=COLORS, ax=ic_ax)
    plot_signal_ic_by_horizon(LINES, metric=SignalICMetric.DIFFERENCE, colors=COLORS,
                              ax=paired_ax)

    ic_lines = {line.get_label(): line for line in ic_ax.get_lines()
                if not line.get_label().startswith('_')}
    assert list(ic_lines) == ['raw', 'market', 'factor']
    for (name, line), color, shift in zip(ic_lines.items(), COLORS, (-0.06, 0.0, 0.06)):
        assert mcolors.same_color(line.get_color(), color)
        np.testing.assert_allclose(line.get_xdata(), np.array([1, 2, 4]) + shift)
        np.testing.assert_allclose(line.get_ydata(), LINES.loc[LINES.target == name, 'mean_ic'])
    assert len(_segments(ic_ax)) == 8
    assert ic_ax.get_legend() is not None

    paired_lines = {line.get_label(): line for line in paired_ax.get_lines()
                    if not line.get_label().startswith('_')}
    assert list(paired_lines) == ['market', 'factor']
    assert mcolors.same_color(paired_lines['market'].get_color(), COLORS[1])
    assert mcolors.same_color(paired_lines['factor'].get_color(), COLORS[2])
    np.testing.assert_allclose(paired_lines['factor'].get_xdata(), [1.06, 2.06, 4.06])
    segments = _segments(paired_ax)
    assert len(segments) == 6
    np.testing.assert_allclose(segments[0], [[1.0, -0.06], [1.0, -0.02]], atol=1e-12)
    assert paired_ax.get_ylabel() == 'Mean IC minus reference'

    plain = plot_signal_ic_by_horizon(LINES, show_legend=False)
    assert plain.axes[0].get_legend() is None


def _two_samples():
    return pd.concat([LINES.assign(sample='common'), LINES.assign(sample='available_raw')])


def _page(**kwargs):
    options = dict(decision_target='factor', target_labels=LABELS, colors=COLORS)
    options.update(kwargs)
    summary, dated = options.pop('summary', PAGE_SUMMARY), options.pop('dated', PAGE_DATED)
    return plot_signal_ic_page(summary, dated, **options)


@pytest.mark.parametrize(('call', 'error', 'match'), [
    (lambda: plot_signal_ic_grid(GRID.to_dict()), TypeError, 'DataFrame'),
    (lambda: plot_signal_ic_page(PAGE_SUMMARY, PAGE_DATED.to_numpy(), decision_target='factor'),
     TypeError, 'DataFrame'),
    (lambda: plot_signal_ic_grid(GRID.drop(columns=['ic_upper', 'horizon'])), ValueError,
     r"\['horizon', 'ic_upper'\]"),
    (lambda: plot_signal_ic_by_horizon(LINES.iloc[:0]), ValueError, 'no rows'),
    (lambda: plot_signal_ic_by_horizon(_two_samples()), ValueError,
     r"\('raw', 1\).*one sample, one weighting policy and one group"),
    (lambda: plot_signal_ic_grid(GRID, metric='mean_alpha'), ValueError, 'SignalICMetric'),
    (lambda: plot_signal_ic_by_horizon(LINES, labels={'raw': 'Raw'}), ValueError,
     r"\['market', 'factor'\]"),
    (lambda: plot_signal_ic_by_horizon(LINES, colors=COLORS[:2]), ValueError,
     '2 colors supplied for 3'),
    (lambda: plot_signal_ic_grid(GRID, color_limit=0.0), ValueError, 'got 0.0'),
    (lambda: plot_signal_ic_grid(GRID, color_limit=np.inf), ValueError, 'got inf'),
    (lambda: _page(decision_target='other'), ValueError, "'other'"),
    (lambda: _page(dated=PAGE_DATED.drop(columns='reference_target')), ValueError,
     r"\['reference_target'\]"),
    (lambda: _page(dated=PAGE_DATED.assign(reference_target=PAGE_DATED.target)), ValueError,
     'one reference target'),
    (lambda: _page(dated=pd.concat([PAGE_DATED, PAGE_DATED])), ValueError,
     'several rows per realisation date'),
    (lambda: generate_signal_ic_factsheet(_f4_report(), decision_target='hedged',
                                          sample='nowhere'), ValueError, "'nowhere'"),
])
def test_validation(call, error, match):
    with pytest.raises(error, match=match):
        call()
    assert not plt.get_fignums()


def test_page():
    fig = _page(footnote='one\ntwo')
    assert len(fig.axes) == 4
    history = [line for line in fig.axes[2].get_lines() if len(line.get_ydata()) == 23]
    assert len(history) == 1
    np.testing.assert_allclose(history[0].get_ydata(), 0.5 * np.sin(np.arange(23) + 2))
    assert mcolors.same_color(history[0].get_color(), COLORS[2])
    assert 'Raw' in fig.axes[1].get_title()
    assert fig.axes[2].get_ylim() == (-1.05, 1.05)
    cells = fig.axes[3].tables[0].get_celld()
    assert [[cells[(r, c)].get_text().get_text() for c in range(6)] for r in range(4)] == [
        ['Horizon', 'Used dates', 'Eff. dates', 'Assets', 'IC-IR', 'Hit rate'],
        ['1', '23', '16.8', '11.5', '0.13', '57%'],
        ['2', '22', '16.2', '11.5', '-0.20', '50%'],
        ['4', '20', UNAVAILABLE, '11.3', '0.50', '45%'],
    ]
    assert 'one\ntwo' in [text.get_text() for text in fig.texts]


def test_factsheet_on_a_report_from_the_estimation_stack():
    report = _f4_report()
    summary, dated = report.summary.copy(), report.dated.copy()
    figures = generate_signal_ic_factsheet(report, decision_target='hedged')
    assert [len(fig.axes) for fig in figures] == [2, 4, 4]
    pd.testing.assert_frame_equal(report.summary, summary)
    pd.testing.assert_frame_equal(report.dated, dated)
    assert figures[0].get_suptitle() == 'Signal validation | Mean IC'
    assert any('95% HAC interval' in text.get_text() for text in figures[0].texts)
    assert any(text.get_text() == 'Common sample | EWMA span 12 | through December 2022'
               for text in figures[1].texts)

    equal = compute_signal_ic_summary(_f4_dated(), warmup_periods=6).summary
    mixed = SignalICReport(dated=report.dated,
                           summary=pd.concat([report.summary, equal], ignore_index=True))
    for bad, kwargs in [(mixed, {}), (report, {'decision_target': 'other'}),
                        (report, {'sample': 'nowhere'})]:
        with pytest.raises(ValueError):
            generate_signal_ic_factsheet(bad, **{'decision_target': 'hedged', **kwargs})


def _returns():
    """F5: return metrics."""
    rows = []
    for target, level in [('raw', 0.0012), ('hedged', 0.0004)]:
        for h in (1, 3):
            v = level * h
            rows.append((target, h, v, v - 0.0010, v + 0.0010, v / 2, nan, nan,
                         2 * v, 2 * v - 0.0030, 2 * v + 0.0030))
    return pd.DataFrame(rows, columns=[
        'target', 'horizon', 'mean_slope', 'slope_lower', 'slope_upper',
        'mean_joint_slope', 'joint_slope_lower', 'joint_slope_upper',
        'mean_quantile_spread', 'quantile_spread_lower', 'quantile_spread_upper'])


def _buckets():
    """F6: bucket returns of one signal and one target."""
    buckets = pd.DataFrame({'horizon': [1, 3]})
    for k in range(1, 6):
        buckets[f'mean_quantile_{k}'] = [0.0001 * (k - 3), 0.0003 * (k - 3)]
        buckets[f'quantile_{k}_lower'] = buckets[f'mean_quantile_{k}'] - 0.0002
        buckets[f'quantile_{k}_upper'] = buckets[f'mean_quantile_{k}'] + 0.0002
    buckets.loc[1, 'quantile_5_lower'] = nan
    return buckets


def test_return_metrics_in_basis_points():
    returns = _returns()
    fig = plot_signal_ic_by_horizon(returns, metric=SignalICMetric.SLOPE)
    ax = fig.axes[0]
    raw = next(line for line in ax.get_lines() if line.get_label() == 'raw')
    np.testing.assert_allclose(raw.get_ydata(), [12.0, 36.0])
    segments = _segments(ax)
    assert len(segments) == 4
    np.testing.assert_allclose(segments[0], [[0.94, 2.0], [0.94, 22.0]])
    assert ax.get_ylabel() == 'Mean slope (bp per score point)'

    fig, ax = plt.subplots()
    plot_signal_ic_grid(returns, rows='target', metric=SignalICMetric.SLOPE, ax=ax)
    assert _cells(ax) == {(0, 0): '+12.0*', (0, 1): '+36.0*', (1, 0): '+4.0', (1, 1): '+12.0*'}
    assert ax.collections[0].get_clim() == pytest.approx((-0.0036, 0.0036))
    fig, ax = plt.subplots()
    plot_signal_ic_grid(returns, rows='target', metric=SignalICMetric.JOINT_SLOPE, ax=ax)
    assert _cells(ax) == {(0, 0): '+6.0' + NO_INTERVAL, (0, 1): '+18.0' + NO_INTERVAL,
                          (1, 0): '+2.0' + NO_INTERVAL, (1, 1): '+6.0' + NO_INTERVAL}
    spread = plot_signal_ic_by_horizon(returns, metric=SignalICMetric.QUANTILE_SPREAD)
    assert spread.axes[0].get_ylabel() == 'Top minus bottom return (bp)'


def test_bucket_panel():
    fig = plot_signal_quantile_returns(_buckets())
    ax = fig.axes[0]
    lines = {line.get_label(): line for line in ax.get_lines()
             if not line.get_label().startswith('_')}
    assert list(lines) == ['1', '3']
    np.testing.assert_allclose(lines['1'].get_xdata(), [0.97, 1.97, 2.97, 3.97, 4.97])
    np.testing.assert_allclose(lines['1'].get_ydata(), [-2, -1, 0, 1, 2], atol=1e-12)
    np.testing.assert_allclose(lines['3'].get_ydata(), [-6, -3, 0, 3, 6], atol=1e-12)
    assert len(_segments(ax)) == 9
    assert (ax.get_xlabel(), ax.get_ylabel()) == ('Score bucket, 1 lowest',
                                                 'Mean forward return (bp)')
    with pytest.raises(ValueError, match='mean_quantile_1'):
        plot_signal_quantile_returns(_returns())


def test_payoff_factsheet_draws_each_requested_annualisation_free_metric():
    legs = ('payoff', 'payoff_timing', 'payoff_selection')
    report = compute_signal_ic_summary(_f4_dated(payoffs=True), extra_values=legs)
    pages = generate_signal_ic_factsheet(report, decision_target='raw')
    try:
        payoff = [p for p in pages if (p.get_url() or '').endswith('#signal-portfolio-return')]
        assert len(payoff) == 2
        for page in payoff:
            assert [ax.get_ylabel() for ax in page.axes] == [
                'Mean signal portfolio return (bp)', 'Timing leg (bp)', 'Selection leg (bp)']
            page.canvas.draw()
    finally:
        for fig in pages:
            plt.close(fig)


def test_factsheet_with_return_pages():
    dated = _f4_dated_with_returns()
    extras = [c for c in dated.columns if c.startswith(('slope', 'joint_slope', 'quantile_'))]
    report = compute_signal_ic_summary(dated, ewma_span=12, warmup_periods=6,
                                       extra_values=extras)
    figures = generate_signal_ic_factsheet(report, decision_target='hedged')
    assert [len(fig.axes) for fig in figures] == [2, 4, 4, 4, 4]
    assert figures[2].get_suptitle() == 'Signal validation | s1 | Slopes and bucket returns'
    bucket_lines = [line for line in figures[2].axes[2].get_lines()
                    if not line.get_label().startswith('_')]
    assert [line.get_label() for line in bucket_lines] == ['Horizon 1', 'Horizon 3']
    assert all(len(line.get_xdata()) == 4 for line in bucket_lines)
    plain = compute_signal_ic_summary(dated, ewma_span=12, warmup_periods=6)
    assert len(generate_signal_ic_factsheet(plain, decision_target='hedged')) == 3
    with pytest.raises(ValueError, match='mean_slope'):
        plot_signal_return_page(plain.summary.query("sample == 'common' and signal == 's1'"),
                                decision_target='hedged')


def test_per_asset_factsheet_draws_matched_boxes_and_rejects_a_different_cutoff():
    report = _f4_report()
    table = compute_per_asset_ic(_f4_observations(), signals=['s1', 's2'],
                                 targets=['raw', 'hedged'], reference_target='raw')
    figures = generate_signal_ic_factsheet(report, decision_target='hedged',
                                           per_asset_ic=table.assign(as_of=table.as_of.astype(str)),
                                           footnote='First line\nSecond line')
    assert len(figures) == 5
    page = figures[2]
    assert 'equally weighted dates' in page.texts[1].get_text()
    page.canvas.draw()
    renderer = page.canvas.get_renderer()
    assert (page.texts[-1].get_window_extent(renderer).y1
            < page.axes[0].xaxis.label.get_window_extent(renderer).y0)
    for ax in page.axes:
        rows = table.query("sample == 'common' and signal == 's1' and horizon == 1")
        expected = rows.loc[rows.target == ax.get_title(), 'ic'].median()
        assert 'n=8' in ax.get_xticklabels()[0].get_text()
        assert any(np.allclose(line.get_ydata(), expected) for line in ax.lines
                   if len(line.get_ydata()) == 2)
    with pytest.raises(ValueError, match='cutoff'):
        generate_signal_ic_factsheet(report, decision_target='hedged',
                                     per_asset_ic=table.assign(as_of=pd.Timestamp('2030-01-31')))


def test_factsheet_checks_panel_identity_before_drawing(monkeypatch):
    panel = _f4_observations().query("horizon == 1").assign(fund='A', run='October')
    options = dict(signals=['s1'], targets=['raw'], reference_target='raw',
                   group_by=['fund', 'run'])
    cutoff = panel.realisation_date.sort_values().iloc[len(panel) // 2]
    dated = compute_matched_signal_ic(panel, **options)
    report = compute_signal_ic_summary(dated, group_by=options['group_by'], as_of=cutoff)

    def histories(data):
        return compute_per_asset_ic(data, **options, as_of=cutoff, min_dates=3)

    # Reordered, explicitly cut observations still identify the same realised history.
    earlier = panel.loc[panel.realisation_date <= cutoff].sample(frac=1, random_state=17)
    figures = generate_signal_ic_factsheet(report, decision_target='raw',
                                           per_asset_ic=histories(earlier))
    assert len(figures) == 3
    monkeypatch.setattr(plt, 'subplots', lambda *a, **kw: pytest.fail('rendered mismatched scope'))
    for wrong in (panel.assign(fund='B'), panel.assign(run='November'),
                  panel.assign(raw=-panel.raw), panel.loc[panel.asset != 'a0']):
        with pytest.raises(ValueError, match='(identity|scope)'):
            generate_signal_ic_factsheet(report, decision_target='raw',
                                         per_asset_ic=histories(wrong))
    other = compute_signal_ic_summary(compute_matched_signal_ic(panel.assign(fund='B'), **options),
                                      group_by=options['group_by'], as_of=cutoff)
    with pytest.raises(ValueError, match='(identity|scope)'):
        generate_signal_ic_factsheet(SignalICReport(other.dated, report.summary),
                                     decision_target='raw')


def test_one_asset_ts_page_survives_unavailable_dated_ics():
    panel = _f4_observations().query("asset == 'a0' and horizon == 1")
    options = dict(signals=['s1'], targets=['raw'], reference_target='raw')
    report = compute_signal_ic_summary(compute_matched_signal_ic(panel, **options))
    assert report.summary.mean_ic.isna().all()
    table = compute_per_asset_ic(panel, slopes=True, **options)
    exported = pd.read_csv(StringIO(table.to_csv(index=False)))
    figures = generate_signal_ic_factsheet(report, decision_target='raw', per_asset_ic=exported)
    assert len(figures) == 3
    assert 'n=1' in figures[-1].axes[0].get_xticklabels()[0].get_text()


def test_archived_cs_tables_render_and_require_provenance_to_add_asset_histories():
    options = dict(signals=['s1'], targets=['raw'], reference_target='raw')
    panel = _f4_observations()
    dated = compute_matched_signal_ic(panel, **options).drop(
        columns=['ic_scope_id', 'ic_window_id'])
    report = compute_signal_ic_summary(dated)
    assert len(generate_signal_ic_factsheet(report, decision_target='raw')) == 2
    with pytest.raises(ValueError, match='recompute'):
        generate_signal_ic_factsheet(report, decision_target='raw',
                                     per_asset_ic=compute_per_asset_ic(panel, **options))
