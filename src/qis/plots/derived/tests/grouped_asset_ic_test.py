"""Reconcile each plotted distribution with independent per-asset regressions."""
from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from qis.perfstats.grouped_asset_ic import AssetICPage, compute_grouped_asset_ic
from qis.plots.derived.grouped_asset_ic import plot_grouped_asset_ic_page


LONG = 'International developed market equities with a long classification label'


def _observations(moving):
    dates = pd.date_range('2020-01-31', periods=10, freq='ME')
    records = []
    for i, group in enumerate(['Rates', LONG, 'Rates', 'No returns', None, 'Rates', 'Rates']):
        for j, (start, end) in enumerate(zip(dates, dates[1:])):
            sector = LONG if moving and i == 0 and j >= 4 else group
            if j == 8:
                sector = 'Future classification'
            score = (j + 2 * i) % 5
            outcome = 0.1 * score * (i - 2) + np.cos(j + i)
            if i == 3:
                outcome = np.nan
            if i == 5:
                outcome = 2.
            records.append(('A', 1, i, start, end, True, score, outcome, sector))
    return pd.DataFrame(records, columns=['fund', 'horizon', 'asset', 'formation_date',
                                          'realisation_date', 'eligible', 'score', 'raw', 'sector'])


def _page(panel, **kwargs):
    data = compute_grouped_asset_ic(
        panel, signals=['score'], targets=['raw'], reference_target='raw',
        group_column='sector', scope={'fund': 'A'}, min_dates=4, as_of='2020-09-30')
    return data.page(signal='score', target='raw', horizon=1, target_unit='risk units',
                     horizon_unit='months', **kwargs)


@pytest.mark.parametrize('moving', [False, True])
def test_export_and_plotted_boxes_reconcile(moving):
    panel = _observations(moving)
    other = panel.assign(fund='B', raw=-panel.raw)
    page = _page(pd.concat([panel, other], ignore_index=True))
    assets, boxes, manifest = (
        pd.read_csv(StringIO(frame.to_csv(index=False))) for frame in
        (page.assets, page.distributions, page.manifest))
    assert assets.page_id.unique().tolist() == boxes.page_id.unique().tolist()
    assert assets.page_id.unique().tolist() == [manifest.page_id[0]]
    assert manifest.n_unclassified_assets[0] == 1 and manifest.fund[0] == 'A'
    history = panel[panel.realisation_date <= pd.Timestamp('2020-09-30')]
    expected_groups = ['Total', LONG, 'No returns', 'Rates', 'Unclassified']
    fig = plot_grouped_asset_ic_page(page)
    try:
        for ax, metric in zip(fig.axes, ['ic', 'slope']):
            summaries = boxes[boxes.metric == metric]
            assert summaries.label.tolist() == expected_groups
            assert ax.get_yticks().size == len(summaries)
            drawn_boxes = iter(ax.patches)
            drawn_points = iter(ax.collections)
            for tick, box in zip(ax.get_yticklabels(), summaries.itertuples()):
                members = history
                if box.label == 'Unclassified':
                    members = history[history.sector.isna()]
                elif box.label != 'Total':
                    members = history[history.sector == box.label]
                rows = assets[assets.population_id == box.population_id].set_index('asset')
                assert set(rows.index) == set(members.asset)
                estimates = []
                for asset, group in members.groupby('asset'):
                    assert rows.at[asset, 'n_dates'] == group.raw.count()
                    pairs = group.dropna(subset=['raw'])
                    if len(pairs) < 4 or (metric == 'ic' and pairs.raw.nunique() == 1):
                        assert np.isnan(rows.at[asset, metric])
                        continue
                    if metric == 'ic':
                        value = np.corrcoef(pairs.score.rank(), pairs.raw.rank())[0, 1]
                    else:
                        design = np.column_stack([np.ones(len(pairs)), pairs.score])
                        value = np.linalg.lstsq(design, pairs.raw, rcond=None)[0][1]
                    assert rows.at[asset, metric] == pytest.approx(value)
                    estimates.append(value)
                assert box.n_defined == len(estimates) and box.n_assets == len(rows)
                assert box.n_windows == len(members) and box.n_dates == members.raw.count()
                assert box.n_eligible == box.n_dates + box.n_missing_score + box.n_missing_target
                assert f'n={box.n_defined}' in tick.get_text()
                if estimates:
                    np.testing.assert_allclose([box.q1, box.median, box.q3],
                                               np.percentile(estimates, [25, 50, 75]), atol=1e-12)
                    dots = next(drawn_points).get_offsets()[:, 0]
                    if len(estimates) >= 4:
                        vertices = next(drawn_boxes).get_path().vertices[:, 0]
                        np.testing.assert_allclose([vertices.min(), vertices.max()],
                                                   [box.q1, box.q3])
                        estimates = [v for v in estimates
                                     if v < box.whisker_low - 1e-12 or v > box.whisker_high + 1e-12]
                    np.testing.assert_allclose(np.sort(dots), sorted(estimates), atol=1e-12)
                else:
                    assert np.isnan(box.median)
        groups = assets[assets.population_id != 0]
        assert groups.asset.duplicated().sum() == int(moving)
        assert assets[assets.population_id == 0].asset.is_unique
        assert set(groups.asset) == set(assets[assets.population_id == 0].asset)
    finally:
        plt.close(fig)


def test_declared_empty_class_and_group_order():
    page = _page(_observations(False), group_order=['Rates', 'Empty', 'No returns', LONG])
    counts = page.distributions.query("metric == 'ic'").set_index('label')
    assert counts.index.tolist() == ['Total', 'Rates', 'Empty', 'No returns', LONG, 'Unclassified']
    assert counts.loc['Empty', ['n_assets', 'n_defined']].tolist() == [0, 0]
    assert counts.loc['No returns', ['n_assets', 'n_defined']].tolist() == [1, 0]
    with pytest.raises(ValueError, match='group_order'):
        _page(_observations(False), group_order=['Rates'])


def test_plot_accepts_round_trip_and_rejects_swapped_taxonomy():
    page = _page(_observations(False))
    restored = AssetICPage(*(pd.read_csv(StringIO(frame.to_csv(index=False))) for frame in
                             (page.assets, page.distributions, page.manifest)))
    plt.close(plot_grouped_asset_ic_page(restored))
    restored.assets = _page(_observations(True)).assets
    with pytest.raises(ValueError, match='page_id'):
        plot_grouped_asset_ic_page(restored)
