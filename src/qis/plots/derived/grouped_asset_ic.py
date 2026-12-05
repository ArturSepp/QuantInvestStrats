"""Render a selected, exportable time-series IC and beta page."""
import inspect
import json
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qis.perfstats.grouped_asset_ic import AssetICPage
from qis.plots.derived.signal_documentation import signal_page


def plot_grouped_asset_ic_page(page: AssetICPage) -> plt.Figure:
    """Draw one row per asset population, with independently scaled IC and beta axes.

    Args:
        page: Result of GroupedAssetIC.page(). Counts, quantiles and whiskers come
            from its distributions table. Sparse groups and outliers use its asset rows.

    Returns:
        A figure suitable for composition with the caller's cross-sectional reports.
    """
    if len(page.manifest) != 1:
        raise ValueError('select exactly one page manifest')
    info = page.manifest.iloc[0]
    for frame, keys in ((page.assets, ['population_id', 'asset']),
                        (page.distributions, ['population_id', 'metric'])):
        if frame.page_id.unique().tolist() != [info.page_id] or frame.duplicated(keys).any():
            raise ValueError('page tables must share the manifest page_id and have unique rows')
    boxes = page.distributions
    ic_boxes = boxes.loc[boxes.metric == 'ic']
    label_lines = sum(fill(label, 32).count('\n') + 1 for label in ic_boxes.label)
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.5, 2.7 + 0.49 * label_lines)),
                             layout='constrained', gridspec_kw={'wspace': 0.09})
    scope_keys = json.loads(info.scope_keys)
    scope = '  |  '.join(f'{key}={info[key]}' for key in scope_keys)
    heading = f'{info.signal}  /  {info.target}'
    subtitle = (f'Horizon ({info.horizon_unit}) {info.horizon}   |   {info["sample"]} sample   |   '
                f'realised through {pd.Timestamp(info.as_of):%d %b %Y}')
    if scope:
        subtitle += f'   |   {scope}'
    fig.suptitle(fill(heading, 83) + '\n' + fill(subtitle, 105), fontsize=13)
    # Matplotlib 3.8 supports vert only. Newer releases deprecate it.
    horizontal = ({'orientation': 'horizontal'} if 'orientation' in
                  inspect.signature(axes[0].bxp).parameters else {'vert': False})
    for ax, metric, color in zip(axes, ('ic', 'slope'), ('#276784', '#9d552b')):
        subset = boxes.loc[boxes.metric.eq(metric)]
        labels = []
        for pos, row in enumerate(subset.itertuples()):
            name = fill(row.label, 32) + '  ' if metric == 'ic' else ''
            labels.append(f'{name}n={row.n_defined}')
            members = page.assets.loc[page.assets.population_id.eq(row.population_id)]
            if row.n_defined == 0:
                status = members['status' if metric == 'ic' else 'slope_status'].unique()
                reason = 'No asset windows' if members.empty else 'No defined estimates'
                if len(status) == 1:
                    reason = status[0].replace('_', ' ').capitalize()
                ax.text(0.02, pos, reason, transform=ax.get_yaxis_transform(),
                        va='center', color='0.4', fontsize=9)
                continue
            values = members[metric].dropna().to_numpy()
            if row.n_defined >= 4:
                stats = dict(med=row.median, q1=row.q1, q3=row.q3, whislo=row.whisker_low,
                             whishi=row.whisker_high)
                ax.bxp([stats], positions=[pos], **horizontal, widths=0.42, manage_ticks=False,
                       showfliers=False, patch_artist=True,
                       boxprops={'facecolor': color, 'edgecolor': color, 'alpha': 0.65},
                       medianprops={'color': 'black'}, whiskerprops={'color': color},
                       capprops={'color': color})
                values = values[(values < row.whisker_low) | (values > row.whisker_high)]
            positions = np.full(len(values), pos, dtype=float)
            if 1 < row.n_defined < 4:
                positions += np.linspace(-0.12, 0.12, len(values))
            ax.scatter(values, positions, color=color, s=21, zorder=3)
        ax.axvline(0, lw=0.9, ls='--', color='0.45', zorder=0)
        ax.set_yticks(range(len(labels)), labels=labels, fontsize=9)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.grid(axis='x', alpha=0.18)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    bound = 1.05
    if ic_boxes.n_defined.any():
        bound = min(bound, max(0.1, *np.abs(axes[0].get_xlim())))
    axes[0].set(title=f'Per-asset {info.method.title()} time-series IC',
                xlabel='Correlation', xlim=(-bound, bound))
    axes[1].set(title='Per-asset predictive beta (OLS with intercept)',
                xlabel=f'{info.target_unit} per score point')
    assignment = ('Static classes partition Total.' if info.assignment == 'static' else
                  'Classes use windows assigned at formation. Movers can enter multiple classes.')
    fig.supxlabel(f'Total uses each asset’s full realised history. {assignment}\n'
                  f'Equal date weights · Minimum {info.min_dates} matched dates · '
                  f'Grouped by {info.group_column} · Unclassified assets: '
                  f'{info.n_unclassified_assets}\n'
                  'Boxes show the median and quartiles with 1.5-IQR whiskers. '
                  'Points show outliers and all estimates for groups of 1–3.\n'
                  'Centred momentum IC can be negative under zero predictability.',
                  fontsize=9, color='0.28')
    return signal_page(fig, 'per-asset-ic-and-beta')
