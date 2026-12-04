"""Distributions of matched time-series ICs and intercept slopes over assets."""
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from qis.perfstats.signal_ic import compute_per_asset_ic


@dataclass
class AssetICPage:
    """Exportable tables for one signal, target, horizon, sample and caller scope.

    Attributes:
        assets: One row per population and asset, including undefined estimates and statuses.
        distributions: Counts and box statistics by population and metric in display order.
        manifest: One row identifying the page, scope, units, sample and estimation settings.
    """

    assets: pd.DataFrame
    distributions: pd.DataFrame
    manifest: pd.DataFrame


def _distribution(rows, metric):
    values = rows[metric].dropna().to_numpy(dtype=float)
    q1 = median = q3 = low = high = positive = np.nan
    if len(values):
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        whisker = 1.5 * (q3 - q1)
        low = min(q1, values[values >= q1 - whisker].min())
        high = max(q3, values[values <= q3 + whisker].max())
        positive = (values > 0).mean()
    coverage = rows[['n_windows', 'n_eligible', 'n_missing_score', 'n_missing_target',
                     'n_dates']].sum().to_dict()
    return dict(metric=metric, n_assets=len(rows), n_eligible_assets=rows.n_eligible.gt(0).sum(),
                n_defined=len(values), n_excluded=len(rows) - len(values),
                **coverage,
                q1=q1, median=median, q3=q3, whisker_low=low, whisker_high=high,
                positive_fraction=positive, std=values.std(ddof=1) if len(values) > 1 else np.nan)


@dataclass
class GroupedAssetIC:
    """Full-history Total and formation-group estimates for one caller scope.

    Attributes:
        rows: Matched per-asset estimates and their Total or group assignment.
        group_column: Source classification recorded at formation.
        scope: Caller identity keys and values selected from the observations.
        static: Whether each asset kept one classification through the realised cutoff.
    """

    rows: pd.DataFrame
    group_column: str
    scope: dict
    static: bool

    def page(self, *, signal, target, horizon, target_unit: str, horizon_unit: str,
             sample: str = 'common', group_order: Optional[Sequence] = None) -> AssetICPage:
        """Select one pair of IC and beta panels without fitting any estimates again.

        Args:
            signal: Formation score column.
            target: Forward outcome column.
            horizon: Forward horizon key as supplied by the caller.
            target_unit: Unit of the original numerical outcome, e.g. 'risk units'.
            horizon_unit: Clock used to construct the horizon, e.g. 'fund decisions'.
            sample: Matched sample identifier, including 'common' or 'available_raw'.
            group_order: Ordered named classes. May include empty classes and must cover
                all named classes in this cell. Missing classifications are appended last.

        Returns:
            Three tables joined by page_id. Each population_id joins boxes to asset rows.
        """
        if not target_unit.strip() or not horizon_unit.strip():
            raise ValueError('supply target_unit and horizon_unit')
        data = self.rows
        rows = data.loc[data.signal.eq(signal) & data.target.eq(target) & data.horizon.eq(horizon)
                        & data['sample'].eq(sample)].copy()
        if rows.empty:
            raise ValueError('no asset windows for this signal, target, horizon and sample')
        names = rows.loc[~rows.is_total, self.group_column].dropna().unique().tolist()
        order = sorted(names, key=str) if group_order is None else list(group_order)
        if (isinstance(group_order, str) or pd.Index(order).has_duplicates
                or pd.Index(order).hasnans or set(names).difference(order)):
            raise ValueError('group_order must contain every named class once and no null labels')
        ids = {name: i for i, name in enumerate(order, start=1)}
        missing_id = len(order) + 1
        rows['population_id'] = rows[self.group_column].map(ids).fillna(missing_id).astype(int)
        rows.loc[rows.is_total, 'population_id'] = 0
        groups = [(0, 'Total')]
        for name in order:
            label = str(name)
            if label in ('Total', 'Unclassified'):
                label = f'{self.group_column}={name}'
            groups.append((ids[name], label))
        unclassified = int(rows.population_id.eq(missing_id).sum())
        if unclassified:
            groups.append((missing_id, 'Unclassified'))
        summaries = []
        for population_id, label in groups:
            members = rows.loc[rows.population_id.eq(population_id)]
            for metric in ('ic', 'slope'):
                summaries.append(dict(population_id=population_id, label=label,
                                      **_distribution(members, metric)))
        identity = rows.loc[rows.is_total].iloc[0]
        keys = ['signal', 'target', 'horizon', 'sample', 'method', 'reference_target',
                'min_dates', 'as_of', 'score_family', 'sample_targets', 'ic_panel_id']
        manifest = {**self.scope, **identity[keys].to_dict(), 'group_column': self.group_column,
                    'scope_keys': json.dumps(list(self.scope)),
                    'assignment': 'static' if self.static else 'at formation',
                    'n_unclassified_assets': unclassified, 'target_unit': target_unit,
                    'horizon_unit': horizon_unit}
        source = np.sort(pd.util.hash_pandas_object(rows, index=False).to_numpy()).astype('<u8')
        settings = json.dumps([manifest, groups], default=str, sort_keys=True).encode()
        page_id = sha256(settings + source.tobytes()).hexdigest()
        rows.insert(0, 'page_id', page_id)
        distributions = pd.DataFrame(summaries)
        distributions.insert(0, 'page_id', page_id)
        return AssetICPage(rows.reset_index(drop=True), distributions,
                           pd.DataFrame([{'page_id': page_id, **manifest}]))


def compute_grouped_asset_ic(observations: pd.DataFrame, *, signals: Sequence[str],
                             targets: Sequence[str], reference_target: str, group_column: str,
                             scope: Optional[Mapping] = None, min_dates: int = 12,
                             method: str = 'spearman', as_of=None) -> GroupedAssetIC:
    """Fit the Total once, partition static assets or refit within their formation classes.

    Args:
        observations: One row per asset and decision window, with a formation classification.
        signals: Formation score columns used jointly for the matched sample.
        targets: Forward outcomes in their original units.
        reference_target: Reference outcome for common and pairwise samples.
        group_column: Column holding the classification known at formation. Nulls are retained.
        scope: Caller identity columns and values, e.g. fund, run and taxonomy vintage.
            Omit for a panel already restricted to a single universe.
        min_dates: Minimum usable dates for each asset in each population.
        method: 'spearman' or 'pearson'. Slopes always use original scores and an intercept.
        as_of: Inclusive cutoff on realisation. Defaults to the latest realised date.

    Returns:
        Batched asset estimates. Use page() to select report cells and their export tables.
    """
    scope = dict(scope or {})
    reserved = {'is_total', 'population_id', 'page_id', 'group_column', 'assignment', 'scope_keys',
                'n_unclassified_assets', 'target_unit', 'horizon_unit'}
    if set(scope) & reserved or group_column in reserved | set(scope):
        raise ValueError('classification and scope must use distinct, non-reserved column names')
    if group_column not in observations:
        raise ValueError(f'missing formation classification column: {group_column}')
    panel = observations
    for key, value in scope.items():
        panel = panel.loc[panel[key].isna() if pd.isna(value) else panel[key].eq(value)]
    options = dict(signals=signals, targets=targets, reference_target=reference_target,
                   min_dates=min_dates, method=method, as_of=as_of, slopes=True)
    total = compute_per_asset_ic(panel, group_by=tuple(scope), **options)
    if total.empty:
        raise ValueError('no realised asset windows in the requested scope')
    if group_column in total or group_column in {*signals, *targets, 'formation_date',
                                                 'realisation_date', 'eligible'}:
        raise ValueError('group_column must be a separate formation classification')
    realised = panel.loc[pd.to_datetime(panel.realisation_date) <= total.as_of.iat[0]].copy()
    realised[group_column] = realised[group_column].astype(object).where(
        realised[group_column].notna(), np.nan)
    membership = realised[['asset', group_column]].drop_duplicates()
    static = membership.asset.is_unique
    if static:
        classified = total.merge(membership, on='asset', validate='many_to_one')
    else:
        classified = compute_per_asset_ic(realised, group_by=(*scope, group_column), **options)
    total['is_total'] = True
    total[group_column] = pd.Series(None, index=total.index, dtype=object)
    classified['is_total'] = False
    return GroupedAssetIC(pd.concat([total, classified], ignore_index=True),
                          group_column, scope, static)
