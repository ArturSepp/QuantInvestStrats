"""Full-minus-risk benchmark beta attributed to opening holdings by asset class."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from qis.perfstats.config import PerfStat
from qis.portfolio.attribution.model_layer import ModelLayerAlphaBetaAttribution


def compute_asset_class_active_beta(
    bridge: ModelLayerAlphaBetaAttribution,
    full_weights: pd.DataFrame,
    risk_weights: pd.DataFrame,
    full_pnl: pd.DataFrame,
    risk_pnl: pd.DataFrame,
    asset_classes: pd.Series,
    group_order: Sequence[str] = (),
) -> pd.DataFrame:
    """Attribute the full-sample gross full-minus-risk log-return beta by class.

    Args:
        bridge: Full-sample model-layer result providing benchmark and gross leg log returns.
        full_weights: Realised full-model weights at the start of each bridge window.
        risk_weights: Realised risk-layer weights on the same opening dates.
        full_pnl: Full-model instrument contributions, in arithmetic portfolio return units,
            indexed by the corresponding closing dates. Each entry is opening weight times
            subsequent simple return. Zero-weight instruments can be omitted.
        risk_pnl: Risk-layer instrument contributions on the same closing dates and basis.
        asset_classes: Class label by instrument. Missing labels become Unclassified.
        group_order: Preferred display order for the classes present in the holdings.

    Returns:
        Mean signed overweight, underweight and net active weights, and dimensionless Log beta.
        Each leg uses its own log-to-simple return ratio, with a factor of one at zero return.
        NAV less opening holdings captures material unexplained P&L and has no opening weight.
        The Total beta reconciles to full-model beta minus risk-layer beta.
    """
    returns = bridge.periodic_returns[['Benchmark', 'Full Model', 'Risk Layer']]
    starts, ends = full_weights.index, returns.index
    if (not starts.equals(risk_weights.index) or len(starts) != len(ends)
            or not starts.is_unique or not ends.is_unique or not ends.is_monotonic_increasing
            or (starts >= ends).any() or (ends[:-1] > starts[1:]).any()):
        raise ValueError('Opening weights must match the bridge windows in chronological order')
    if not np.isfinite(returns).all().all() or returns['Benchmark'].nunique() < 2:
        raise ValueError('Bridge returns must be finite and benchmark variance must be positive')
    if not asset_classes.index.is_unique:
        raise ValueError('An instrument can have only one asset-class label')
    for weights, pnl in ((full_weights, full_pnl), (risk_weights, risk_pnl)):
        if not pnl.index.equals(ends):
            raise ValueError('Class P&L and benchmark must share every bridge date')
        if not weights.columns.is_unique or not pnl.columns.is_unique:
            raise ValueError('Instrument identifiers must be unique within a leg')
        if not np.isfinite(weights).all().all() or not np.isfinite(pnl).all().all():
            raise ValueError('Opening weights and instrument P&L must be finite')
        if weights.loc[:, weights.columns.difference(pnl.columns)].ne(0).any().any():
            raise ValueError('A held instrument is missing from its leg’s P&L')

    full, risk = full_weights.align(risk_weights, axis=1, fill_value=0.)
    held = (full.ne(0) | risk.ne(0)).any()
    names = held.index[held]
    mapping = asset_classes.reindex(names).astype(object).fillna('Unclassified')
    residual_label = 'NAV less opening holdings'
    if mapping.isin(['Total', residual_label]).any():
        raise ValueError('Asset classes cannot use a reserved total or reconciliation label')

    def by_class(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.reindex(columns=names, fill_value=0.).T.groupby(mapping, sort=False).sum().T

    active = (full - risk).loc[:, names]
    table = pd.DataFrame({'Overweight': by_class(active.clip(lower=0)).mean(),
                          'Underweight': by_class(active.clip(upper=0)).mean(),
                          'Net active': by_class(active).mean()})
    classes = [group for group in dict.fromkeys(group_order) if group in table.index]

    def log_contributions(pnl: pd.DataFrame, log_return: pd.Series) -> pd.DataFrame:
        grouped = by_class(pnl)
        nav_return = np.expm1(log_return)
        gap = nav_return - grouped.sum(axis=1)
        if gap.abs().max() > 1e-12:
            grouped[residual_label] = gap
        conversion = log_return.div(nav_return.where(nav_return.ne(0))).fillna(1.)
        return grouped.mul(conversion, axis=0)

    spread = log_contributions(full_pnl, returns['Full Model']).sub(
        log_contributions(risk_pnl, returns['Risk Layer']), fill_value=0.)
    if not np.allclose(spread.sum(axis=1), returns['Full Model'] - returns['Risk Layer'],
                       atol=1e-12, rtol=0):
        raise ValueError('Asset-class log contributions do not reconcile to full minus risk')
    benchmark = returns['Benchmark']
    variance = benchmark.var()
    slopes = spread.apply(lambda series: series.cov(benchmark) / variance)
    table = table.join(slopes.rename('Log beta'), how='outer', sort=False)
    table = table.reindex(classes + [row for row in table.index if row not in classes])
    table.loc['Total'] = table.sum(axis=0)
    betas = bridge.regression_table[PerfStat.BETA.to_str()]
    if not np.isclose(table.at['Total', 'Log beta'], betas['Full Model'] - betas['Risk Layer'],
                      atol=1e-10, rtol=0):
        raise ValueError('Asset-class beta contributions do not reconcile to the bridge regression')
    return table.rename_axis('Asset class')
