"""Dated rank IC attribution and two-way panel covariance."""
import numpy as np
import pandas as pd


def decompose_rank_ic(scores: pd.DataFrame, outcomes: pd.DataFrame,
                      date_weights: pd.Series, *, varying_membership: bool = False) -> pd.DataFrame:
    """Attribute a weighted mean dated Spearman IC to persistent and within-asset ranks.

    Args:
        scores: Formation scores by asset, indexed by the realisation dates of their targets.
        outcomes: Corresponding forward returns with the same asset labels.
        date_weights: Weights by realisation date, e.g. the selected rows of SignalICReport.dated.
            Positive finite weights are normalised. Zero and missing weights exclude dates.
        varying_membership: Rank finite score/outcome pairs on each selected date. Each asset's
            persistent contribution uses its conditional mean unit ranks multiplied by its
            share of date weight. Within-asset deviations use those same conditional means.

    Returns:
        One row per asset with its weighted mean ranks and its two IC contributions.
        Summing both contributions over assets reproduces the weighted mean rank IC.
        Ties receive average ranks. By default selected dates require the same finite basket and
        nonconstant ranks. With no selected dates the contributions are missing.
    """
    if (not scores.index.is_unique or not outcomes.index.is_unique
            or not date_weights.index.is_unique
            or not scores.columns.is_unique or not outcomes.columns.is_unique
            or set(scores.columns) != set(outcomes.columns)):
        raise ValueError('expected unique dates and matching unique asset labels')
    if (date_weights.dropna() < 0).any() or np.isinf(date_weights).any():
        raise ValueError('date weights must be nonnegative and finite when supplied')
    w = date_weights[date_weights.gt(0)].astype(float)
    result = pd.DataFrame(index=scores.columns.rename('asset'),
                          columns=['mean_score_rank', 'mean_outcome_rank', 'persistent', 'within'],
                          dtype=float)
    if w.empty:
        return result
    w = w / w.sum()
    aligned = [p.reindex(index=w.index, columns=result.index) for p in (scores, outcomes)]
    matched = np.isfinite(aligned[0]) & np.isfinite(aligned[1])
    mass = matched.mul(w, axis=0).sum()
    # Nullable comparisons can leave pd.NA, which all() skips by default.
    if not varying_membership and not matched.fillna(False).all().all():
        raise ValueError('rank attribution requires a complete fixed basket on selected dates')
    units = []
    for panel, name in zip(aligned, ['mean_score_rank', 'mean_outcome_rank']):
        ranks = panel.where(matched).rank(axis=1, method='average')
        result[name] = ranks.mul(w, axis=0).sum() / mass
        centered = ranks.sub(ranks.mean(axis=1), axis=0)
        norm = np.sqrt(centered.pow(2).sum(axis=1))
        if norm.eq(0).any():
            raise ValueError('rank attribution requires nonconstant ranks on selected dates')
        units.append(centered.div(norm, axis=0))
    a, b = units
    mean_a = a.mul(w, axis=0).sum() / mass
    mean_b = b.mul(w, axis=0).sum() / mass
    result['persistent'] = mass * mean_a * mean_b
    result['within'] = ((a - mean_a) * (b - mean_b)).mul(w, axis=0).sum(min_count=1)
    return result


def decompose_signal_covariance(scores: pd.DataFrame, outcomes: pd.DataFrame) -> pd.Series:
    """Split pooled score–return covariance into asset, date and interaction components.

    Args:
        scores: Balanced dates-by-assets panel of formation scores in their original units.
        outcomes: Forward returns indexed by the same formation dates and asset labels.
            The order of the labels may differ.

    Returns:
        A Series in score times return units. With equal weight per cell and population
        divisors, pooled = persistent + common + within. Persistent is the covariance of
        asset means, common is the covariance of date means, and within is the mean
        product of the two-way demeaned panels. The full-period means are descriptive.

    Raises:
        ValueError: For empty, duplicated or mismatched axes, or nonfinite or complex values.
    """
    if (scores.empty or not scores.index.is_unique or not scores.columns.is_unique
            or not outcomes.index.is_unique or not outcomes.columns.is_unique
            or scores.shape != outcomes.shape or not scores.index.isin(outcomes.index).all()
            or not scores.columns.isin(outcomes.columns).all()):
        raise ValueError('expected nonempty panels with matching unique date and asset labels')
    components = []
    for panel in (scores, outcomes.reindex(index=scores.index, columns=scores.columns)):
        if any(pd.api.types.is_complex_dtype(dtype) for dtype in panel.dtypes):
            raise ValueError('the balanced panel must contain finite real values')
        values = panel.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError('the balanced panel must contain finite real values on every date')
        shifted = values - values[0, 0]
        centered = shifted - shifted.mean()
        asset = centered.mean(axis=0)
        date = centered.mean(axis=1, keepdims=True)
        components.append((centered, asset, date, centered - asset - date))
    return pd.Series([np.mean(x * y) for x, y in zip(*components)],
                     index=['pooled', 'persistent', 'common', 'within'], name='covariance')
