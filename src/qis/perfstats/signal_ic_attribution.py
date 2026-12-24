"""Cross-fitted hedge diagnostics, dated rank IC attribution and two-way panel covariance."""
from collections.abc import Sequence
from typing import Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from qis.perfstats.forward_return_targets import (
    ForwardReturnAdjustment, compute_forward_return_targets,
)
from qis.perfstats.signal_ic import (
    SignalICReport, compute_matched_signal_ic, compute_signal_ic_summary,
)


def compute_beta_reuse_ic(
        asset_returns: pd.DataFrame, factor_returns: pd.DataFrame, decision_dates: pd.DatetimeIndex,
        *, score_factor: str, horizons: Sequence[int], freq: str = 'ME',
        beta_ewma_span: float = 36, ewma_span: float | None = None,
        rolling_span: int | None = None, warmup_periods: int = 12,
        min_obs_per_date: int = 5,
) -> tuple[SignalICReport, pd.DataFrame]:
    """Compare same-fold and disjoint-fold hedges for a negative factor-loading score.

    Args:
        asset_returns: Finite additive increments, dates by assets on a complete native grid.
        factor_returns: Joint benchmark increments on the same grid, dates by named factors.
        decision_dates: Ordered native closes defining the non-overlapping holding windows.
        score_factor: Factor whose negative signed loading ranks the assets.
        horizons: Holding periods in decision steps.
        freq: Native pandas period-end frequency.
        beta_ewma_span: EWMA span in native periods for the through-origin loading fits.
        ewma_span: Decay span in valid dated ICs for the summary.
        rolling_span: Optional equal-weight window of valid dated ICs.
        warmup_periods: Minimum effective dates for paired HAC inference.
        min_obs_per_date: Minimum matched assets for each Spearman IC.

    Returns:
        Summary and dated weights in a SignalICReport, plus the two directional IC pairs.
        In the score-factor test other loadings come from the full fit. In the joint test
        every hedge loading comes from the chosen fold. A date needs both orientations and
        both target ICs for that test. Each date receives one weight in the HAC calculation.
    """
    # Deferred: qis/__init__ loads perfstats before portfolio, so a module-level import would
    # make any re-export of this module from qis.perfstats circular.
    from qis.portfolio.risk.ewm_factor_model import EwmLinearModel

    if not np.isfinite(beta_ewma_span) or beta_ewma_span <= 1:
        raise ValueError('beta_ewma_span must be finite and greater than one')
    dates = asset_returns.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.empty
            or not dates.equals(factor_returns.index)
            or not dates.equals(pd.date_range(dates[0], dates[-1], freq=freq))
            or not decision_dates.isin(dates).all()):
        raise ValueError('returns must share a complete native grid containing the decision dates')
    if (not asset_returns.columns.is_unique or not factor_returns.columns.is_unique
            or score_factor not in factor_returns or not np.isfinite(asset_returns).all().all()
            or not np.isfinite(factor_returns).all().all()):
        raise ValueError('expected finite labelled asset and factor returns including score_factor')
    if len(decision_dates) < 2 or len(dates) < 4:
        raise ValueError('require at least two decisions and four native returns')
    decay = 1 - 2 / (beta_ewma_span + 1)
    models = {}
    for fold, selection, step in [('full', slice(None), 1), ('A', slice(0, None, 2), 2),
                                  ('B', slice(1, None, 2), 2)]:
        model = EwmLinearModel(x=factor_returns.iloc[selection], y=asset_returns.iloc[selection])
        model.fit(span=None, ewm_lambda=decay ** step, is_x_correlated=True, warmup_period=0)
        models[fold] = {t: model.get_loadings_at_date(t).T for t in decision_dates[:-1]
                        if t >= model.x.index[0]}

    adjustments, scores = {}, {}
    for fold in ('A', 'B'):
        snapshots = models[fold]
        mixed = {t: models['full'][t].assign(**{score_factor: b[score_factor]})
                 for t, b in snapshots.items()}
        for leg, matrices in [('score_factor', mixed), ('joint', snapshots)]:
            adjustments[f'{leg}_{fold}'] = ForwardReturnAdjustment({freq: factor_returns}, matrices)
        scores[fold] = pd.DataFrame({t: -b[score_factor] for t, b in snapshots.items()}).T
    hedges = {leg: (adjustments[f'{leg}_A'], adjustments[f'{leg}_B'])
              for leg in ('score_factor', 'joint')}
    # Fold B has no fit before the second native date. Missing rows keep both score panels
    # on the formation dates without changing a value.
    fold_scores = tuple(scores[fold].reindex(index=decision_dates[:-1],
                                             columns=asset_returns.columns) for fold in 'AB')
    return compute_cross_fit_ic(decision_dates, {freq: asset_returns}, fold_scores, hedges,
                                horizons=horizons, eligible=None, signal_name='low_beta',
                                min_obs_per_date=min_obs_per_date, ewma_span=ewma_span,
                                rolling_span=rolling_span, warmup_periods=warmup_periods)


def _describe(value: object) -> str:
    if isinstance(value, (tuple, list)):
        return f"{type(value).__name__} of ({', '.join(type(v).__name__ for v in value)})"
    return type(value).__name__


def _is_pair(value: object, kind: type) -> bool:
    return (isinstance(value, (tuple, list)) and len(value) == 2
            and all(isinstance(item, kind) for item in value))


def _check_formation_panel(frame: pd.DataFrame, name: str) -> None:
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(f'{name}: expected a DatetimeIndex of formation dates, '
                         f'got {type(index).__name__}')
    if not index.is_unique:
        raise ValueError(f'{name}: duplicate formation date {index[index.duplicated()][0]}')
    columns = frame.columns
    if not columns.is_unique:
        raise ValueError(f'{name}: duplicate asset {columns[columns.duplicated()][0]!r}')


def compute_cross_fit_ic(
        decision_dates: pd.DatetimeIndex,
        asset_increments_by_freq: Mapping[str, pd.DataFrame],
        fold_scores: Tuple[pd.DataFrame, pd.DataFrame],  # formation dates by assets, A then B
        fold_adjustments: Mapping[str, Tuple[ForwardReturnAdjustment,
                                             ForwardReturnAdjustment]],  # hedge to (A, B)
        *,
        horizons: Sequence[int],  # holding periods in decision steps
        eligible: Optional[pd.DataFrame] = None,  # formation dates by assets, True if investable
        signal_name: str = 'score',  # label of the score in the summary
        min_obs_per_date: int = 5,  # matched assets per window
        ewma_span: Optional[float] = None,  # in valid dated ICs
        rolling_span: Optional[int] = None,  # in valid dated ICs
        warmup_periods: int = 12,  # effective dates required for a HAC interval
        hac_lags: int = 3,  # Bartlett lags, in valid dated ICs
        confidence_level: float = 0.95,  # two-sided, pointwise
) -> Tuple[SignalICReport, pd.DataFrame]:
    """Pair same-fold and disjoint-fold hedged rank ICs for caller-fitted loading folds.

    A score built from a fitted loading shares its estimation error with a hedge built from
    the same loading. The caller fits the loading on two disjoint sets of observations,
    folds A and B, and supplies each fold's score and, for every hedge, each fold's
    adjustment. For score fold f and other fold g, the same IC correlates score f with the
    return hedged by fold f, and the disjoint IC correlates score f with the return hedged
    by fold g. Each window averages the two orientations, requiring all four ICs. The reuse
    effect is the averaged same IC minus the averaged disjoint IC. All ICs are Spearman
    correlations on one common sample per window: eligible assets whose two fold scores,
    raw return and adjusted returns under every hedge are finite. The hedges of one call
    share that sample. The function fits nothing and never shifts, fills or rescales an input.

    The caller guarantees what qis cannot check:

    - The two folds share no observation. Alternate calendar months through formation is
      the reference design.
    - Each fold's score uses only that fold's fit.
    - Both folds use the same estimator and specification. With an EWMA of monthly decay
      lambda, a fold that advances two months per observation uses lambda squared.
    - Each snapshot is keyed by its availability date, at or before formation.
    - An asset with too few fold observations has a missing loading in that fold.
    - The factor increments are in the units of the fits.

    Args:
        decision_dates: Ordered, unique formation and realisation closes, as for
            compute_forward_return_targets, which sets the windows and target statuses.
        asset_increments_by_freq: Native pandas frequency to a frame of end-labelled additive
            asset increments, native end dates by assets.
        fold_scores: Fold A then fold B scores, formation dates by assets. Rows whose label
            is not a decision date are ignored.
        fold_adjustments: Hedge name to the fold A and fold B adjustments, whose snapshots
            hold that fold's loadings. The adjusted targets are named hedge_A and hedge_B.
        horizons: Distinct positive holding periods in decision steps.
        eligible: Formation dates by assets. A cell enters only if it equals True. A date or
            an asset absent from the frame is not eligible. None marks every asset eligible.
        signal_name: Label of the score in the summary and dated tables.
        min_obs_per_date: Minimum matched assets for each Spearman IC.
        ewma_span: Decay span in valid dated ICs for the summary.
        rolling_span: Optional equal-weight window of valid dated ICs.
        warmup_periods: Minimum effective dates for a HAC interval.
        hac_lags: Bartlett lag count in valid dated ICs.
        confidence_level: Two-sided pointwise confidence level.

    Returns:
        A SignalICReport grouped by hedge, with targets same and disjoint and reference
        target disjoint. On the same rows, mean_ic_minus_reference and its interval measure
        the reuse effect. Also the orientation table with horizon, formation_date,
        realisation_date, n_assets, same, disjoint, hedge and score_fold, one row per
        window, hedge and score fold.

    Raises:
        TypeError: If fold_scores is not a pair of DataFrames, fold_adjustments is not a
            mapping, a hedge value is not a pair of ForwardReturnAdjustment, or eligible is
            neither None nor a DataFrame.
        ValueError: If a score or eligibility panel lacks a unique DatetimeIndex or unique
            columns, a score panel has no row on a decision date, fold_adjustments is empty,
            or a hedge name or signal_name is not a nonempty string. The called functions
            raise for invalid dates, horizons, increments, snapshots, breadth and settings.
    """
    if not _is_pair(fold_scores, pd.DataFrame):
        raise TypeError('fold_scores must be a pair of DataFrames, fold A then fold B, '
                        f'got {_describe(fold_scores)}')
    for fold, frame in zip('AB', fold_scores):
        _check_formation_panel(frame, f'fold {fold} scores')
        if not frame.index.isin(decision_dates).any():
            span = f'{frame.index.min()} to {frame.index.max()}' if len(frame) else 'no dates'
            raise ValueError(f'fold {fold} scores: no row on a decision date, index spans {span}')
    if not isinstance(fold_adjustments, Mapping):
        raise TypeError('fold_adjustments must map hedge names to fold pairs, '
                        f'got {_describe(fold_adjustments)}')
    if not fold_adjustments:
        raise ValueError('fold_adjustments must name at least one hedge')
    for hedge, pair in fold_adjustments.items():
        if not isinstance(hedge, str) or not hedge:
            raise ValueError(f'hedge names must be nonempty strings, got {hedge!r}')
        if not _is_pair(pair, ForwardReturnAdjustment):
            raise TypeError(f'hedge {hedge!r} needs a pair of ForwardReturnAdjustment, '
                            f'fold A then fold B, got {_describe(pair)}')
    if eligible is not None:
        if not isinstance(eligible, pd.DataFrame):
            raise TypeError(f'eligible must be a DataFrame or None, got {_describe(eligible)}')
        _check_formation_panel(eligible, 'eligible')
    if not isinstance(signal_name, str) or not signal_name:
        raise ValueError(f'signal_name must be a nonempty string, got {signal_name!r}')

    adjustments = {f'{hedge}_{fold}': adjustment for hedge, pair in fold_adjustments.items()
                   for fold, adjustment in zip('AB', pair)}
    panel = compute_forward_return_targets(decision_dates, asset_increments_by_freq,
                                           horizons=horizons, adjustments=adjustments)
    for fold, frame in zip('AB', fold_scores):
        series = frame.rename_axis(index='formation_date', columns='asset').stack()
        panel = panel.join(series.rename(fold), on=['formation_date', 'asset'], validate='m:1')
    if eligible is None:
        panel['eligible'] = True
    else:
        flags = eligible.eq(True).rename_axis(index='formation_date', columns='asset').stack()
        panel = panel.join(flags.rename('eligible'), on=['formation_date', 'asset'],
                           validate='m:1')
        panel['eligible'] = panel['eligible'].eq(True)
    dated = compute_matched_signal_ic(panel, signals=['A', 'B'], targets=['raw', *adjustments],
                                      reference_target='raw', min_obs_per_date=min_obs_per_date)
    keys = ['horizon', 'formation_date', 'realisation_date', 'n_assets']
    wide = dated.query("sample == 'common'").pivot(index=keys, columns=['signal', 'target'],
                                                   values='ic')
    parts = []
    for hedge in fold_adjustments:
        for fold, other in [('A', 'B'), ('B', 'A')]:
            pair = wide[[(fold, f'{hedge}_{fold}'), (fold, f'{hedge}_{other}')]].copy()
            pair.columns = ['same', 'disjoint']
            parts.append(pair.assign(hedge=hedge, score_fold=fold).reset_index())
    folds = pd.concat(parts, ignore_index=True)
    groups = folds.groupby([*keys, 'hedge'])[['same', 'disjoint']]
    means = groups.mean().where(groups.count().eq(2).all(axis=1), axis=0)
    delta = (means.same - means.disjoint).rename('ic_minus_reference')
    observations = means.reset_index().melt(id_vars=[*keys, 'hedge'], var_name='target',
                                            value_name='ic')
    observations = observations.join(delta, on=[*keys, 'hedge'])
    observations.loc[observations.target.eq('disjoint'), 'ic_minus_reference'] = np.nan
    observations = observations.assign(sample='common', signal=signal_name, method='spearman',
                                       reference_target='disjoint')
    report = compute_signal_ic_summary(observations, group_by=['hedge'], ewma_span=ewma_span,
                                       rolling_span=rolling_span, warmup_periods=warmup_periods,
                                       hac_lags=hac_lags, confidence_level=confidence_level)
    return report, folds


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
