"""Measure dated and per-asset information coefficients (ICs) on matched observations.

Each dated IC correlates formation scores with realised forward returns on a specified
set of eligible assets. The adjusted-minus-reference difference uses the same names.
For normalized date weights w, the horizon-level IC-IR is the weighted mean IC divided
by its sample standard deviation, and the effective count is 1 / sum(w**2). The IC
and its matched difference each use their own finite dates. ICs are dimensionless.
Signal formation and forward-return construction are upstream.
"""
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from qis.perfstats.signal_diagnostics import _ic_correlation
from qis.utils.quantile_buckets import EmptyQuantileBucketError, compute_bucket_codes
from qis.utils.regression import _validate_hac_settings, estimate_hac_regression


class ICStatus(str, Enum):
    """Outcome of a correlation on matched assets or dates.

    Attributes:
        INSUFFICIENT_ASSETS: Fewer eligible, finite names than the specified minimum.
        INSUFFICIENT_DATES: Fewer eligible, finite dates for an asset than the minimum.
        CONSTANT_SCORE: The selected formation scores are identical.
        CONSTANT_TARGET: The selected target has zero range within numerical tolerance.
        OK: The IC is defined on the selected sample.
    """

    INSUFFICIENT_ASSETS = 'insufficient_assets'
    INSUFFICIENT_DATES = 'insufficient_dates'
    CONSTANT_SCORE = 'constant_score'
    CONSTANT_TARGET = 'constant_target'
    OK = 'ok'


class ICInferenceStatus(str, Enum):
    """Availability of pointwise inference for a selected series of dated ICs.

    Attributes:
        INSUFFICIENT_HISTORY: The rolling window has yet to fill.
        INSUFFICIENT_DATES: The selected series has too few effective observations.
        ZERO_DISPERSION: All selected values agree within floating-point tolerance.
        OK: A pointwise HAC standard error and confidence interval are available.
    """

    INSUFFICIENT_HISTORY = 'insufficient_history'
    INSUFFICIENT_DATES = 'insufficient_dates'
    ZERO_DISPERSION = 'zero_dispersion'
    OK = 'ok'


@dataclass(frozen=True)
class SignalICReport:
    """Dated weights and endpoint statistics for one historical weighting policy.

    Attributes:
        dated: Input rows through the cutoff, sorted by realisation date. Each selected
            row carries its normalized IC weight and, separately, its paired weight.
            Excluded observations have missing weights.
        summary: One row per group, horizon, sample, signal and target. Includes valid
            and selected date counts, Kish effective counts, mean breadth, mean IC,
            sample standard deviation, IC-IR, positive hit rate, mean paired difference,
            pointwise HAC errors and bounds, inference statuses and estimator settings.
            ic_pvalue and difference_pvalue are the two-sided, zero-null, normal-reference
            p-values of the HAC fits that give the standard errors, without family adjustment.
    """

    dated: pd.DataFrame
    summary: pd.DataFrame


_GROUP_KEYS = ('horizon', 'sample', 'signal', 'target')
_SUMMARY_FIELDS = (
    'n_windows', 'n_valid', 'n_selected', 'effective_n', 'n_paired_valid',
    'n_paired_selected', 'paired_effective_n', 'mean_n_assets',
    'mean_ic', 'std_ic', 'ic_ir', 'hit_rate', 'ic_hac_se', 'ic_lower', 'ic_upper', 'ic_pvalue',
    'inference', 'effective_hac_lags', 'mean_ic_minus_reference', 'difference_hac_se',
    'difference_lower', 'difference_upper', 'difference_pvalue', 'paired_inference',
    'paired_effective_hac_lags',
    'as_of', 'weighting', 'ewma_span', 'rolling_span', 'warmup_periods', 'hac_lags',
    'confidence_level',
)
_EXTRA_FIELDS = ('mean_{}', '{}_hac_se', '{}_lower', '{}_upper', '{}_pvalue', '{}_inference')
_PAYOFF_COLUMNS = ('payoff', 'payoff_timing', 'payoff_selection')


def _matched_ic(score: np.ndarray, outcome: np.ndarray, reference_scale: float,
                min_count: int, correlation: Callable,
                insufficient: ICStatus = ICStatus.INSUFFICIENT_ASSETS) -> tuple[float, ICStatus]:
    if len(score) < min_count:
        return np.nan, insufficient
    if np.all(score == score[0]):
        return np.nan, ICStatus.CONSTANT_SCORE
    scale = max(reference_scale, np.abs(outcome).max())
    if np.ptp(outcome) <= 8.0 * np.finfo(float).eps * scale:
        return np.nan, ICStatus.CONSTANT_TARGET
    return float(correlation(score, outcome)[0]), ICStatus.OK


_SLOPE_STATUSES = (ICStatus.OK, ICStatus.CONSTANT_TARGET)


def _center_outcome(outcome: np.ndarray) -> np.ndarray:
    """Preserve exact zero residuals for a constant even if its sample mean rounds."""
    if np.all(outcome == outcome[0]):
        return np.zeros_like(outcome)
    return outcome - outcome.mean()


def _ols_slope(score: np.ndarray, outcome: np.ndarray) -> float:
    """Coefficient of the score in the OLS of the outcome on the score, with intercept."""
    centred = score - score.mean()
    return float(np.dot(centred, _center_outcome(outcome)) / np.dot(centred, centred))


def _per_asset_slope(score: np.ndarray, outcome: np.ndarray, status: ICStatus) -> tuple[float, str]:
    """Fit the matched slope and distinguish a defined flat return from an undefined IC."""
    if status not in _SLOPE_STATUSES:
        return np.nan, status.value
    # Exact binary rescaling keeps centred dot products in range across score/return units.
    _, x_exp = np.frexp(np.max(np.abs(score)))
    _, y_exp = np.frexp(np.max(np.abs(outcome)))
    x, y = np.ldexp(score, -x_exp), np.ldexp(outcome, -y_exp)
    # An intercept absorbs translations. Remove large common levels before taking means.
    scaled = _ols_slope(x - x[0], y - y[0])
    with np.errstate(over='ignore'):
        slope = np.ldexp(scaled, y_exp - x_exp)
    if not np.isfinite(slope):
        return np.nan, 'nonfinite_slope'
    return float(slope), ICStatus.OK.value


def _joint_slopes(scores: dict, outcomes: dict, estimates: dict) -> dict:
    """Score coefficients of the OLS of each outcome on all scores, with intercept.

    Require sufficient matched assets and a full-rank centred design. A constant outcome
    has zero coefficients. One score reproduces its single slope.
    """
    signals = list(scores)
    slopes = {}
    for target, outcome in outcomes.items():
        if any(estimates[signal][target][1] not in _SLOPE_STATUSES for signal in signals):
            continue
        if len(signals) == 1:
            slopes[(signals[0], target)] = _ols_slope(scores[signals[0]], outcome)
            continue
        design = np.column_stack([scores[signal] - scores[signal].mean() for signal in signals])
        coefficients, _, rank, _ = np.linalg.lstsq(design, _center_outcome(outcome), rcond=None)
        if rank < len(signals):
            continue
        for signal, coefficient in zip(signals, coefficients):
            slopes[(signal, target)] = float(coefficient)
    return slopes


def _bucket_codes(score: np.ndarray, n_quantiles: int) -> Optional[np.ndarray]:
    """Return codes 0 to n_quantiles - 1 of the score buckets, or None for an empty bucket."""
    try:
        return compute_bucket_codes(score, n_quantiles)
    except EmptyQuantileBucketError:
        return None


def _bucket_means(codes: np.ndarray, outcome: np.ndarray, n_quantiles: int) -> list:
    """Equal-weight mean outcome of each bucket, lowest first, and top minus bottom."""
    means = [float(outcome[codes == k].mean()) for k in range(n_quantiles)]
    return [*means, means[-1] - means[0]]


def _matched_panel(observations, signals, targets, reference_target, group_by, fields):
    """Validate and copy the point-in-time observation columns shared by both IC axes."""
    if not isinstance(observations, pd.DataFrame):
        raise TypeError('observations must be a DataFrame')
    if any(isinstance(names, str) for names in (signals, targets, group_by)):
        raise ValueError('signals, targets and group_by must be sequences of column names')
    signals, targets, group_by = tuple(signals), tuple(targets), tuple(group_by)
    if not signals or not targets or reference_target not in targets:
        raise ValueError('supply signals and targets including the reference_target')
    window_keys = [*group_by, 'horizon', 'formation_date', 'realisation_date']
    required = [*window_keys, 'asset', 'eligible', *signals, *targets]
    if (not observations.columns.is_unique or len(set(required)) != len(required)
            or set(group_by).intersection([*fields, *_SUMMARY_FIELDS, 'weight', 'paired_weight',
                                           'ic_scope_id', 'ic_window_id', 'ic_panel_id'])):
        raise ValueError('input column names and group identifiers must be distinct')
    missing = set(required).difference(observations.columns)
    if missing:
        raise ValueError(f'missing required observation columns: {sorted(missing)}')

    panel = observations[required].reset_index(drop=True)
    for date in ('formation_date', 'realisation_date'):
        panel[date] = pd.to_datetime(panel[date], errors='raise')
    if panel[['horizon', 'asset', 'formation_date', 'realisation_date']].isna().any().any():
        raise ValueError('horizon, asset and window dates must be present')
    if (panel['formation_date'] >= panel['realisation_date']).any():
        raise ValueError('formation_date must precede realisation_date')
    if panel.duplicated([*window_keys, 'asset']).any():
        raise ValueError('duplicate asset within a group and decision window')
    for name in (*signals, *targets):
        numeric = pd.to_numeric(panel[name], errors='raise')
        if np.iscomplexobj(numeric):
            raise ValueError(f'{name} must contain real numbers')
        panel[name] = numeric.to_numpy(dtype=float, na_value=np.nan)

    samples = {'common': targets}
    for target in targets:
        if target != reference_target:
            samples[f'{reference_target}_vs_{target}'] = (reference_target, target)
    samples[f'available_{reference_target}'] = (reference_target,)

    return panel, samples, signals, group_by


def _window_ids(panel, samples, signals, group_by):
    """Identify each sample's source window independently of asset order and future data."""
    keys = [*group_by, 'horizon', 'formation_date', 'realisation_date']
    windows = panel.groupby(keys, observed=True, dropna=False).indices
    records = []
    for sample, targets in samples.items():
        columns = [*keys, 'asset', 'eligible', *sorted(signals), *sorted(targets)]
        schema = repr((tuple(keys), tuple(sorted(signals)), tuple(sorted(targets)))).encode()
        hashed = pd.util.hash_pandas_object(panel[columns], index=False).to_numpy()
        for key, positions in windows.items():
            rows = np.sort(hashed[positions]).astype('<u8', copy=False)
            window_id = sha256(schema + rows.tobytes()).hexdigest()
            scope = repr(tuple(zip(group_by, key[:len(group_by)])))
            records.append((*key, sample, scope, window_id))
    return pd.DataFrame.from_records(records, columns=[*keys, 'sample', 'ic_scope_id',
                                                       'ic_window_id'])


def _history_id(windows):
    """Combine window fingerprints for a single scope, sample, horizon and realised cutoff."""
    return sha256(''.join(sorted(windows)).encode('ascii')).hexdigest()


def _matched_samples(window, signals, samples):
    """Yield matched pairs and successive coverage counts from the same selection masks."""
    scores = {name: window[name].to_numpy() for name in signals}
    outcomes = {name: window[name].to_numpy() for name in samples['common']}
    scored = window['eligible'].eq(True).to_numpy(dtype=bool, na_value=False)
    n_eligible = int(np.count_nonzero(scored))
    for score in scores.values():
        scored = scored & np.isfinite(score)
    n_scored = int(np.count_nonzero(scored))
    finite = {name: np.isfinite(outcome) for name, outcome in outcomes.items()}
    for sample, sample_targets in samples.items():
        mask = scored.copy()
        for target in sample_targets:
            mask &= finite[target]
        matched = {name: outcomes[name][mask] for name in sample_targets}
        selected = {signal: scores[signal][mask] for signal in signals}
        coverage = (len(window), n_eligible, n_eligible - n_scored,
                    n_scored - len(matched[sample_targets[0]]))
        yield sample, selected, matched, coverage


def standardise_scores_at_formation(
        observations: pd.DataFrame, *, signals: Sequence[str], group_by: Sequence[str] = (),
        min_history: int = 12, suffix: str = '_std',
) -> pd.DataFrame:
    """Standardise each asset's score against its finite history through formation.

    Args:
        observations: Long panel with formation_date, asset, horizon and scope keys.
        signals: Formation scores. Repeated windows with the same asset, scope, horizon
            and formation date must agree on the scores and count once in the history.
        group_by: Scope columns separating independent histories.
        min_history: Minimum finite dates, including the current observation.
        suffix: Suffix for the new columns.

    Returns:
        A copy in input order. Each added score is (s - expanding mean) / population SD.
        Short or constant histories and nonfinite current scores give missing values.
    """
    if (not isinstance(min_history, (int, np.integer)) or isinstance(min_history, bool)
            or min_history < 1):
        raise ValueError('min_history must be a positive integer')
    if isinstance(signals, str) or isinstance(group_by, str):
        raise ValueError('signals and group_by must be sequences of column names')
    keys = [*group_by, 'horizon', 'asset']
    names = list(signals)
    required = [*keys, 'formation_date', *names]
    output = [name + suffix for name in names]
    if (not names or len(set(required)) != len(required) or not observations.columns.is_unique
            or set(output).intersection(observations.columns)):
        raise ValueError('supply distinct score, scope and new output names')
    panel = observations.loc[:, required].reset_index(drop=True)
    panel['formation_date'] = pd.to_datetime(panel['formation_date'], errors='raise')
    if panel[['horizon', 'asset', 'formation_date']].isna().any().any():
        raise ValueError('horizon, asset and formation date must be present')
    result = observations.copy()
    if panel.empty:
        return result.assign(**dict.fromkeys(output, np.nan))
    for name in names:
        values = pd.to_numeric(panel[name], errors='raise')
        if np.iscomplexobj(values):
            raise ValueError(f'{name} must contain real numbers')
        panel[name] = values.to_numpy(dtype=float, na_value=np.nan)
    panel[names] = panel[names].where(np.isfinite(panel[names]))
    clock = [*keys, 'formation_date']
    repeated = panel.duplicated(clock).any()
    if repeated:
        original_clock = pd.MultiIndex.from_frame(panel[clock])
        panel = panel.drop_duplicates()
        if panel.duplicated(clock).any():
            raise ValueError('conflicting scores at the same formation date')
    panel = panel.sort_values('formation_date', kind='stable')
    history = panel.groupby(keys, sort=False, observed=True, dropna=False)[names].expanding(
        min_periods=min_history)
    levels = list(range(len(keys)))
    mean = history.mean().droplevel(levels)
    sd = history.std(ddof=0).droplevel(levels)
    z = (panel[names] - mean) / sd.where(sd > 0)
    if repeated:
        z.index = pd.MultiIndex.from_frame(panel.loc[z.index, clock])
        result[output] = z.reindex(original_clock).to_numpy()
    else:
        result[output] = z.sort_index().to_numpy()
    return result


def compute_matched_signal_ic(
        observations: pd.DataFrame,
        *,
        signals: Sequence[str],
        targets: Sequence[str],
        reference_target: str,
        group_by: Sequence[str] = (),
        min_obs_per_date: int = 5,
        method: str = 'spearman',
        slopes: bool = False,  # add the dated columns slope and joint_slope
        n_quantiles: Optional[int] = None,  # add quantile_1 to quantile_n and quantile_spread
        payoffs: bool = False,
) -> pd.DataFrame:
    """Correlate formation scores with forward returns on matched cross-sections.

    Each observed window emits a common sample across all targets, a reference-versus-target
    sample for each other target, and an available-reference sample. All samples require
    eligibility and finite values of every requested score. Sample labels persist when the
    memberships coincide or the window has zero eligible assets.

    Args:
        observations: One row per group, horizon, formation_date, realisation_date and asset.
            Supply scores and eligibility known at formation, and realised targets for that
            window. Rows with eligible equal to True enter the sample. Scores are used at the
            supplied formation date without resampling or lagging.
        signals: Distinct numeric formation-score columns.
        targets: Distinct numeric forward-outcome columns, including the reference.
        reference_target: Target used for paired comparisons within each sample.
        group_by: Additional identifiers such as fund, taxonomy or run ID. Each combination
            has its own cross-section and is included in the persisted window identity.
        min_obs_per_date: Minimum number of distinct matched assets, at least two.
        method: 'spearman' uses average ranks for ties. 'pearson' uses the supplied values.
        slopes: Add slope, the coefficient of the score in the OLS of the target on that
            score with intercept, and joint_slope, its coefficient in the OLS of the target on
            all requested scores with intercept. Both are in target units per score point.
            A constant target has zero slopes on an identified design and an undefined IC.
        n_quantiles: Add quantile_1 to quantile_n, the equal-weight mean target of each
            score bucket of ``qis.utils.quantile_buckets.compute_bucket_codes`` with bucket 1
            holding the lowest scores, and quantile_spread, quantile_n minus quantile_1. An
            integer of at least two.
        payoffs: Add the signal portfolio return (equal-weight mean of score times outcome),
            the timing leg (product of the two cross-sectional means) and the selection leg
            (signal portfolio return minus timing leg). All three use the same matched names
            and breadth minimum, regardless of IC status.
            Targets retain their supplied units. No annualisation or score scaling is applied.

    Returns:
        Dated rows with window keys, ic_scope_id, ic_window_id, sample, signal, target,
        method, reference_target,
        n_assets, ic, status and ic_minus_reference. The difference requires two defined
        ICs on the same names and is missing on reference rows. Pass the table directly
        to compute_signal_ic_summary, using the same group_by to summarize each group.
        The optional columns follow ic_minus_reference, slopes first. All use the names
        of the row's sample. Slopes require sufficient assets and variation in the score.
        Joint slopes require full column rank of the centred scores. Buckets require an
        ok IC status and a populated bucket at each level. Standardise scores before
        calling for a slope per standard deviation.

    Raises:
        ValueError: For invalid columns, duplicate asset-window keys, missing or unordered
            endpoints, invalid breadth, an unsupported method or an invalid n_quantiles.
        TypeError: If observations is not a DataFrame.
    """
    if (isinstance(min_obs_per_date, (bool, np.bool_))
            or not isinstance(min_obs_per_date, (int, np.integer)) or min_obs_per_date < 2):
        raise ValueError('min_obs_per_date must be an integer of at least two')
    if n_quantiles is not None and (
            isinstance(n_quantiles, (bool, np.bool_))
            or not isinstance(n_quantiles, (int, np.integer)) or n_quantiles < 2):
        raise ValueError(f'n_quantiles must be an integer of at least two, got {n_quantiles!r}')
    correlation = _ic_correlation(method)
    fields = ['sample', 'signal', 'target', 'method', 'reference_target',
              'n_assets', 'ic', 'status', 'ic_minus_reference']
    if slopes:
        fields += ['slope', 'joint_slope']
    if n_quantiles is not None:
        fields += [f'quantile_{k}' for k in range(1, n_quantiles + 1)] + ['quantile_spread']
    if payoffs:
        fields += _PAYOFF_COLUMNS
    panel, samples, signals, group_by = _matched_panel(
        observations, signals, targets, reference_target, group_by, fields)
    window_keys = [*group_by, 'horizon', 'formation_date', 'realisation_date']
    records = []
    for key, window in panel.groupby(window_keys, sort=True, observed=True, dropna=False):
        for sample, selected, matched, _ in _matched_samples(window, signals, samples):
            reference_scale = np.abs(matched[reference_target]).max(initial=0.0)
            estimates = {signal: {name: _matched_ic(selected[signal], outcome, reference_scale,
                                                    min_obs_per_date, correlation)
                                  for name, outcome in matched.items()}
                         for signal in signals}
            joint = _joint_slopes(selected, matched, estimates) if slopes else {}
            for signal in signals:
                score = selected[signal]
                reference_ic = estimates[signal][reference_target][0]
                codes = None
                if n_quantiles is not None and any(
                        status is ICStatus.OK for _, status in estimates[signal].values()):
                    codes = _bucket_codes(score, n_quantiles)
                for target, (ic, status) in estimates[signal].items():
                    difference = np.nan if target == reference_target else ic - reference_ic
                    added = []
                    if slopes:
                        single = (_ols_slope(score, matched[target]) if status in _SLOPE_STATUSES
                                  else np.nan)
                        added += [single, joint.get((signal, target), np.nan)]
                    if n_quantiles is not None:
                        added += (_bucket_means(codes, matched[target], n_quantiles)
                                  if status is ICStatus.OK and codes is not None
                                  else [np.nan] * (n_quantiles + 1))
                    if payoffs:
                        if len(score) >= min_obs_per_date:
                            outcome = matched[target]
                            payoff = np.mean(score * outcome)
                            timing = np.mean(score) * np.mean(outcome)
                            added += [payoff, timing, payoff - timing]
                        else:
                            added += [np.nan, np.nan, np.nan]
                    records.append((*key, sample, signal, target, method, reference_target,
                                    len(score), ic, status.value, difference, *added))
    dated = pd.DataFrame.from_records(records, columns=[*window_keys, *fields])
    ids = _window_ids(panel, samples, signals, group_by)
    dated = dated.merge(ids, on=[*window_keys, 'sample'], how='left', validate='many_to_one')
    return dated[[*window_keys, 'ic_scope_id', 'ic_window_id', *fields]]


def _realised_history(panel: pd.DataFrame, as_of):
    dates = panel['realisation_date']
    if dates.isna().any():
        raise ValueError('missing realisation_date')
    cutoff = dates.max() if as_of is None else pd.Timestamp(as_of)
    if as_of is not None and pd.isna(cutoff):
        raise ValueError('as_of must be a valid timestamp')
    return panel.loc[dates <= cutoff], cutoff


def compute_per_asset_ic(
        observations: pd.DataFrame, *, signals: Sequence[str], targets: Sequence[str],
        reference_target: str, group_by: Sequence[str] = (), min_dates: int = 12,
        method: str = 'spearman', as_of: Optional[pd.Timestamp] = None,
        slopes: bool = False,
) -> pd.DataFrame:
    """Correlate each asset's formation score and forward return across matched dates.

    Args:
        observations: The asset-window panel used by compute_matched_signal_ic.
        signals: Formation score columns. Every requested score must be finite.
        targets: Forward-return columns, in the caller's original return units.
        reference_target: Target used for pairwise samples and matched IC differences.
        group_by: The same scope keys as the dated IC, including any run or specification IDs.
        min_dates: Minimum usable dates per asset, at least two.
        method: Spearman (average ranks for ties) or Pearson, in lower case.
        as_of: Inclusive realisation cutoff, defaulting to the latest realisation.
        slopes: Include the intercept-fitted OLS slope of the forward target on the
            formation score, using the original units and the same matched dates as the IC.
            The slope is in target units per score point, with equal date weights.

    Returns:
        One row per group, horizon, asset, sample, signal and target, with n_dates,
        ic, status, ic_minus_reference, min_dates, as_of and the sample's ic_panel_id.
        Each usable date has equal weight. The common, pairwise and available-reference
        masks follow the dated IC. n_windows counts supplied asset windows realised through
        as_of, n_eligible counts those eligible at formation, and n_missing_score counts
        eligible windows with any nonfinite requested score. Among the remaining windows,
        n_missing_target counts those missing any target required by the sample.
        score_family and sample_targets are JSON arrays of those required column names.
        Thus n_eligible = n_missing_score + n_missing_target + n_dates. With slopes=True,
        slope_status is ok for a finite slope (including zero for an exactly constant
        return on a varying score), insufficient_dates, constant_score or nonfinite_slope.

    Raises:
        ValueError: For invalid panel keys, method or minimum, or ambiguous asset dates.
    """
    if (isinstance(min_dates, (bool, np.bool_)) or not isinstance(min_dates, (int, np.integer))
            or min_dates < 2):
        raise ValueError('min_dates must be an integer of at least two')
    correlation = _ic_correlation(method)
    fields = ['sample', 'signal', 'target', 'method', 'reference_target', 'n_dates', 'ic',
              'status', 'ic_minus_reference', 'min_dates', 'as_of']
    extra = ['n_windows', 'n_eligible', 'n_missing_score', 'n_missing_target']
    if slopes:
        extra += ['slope', 'slope_status']
    panel, samples, signals, group_by = _matched_panel(
        observations, signals, targets, reference_target, group_by,
        [*fields, *extra, 'score_family', 'sample_targets'])
    panel, cutoff = _realised_history(panel, as_of)
    keys = [*group_by, 'horizon', 'asset']
    for date in ('formation_date', 'realisation_date'):
        if panel.duplicated([*keys, date]).any():
            raise ValueError(f'duplicate {date} within an asset and horizon')
    records = []
    for key, history in panel.groupby(keys, observed=True, dropna=False):
        for sample, scores, outcomes, coverage in _matched_samples(history, signals, samples):
            scale = np.abs(outcomes[reference_target]).max(initial=0.0)
            for signal, score in scores.items():
                estimates = {target: _matched_ic(score, r, scale, min_dates, correlation,
                                                 ICStatus.INSUFFICIENT_DATES)
                             for target, r in outcomes.items()}
                ref = estimates[reference_target][0]
                for target, (ic, status) in estimates.items():
                    diff = np.nan if target == reference_target else ic - ref
                    fit = _per_asset_slope(score, outcomes[target], status) if slopes else ()
                    records.append((*key, sample, signal, target, method, reference_target,
                                    len(score), ic, status.value, diff, min_dates, cutoff,
                                    *coverage, *fit))
    result = pd.DataFrame.from_records(records, columns=[*keys, *fields, *extra])
    ids = _window_ids(panel, samples, signals, group_by)
    scope = [*group_by, 'horizon', 'sample']
    histories = ids.groupby(scope, observed=True, dropna=False).agg(
        ic_scope_id=('ic_scope_id', 'first'), ic_panel_id=('ic_window_id', _history_id))
    result = result.merge(histories, on=scope, how='left', validate='many_to_one')
    result['score_family'] = json.dumps(signals, ensure_ascii=False, default=str)
    result['sample_targets'] = result['sample'].map(
        {k: json.dumps(v, ensure_ascii=False, default=str) for k, v in samples.items()})
    return result[[*keys, *fields, 'ic_scope_id', 'ic_panel_id',
                   'score_family', 'sample_targets', *extra]]


def compute_dated_ic_dispersion(dated_ic: pd.DataFrame, *, group_by: Sequence[str] = (),
                                as_of: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Compare the sample dispersion of dated ICs with the changing-basket null.

    Args:
        dated_ic: Dated IC table from compute_matched_signal_ic, including n_assets.
        group_by: Additional grouping columns used in the dated IC table.
        as_of: Inclusive cutoff on realisation_date. Dates with a finite IC count equally.

    Returns:
        One row per group, horizon, sample, signal and target. observed_std uses ddof=1,
        null_std = sqrt(mean(1/(n_assets-1))) on the same dates, and dispersion_ratio
        divides the former by the latter. The benchmark assumes zero selection and
        exchangeable independent pairing of nonconstant ranks (or the Gaussian Pearson
        null). It measures cross-sectional dispersion, in IC units, before annualisation.
        Fewer than two valid dates give a missing observed_std and ratio.

    Raises:
        ValueError: For ambiguous dates or groups, or invalid counts for defined ICs.
    """
    if isinstance(group_by, str):
        raise ValueError('group_by must be a sequence of column names')
    keys = [*group_by, *_GROUP_KEYS]
    fields = ['n_dates', 'observed_std', 'null_std', 'dispersion_ratio', 'as_of']
    required = [*keys, 'realisation_date', 'ic', 'n_assets']
    if (len(set(required)) != len(required) or set(fields).intersection(keys)
            or not dated_ic.columns.is_unique or not set(required).issubset(dated_ic.columns)):
        raise ValueError('expected distinct group keys, realisation_date, ic and n_assets')
    metadata = [c for c in ('method', 'reference_target') if c in dated_ic and c not in keys]
    data = dated_ic[required + metadata].copy()
    data['realisation_date'] = pd.to_datetime(data['realisation_date'], errors='raise')
    data, cutoff = _realised_history(data, as_of)
    if data.duplicated([*keys, 'realisation_date']).any():
        raise ValueError('duplicate realisation_date within a dated IC group')
    records = []
    for key, group in data.groupby(keys, observed=True, dropna=False, sort=False):
        if any(group[col].nunique(dropna=False) != 1 for col in metadata):
            raise ValueError(f'method and reference_target must be constant within group {key}')
        if np.iscomplexobj(group['ic']) or np.iscomplexobj(group['n_assets']):
            raise ValueError('ic and n_assets must contain real numbers')
        ic = group['ic'].to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(ic)
        values = ic[valid]
        counts = group.loc[valid, 'n_assets'].to_numpy(dtype=float, na_value=np.nan)
        if not np.all(np.isfinite(counts) & (counts >= 2) & (counts == np.floor(counts))):
            raise ValueError('finite dated ICs require integer n_assets of at least two')
        std = np.std(values - values[0], ddof=1) if len(values) >= 2 else np.nan
        null = np.sqrt(np.mean(1. / (counts - 1.))) if len(counts) else np.nan
        records.append((*key, len(counts), std, null, std / null, cutoff,
                        *(group[c].iat[0] for c in metadata)))
    return pd.DataFrame.from_records(records, columns=[*keys, *fields, *metadata])


@dataclass
class _SeriesEstimate:
    weights: pd.Series
    n_valid: int
    effective_n: float = 0.0
    effective_lags: int = 0
    mean: float = np.nan
    std: float = np.nan
    ic_ir: float = np.nan
    hit_rate: float = np.nan
    se: float = np.nan
    lower: float = np.nan
    upper: float = np.nan
    pvalue: float = np.nan
    status: ICInferenceStatus = ICInferenceStatus.INSUFFICIENT_DATES


def _estimate_series(values: pd.Series,
                     ewma_span: Optional[float],
                     rolling_span: Optional[int],
                     warmup_periods: int,
                     hac_lags: int,
                     confidence_level: float) -> _SeriesEstimate:
    finite = values.loc[np.isfinite(values)]
    estimate = _SeriesEstimate(weights=pd.Series(dtype=float), n_valid=len(finite))
    if rolling_span is not None and len(finite) < rolling_span:
        estimate.status = ICInferenceStatus.INSUFFICIENT_HISTORY
        return estimate
    selected = finite.tail(rolling_span) if rolling_span is not None else finite
    n = len(selected)
    if n == 0:
        return estimate

    if ewma_span is None:
        weights = np.full(n, 1.0 / n)
        estimate.effective_n = float(n)
    else:
        # Use the HAC routine's decay so descriptive and inferential weights agree.
        decay = 1.0 - 2.0 / (ewma_span + 1.0)
        if decay == 0.0:
            # At the first float above one, retain the older weight for the sample std.
            decay = (ewma_span - 1.0) / (ewma_span + 1.0)
        ages = np.arange(n - 1, -1, -1)
        objective = np.power(decay, ages)
        estimate.effective_n = float(objective.sum() ** 2 / np.dot(objective, objective))
        weights = objective / objective.sum()

    x = selected.to_numpy()
    estimate.weights = pd.Series(weights, index=selected.index)
    estimate.effective_lags = min(hac_lags, n - 1)
    estimate.mean = float(weights @ x)
    estimate.hit_rate = float(weights @ (x > 0))
    if n == 1:
        return estimate
    if np.ptp(x) <= 8.0 * np.finfo(float).eps:
        estimate.std = 0.0
        estimate.status = ICInferenceStatus.ZERO_DISPERSION
        return estimate

    # This equals 1 - sum(w**2), including when the latest weight rounds to one.
    correction = 2.0 * np.dot(weights[1:], np.cumsum(weights[:-1]))
    estimate.std = float(np.sqrt((weights @ (x - estimate.mean) ** 2) / correction))
    if estimate.std == 0.0:
        estimate.status = ICInferenceStatus.ZERO_DISPERSION
        return estimate
    estimate.ic_ir = estimate.mean / estimate.std

    # Finite geometric histories have effective count strictly below their span.
    if (estimate.effective_n < warmup_periods or estimate.effective_n <= 1.0
            or (ewma_span is not None and ewma_span <= warmup_periods)):
        return estimate

    fit = estimate_hac_regression(y=selected, span=ewma_span, hac_lags=estimate.effective_lags,
                                  confidence_level=confidence_level)
    estimate.se = float(fit.hac_se.iat[0, 0])
    estimate.lower = float(fit.confidence_lower.iat[0, 0])
    estimate.upper = float(fit.confidence_upper.iat[0, 0])
    estimate.pvalue = float(fit.pvalues.iat[0, 0])
    estimate.status = ICInferenceStatus.OK
    return estimate


def _horizon_span(ewma_span: float, horizon: object) -> float:
    """Span at horizon h whose decay per window equals h steps of ewma_span at horizon 1."""
    try:
        steps = float(horizon)
    except (TypeError, ValueError):
        steps = np.nan
    if (isinstance(horizon, (bool, np.bool_)) or not np.isfinite(steps) or steps < 1.0
            or steps != np.floor(steps)):
        raise ValueError(f'scale_ewma_span_by_horizon requires positive integer horizons, '
                         f'got {horizon}')
    if steps == 1.0:
        return float(ewma_span)
    power = ((ewma_span - 1.0) / (ewma_span + 1.0)) ** int(steps)
    return (1.0 + power) / (1.0 - power)


def compute_signal_ic_summary(
        dated_ic: pd.DataFrame,
        *,
        group_by: Sequence[str] = (),
        as_of: Optional[pd.Timestamp] = None,
        ewma_span: Optional[float] = None,
        rolling_span: Optional[int] = None,
        warmup_periods: int = 12,
        hac_lags: int = 3,
        confidence_level: float = 0.95,
        extra_values: Sequence[str] = (),  # further dated columns to summarise
        scale_ewma_span_by_horizon: bool = False,  # ewma_span is stated at horizon 1
) -> SignalICReport:
    """Summarize realised ICs and paired IC differences at one endpoint.

    Both spans omitted gives equal weighting over all valid dates. A rolling window
    requires its full number of valid dates before any estimates are available.
    EWMA decays once per valid observation at the group's horizon. The IC and its
    paired difference each have their own finite observations and normalized weights.
    With scale_ewma_span_by_horizon, ewma_span is the span at horizon 1 and a group at
    horizon h uses ``(1 + d**h) / (1 - d**h)`` with ``d = (ewma_span - 1) / (ewma_span + 1)``,
    one calendar decay when consecutive observations of a group are h steps apart. The
    warm-up rule is unchanged, so a converted span at or below a positive warm-up yields no
    interval.

    Args:
        dated_ic: Required columns are horizon, sample, signal, target, realisation_date
            and ic. Optional ic_minus_reference contains the difference of the two ICs
            on the same assets and date. Optional n_assets supplies cross-sectional breadth.
            Optional method and reference_target must each be constant within a group.
        group_by: Additional identifier columns, such as fund, to summarize independently.
        as_of: Inclusive cutoff on realisation_date. Defaults to the latest supplied date.
        ewma_span: Finite span greater than one, in valid observations.
        rolling_span: Number of recent valid observations to weight equally, at least two.
            Supply at most one of rolling_span and ewma_span.
        warmup_periods: Minimum Kish effective observations for a HAC interval. Zero
            disables this threshold. Inference requires at least two observations,
            numerically distinct effective count above one, and nonconstant values.
            EWMA spans at or below a positive threshold cannot qualify in finite time.
        hac_lags: Nonnegative Bartlett lag count, capped at the selected count minus one.
        confidence_level: Two-sided pointwise confidence level strictly between zero and one.
        extra_values: Further numeric dated columns, such as slope or quantile_spread, each
            summarised like the IC on its own finite dates, with the same cutoff, weighting,
            span, warm-up, lags and level. The dated output gains no weight column for them.
        scale_ewma_span_by_horizon: State ewma_span at horizon 1 and convert it at each
            group's horizon, which must be a positive integer. Requires ewma_span.

    Returns:
        Dated rows with weight and paired_weight and a summary with estimates in the
        observed horizon's units. mean_n_assets averages recorded breadth over selected
        IC dates. Each series reports its own HAC status, standard error and interval.
        ic_pvalue and difference_pvalue are two-sided normal-reference p-values against a
        zero mean from the same HAC fits. They do not depend on confidence_level, are
        missing whenever the standard error is, and carry no family adjustment. The
        ewma_span column reports the span applied to the row. Each extra value appends
        mean_{name}, {name}_hac_se, {name}_lower, {name}_upper, {name}_pvalue and
        {name}_inference after the other columns. The signal portfolio return and its timing
        and selection legs also report their selected-date and effective-date counts.
        For dated input from compute_matched_signal_ic,
        ic_panel_id identifies the realised source windows in each summary and dated slice.

    Raises:
        ValueError: For invalid settings, ambiguous columns, dates, metadata or groups,
            extra values that are absent, repeated, keys or IC fields, and nonpositive or
            noninteger horizons under scale_ewma_span_by_horizon.
        TypeError: For unsupported input types or noninteger HAC lags.
    """
    if not isinstance(dated_ic, pd.DataFrame):
        raise TypeError('dated_ic must be a DataFrame')
    if ewma_span is not None and rolling_span is not None:
        raise ValueError('supply only one of ewma_span and rolling_span')
    if rolling_span is not None and (
            isinstance(rolling_span, (bool, np.bool_))
            or not isinstance(rolling_span, (int, np.integer)) or rolling_span < 2):
        raise ValueError('rolling_span must be an integer of at least two')
    if (isinstance(warmup_periods, (bool, np.bool_))
            or not isinstance(warmup_periods, (int, np.integer)) or warmup_periods < 0):
        raise ValueError('warmup_periods must be a nonnegative integer')
    ewma_span = _validate_hac_settings(ewma_span, hac_lags, confidence_level)
    if scale_ewma_span_by_horizon and ewma_span is None:
        raise ValueError('scale_ewma_span_by_horizon requires ewma_span')

    if isinstance(group_by, str) or isinstance(extra_values, str):
        raise ValueError('group_by and extra_values must be sequences of column names')
    extra_values = tuple(extra_values)
    keys = [*group_by, *_GROUP_KEYS]
    metadata = [name for name in ('method', 'reference_target', 'ic_scope_id') if name in dated_ic]
    reserved = {'weight', 'paired_weight', 'ic', 'ic_minus_reference', 'n_assets',
                'ic_panel_id', 'ic_window_id', 'realisation_date', *_SUMMARY_FIELDS}
    payoff_counts = [f'{name}_{field}' for name in extra_values if name in _PAYOFF_COLUMNS
                     for field in ('n_selected', 'effective_n')]
    reserved.update(payoff_counts)
    if (len(set(keys)) != len(keys) or reserved.intersection(keys)
            or not dated_ic.columns.is_unique):
        raise ValueError('expected distinct input columns and distinct group identifiers')
    if (len(set(extra_values)) != len(extra_values)
            or {*reserved, *keys, *metadata, 'formation_date'}.intersection(extra_values)):
        raise ValueError('extra_values must name distinct dated columns other than the group '
                         f'keys and the IC fields, got {list(extra_values)}')
    missing = {*keys, 'realisation_date', 'ic', *extra_values}.difference(dated_ic.columns)
    if missing:
        raise ValueError(f'missing required dated IC columns: {sorted(missing)}')

    dated = dated_ic.copy()
    dated['realisation_date'] = pd.to_datetime(dated['realisation_date'], errors='raise')
    dated, cutoff = _realised_history(dated, as_of)
    dated = dated.sort_values('realisation_date', kind='stable')
    dated = dated.reset_index(drop=True)
    if 'formation_date' in dated:
        dated['formation_date'] = pd.to_datetime(dated['formation_date'], errors='raise')
    if dated.duplicated([*keys, 'realisation_date']).any():
        raise ValueError('duplicate realisation_date within a dated IC group')
    for name in ('ic', 'ic_minus_reference', 'n_assets', *extra_values):
        if name in dated:
            values = pd.to_numeric(dated[name], errors='raise')
            if np.iscomplexobj(values):
                raise ValueError(f'{name} must contain real numbers')
            dated[name] = values.to_numpy(dtype=float, na_value=np.nan)
    dated['weight'] = np.nan
    dated['paired_weight'] = np.nan
    has_window_ids = 'ic_window_id' in dated
    if has_window_ids:
        if 'ic_scope_id' not in dated or dated[['ic_window_id', 'ic_scope_id']].isna().any().any():
            raise ValueError('incomplete dated panel identity; recompute from the observations')
        dated['ic_panel_id'] = pd.Series(index=dated.index, dtype='string')
    weighting = 'equal'
    if rolling_span is not None:
        weighting = 'rolling'
    elif ewma_span is not None:
        weighting = 'ewma'

    records = []
    for group_key, group in dated.groupby(keys, sort=False, observed=True, dropna=False):
        row = dict(zip(keys, group_key))
        if has_window_ids:
            row['ic_panel_id'] = _history_id(group['ic_window_id'])
            dated.loc[group.index, 'ic_panel_id'] = row['ic_panel_id']
        for name in metadata:
            if group[name].nunique(dropna=False) != 1:
                raise ValueError(f'{name} must be constant within group {group_key}')
            row[name] = group[name].iloc[0]
        span = ewma_span
        if scale_ewma_span_by_horizon:
            span = _horizon_span(ewma_span, row['horizon'])
        ic = _estimate_series(group['ic'], span, rolling_span, warmup_periods,
                              hac_lags, confidence_level)
        differences = group.get('ic_minus_reference', pd.Series(dtype=float))
        paired = _estimate_series(differences, span, rolling_span, warmup_periods,
                                  hac_lags, confidence_level)
        dated.loc[ic.weights.index, 'weight'] = ic.weights
        dated.loc[paired.weights.index, 'paired_weight'] = paired.weights
        breadth = np.nan
        if 'n_assets' in group:
            counts = group.loc[ic.weights.index, 'n_assets']
            breadth = counts.loc[np.isfinite(counts)].mean()

        row.update(n_windows=len(group), n_valid=ic.n_valid, n_selected=len(ic.weights),
                   effective_n=ic.effective_n, n_paired_valid=paired.n_valid,
                   n_paired_selected=len(paired.weights), paired_effective_n=paired.effective_n,
                   mean_n_assets=breadth, mean_ic=ic.mean, std_ic=ic.std, ic_ir=ic.ic_ir,
                   hit_rate=ic.hit_rate, ic_hac_se=ic.se, ic_lower=ic.lower, ic_upper=ic.upper,
                   ic_pvalue=ic.pvalue, inference=ic.status.value,
                   effective_hac_lags=ic.effective_lags,
                   mean_ic_minus_reference=paired.mean, difference_hac_se=paired.se,
                   difference_lower=paired.lower, difference_upper=paired.upper,
                   difference_pvalue=paired.pvalue, paired_inference=paired.status.value,
                   paired_effective_hac_lags=paired.effective_lags,
                   as_of=cutoff, weighting=weighting, ewma_span=span,
                   rolling_span=rolling_span, warmup_periods=warmup_periods,
                   hac_lags=hac_lags, confidence_level=confidence_level)
        for name in extra_values:
            extra = _estimate_series(group[name], span, rolling_span, warmup_periods,
                                     hac_lags, confidence_level)
            row.update({f'mean_{name}': extra.mean, f'{name}_hac_se': extra.se,
                        f'{name}_lower': extra.lower, f'{name}_upper': extra.upper,
                        f'{name}_pvalue': extra.pvalue, f'{name}_inference': extra.status.value})
            if name in _PAYOFF_COLUMNS:
                row[f'{name}_n_selected'] = len(extra.weights)
                row[f'{name}_effective_n'] = extra.effective_n
        records.append(row)

    columns = keys + list(_SUMMARY_FIELDS) + [name for name in metadata if name not in keys]
    if has_window_ids:
        columns.append('ic_panel_id')
    columns += [field.format(name) for name in extra_values for field in _EXTRA_FIELDS]
    columns += payoff_counts
    return SignalICReport(dated=dated, summary=pd.DataFrame.from_records(records, columns=columns))
