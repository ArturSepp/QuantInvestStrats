"""Matched time-series Pearson IC and standardized-score beta by calendar-block bootstrap.

Full-history centring can give different null levels for different score constructions.
In the seeded zero-skill oracle (250 panels, 999 draws), the one-sided 5% IC/beta
rejection percentages were 9.6/10.8 for exogenous versus exogenous, 0.4/0.4 for
12- versus 6-month momentum, and 60.0/62.4 for exogenous versus 12-month momentum
on raw returns. On demeaned returns the latter comparison gave 57.2/58.4 at one
month, 54.0/55.2 at three months and 41.2/41.2 at one month on a balanced panel.
Use the dated signal portfolio return from formation-standardised scores to test incremental
predictability.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from numba import njit, prange


DEFAULT_DRAWS = 99_999
SEED = 20261204


def validate_draws(draws):
    if draws is None:
        return DEFAULT_DRAWS
    if isinstance(draws, bool) or not isinstance(draws, Integral) or draws < 1:
        raise ValueError("bootstrap_draws must be a positive integer")
    return int(draws)


@njit
def _block_moments(pairs, blocks, phases, block_count, lag):
    """Sufficient statistics by shared date block, instrument and original starting offset."""
    moments = np.zeros((block_count, pairs.shape[1], lag, 9))
    for i in range(len(pairs)):
        for j in range(pairs.shape[1]):
            prod, mom, target = pairs[i, j]
            if np.isfinite(prod):
                row = moments[blocks[i], j, phases[i]]
                row[0] += 1
                row[1] += prod
                row[2] += mom
                row[3] += target
                row[4] += prod * prod
                row[5] += mom * mom
                row[6] += target * target
                row[7] += prod * target
                row[8] += mom * target
    return moments


@njit(parallel=True)
def _asset_fits(weighted, target_sd, min_dates=2, observed=False):
    """Refit each offset using its own weighted score scale in this draw."""
    draws, assets, lag, _ = weighted.shape
    change = np.full((draws, assets, 2), np.nan)
    components = np.full((assets if observed else 0, 2, 2), np.nan)
    for position in prange(draws * assets):
        i, j = position // assets, position % assets
        prod_ic, mom_ic = np.empty(lag), np.empty(lag)
        prod_beta, mom_beta = np.empty(lag), np.empty(lag)
        ic_defined = True
        for phase in range(lag):
            n, p, m, y, pp, mm, yy, py, my = weighted[i, j, phase]
            if n < min_dates:
                break
            vp, vm, vy = pp - p * p / n, mm - m * m / n, yy - y * y / n
            if vp <= 1e-13 * max(1., pp) or vm <= 1e-13 * max(1., mm):
                break
            cov_p, cov_m = py - p * y / n, my - m * y / n
            if vy > 1e-13 * max(1., yy):
                prod_ic[phase] = cov_p / np.sqrt(vp * vy)
                mom_ic[phase] = cov_m / np.sqrt(vm * vy)
            else:
                ic_defined = False
            # Covariance divided by score SD, restored to the original target units.
            prod_beta[phase] = cov_p / np.sqrt(n * vp) * target_sd[j]
            mom_beta[phase] = cov_m / np.sqrt(n * vm) * target_sd[j]
        else:
            if ic_defined:
                a, b = np.median(prod_ic), np.median(mom_ic)
                change[i, j, 0] = a - b
                if observed:
                    components[j, 0, 0], components[j, 0, 1] = a, b
            bp, bm = np.median(prod_beta), np.median(mom_beta)
            difference = bp - bm
            change[i, j, 1] = 0. if abs(difference) <= 1e-13 * abs(bm) else difference
            if observed:
                components[j, 1, 0], components[j, 1, 1] = bp, bm
    return change, components


def _resample(moments, horizon, draws, populations, target_sd, seed):
    blocks, assets, phases, stats = moments.shape
    flat = moments.reshape(blocks, -1)
    # Limit the temporary weighted-moment array to approximately 32 MB per batch.
    batch = max(1, min(128, 4_000_000 // flat.shape[1]))
    rng = np.random.default_rng(np.random.SeedSequence([seed, horizon, 0]))
    probability = np.full(blocks, 1.0 / blocks)
    samples = np.full((draws, len(populations)), np.nan)
    for first in range(0, draws, batch):
        count = min(batch, draws - first)
        weights = rng.multinomial(blocks, probability, size=count).astype(float)
        weighted = (weights @ flat).reshape(count, assets, phases, stats)
        change, _ = _asset_fits(weighted, target_sd)
        for column, (metric, mask) in enumerate(populations):
            if mask.any():
                samples[first:first + count, column] = np.median(change[:, mask, metric], axis=1)
    return samples


def _bootstrap_interval(sample, effect, finite, metric):
    if metric == "ic":
        upper = np.quantile(np.where(finite, sample, 2.), .975)
        lower = np.quantile(np.where(finite, sample, -2.), .025)
        return np.clip(2 * effect - np.array([upper, lower]), -2., 2.)
    # Beta has no fixed bounds. Rank undefined draws in the worst tail for each endpoint.
    # If either tail quantile touches an unknown value, report the unbounded interval.
    if (~finite).sum() > np.floor(.025 * (len(sample) - 1)):
        return -np.inf, np.inf
    upper = np.quantile(np.where(finite, sample, np.nanmax(sample)), .975)
    lower = np.quantile(np.where(finite, sample, np.nanmin(sample)), .025)
    return 2 * effect - upper, 2 * effect - lower


METRICS = ("ic", "beta_per_signal_sd")


def _matched_panel(panel, dates, candidate, reference, target, group_column, groups):
    """Build Total instrument histories and refit movers on their formation-group dates."""
    if panel[["realisation_date", "asset"]].isna().any().any():
        raise ValueError("missing realisation date or asset")
    if panel.duplicated(["realisation_date", "asset"]).any():
        raise ValueError("expected one observation per asset and realisation date at this horizon")
    if not (panel.formation_date < panel.realisation_date).all():
        raise ValueError("formation must precede realisation")
    time = dates.get_indexer(panel.realisation_date)
    if (time < 0).any():
        raise ValueError("all realisations must belong to the supplied calendar")
    if not panel.eligible.isin([True, False]).all():
        raise ValueError("eligible must contain boolean flags")
    classification = panel[group_column]
    if classification.isna().any() or classification.isin(["Total"]).any():
        raise ValueError("supply explicit formation groups distinct from Total")
    if (len(set(groups)) != len(groups) or "Total" in groups
            or not classification.isin(groups).all()):
        raise ValueError("group order must cover the unique formation groups and exclude Total")
    tickers = pd.Index(panel.asset.unique())
    instrument = tickers.get_indexer(panel.asset)
    unique = panel[["asset", group_column]].drop_duplicates()
    moving = unique.asset.duplicated(keep=False)
    extra = pd.MultiIndex.from_frame(unique.loc[moving])
    count = len(tickers) + len(extra)
    raw = np.full((len(dates), count, 3), np.nan)
    values = panel[[candidate, reference, target]].to_numpy(dtype=float, na_value=np.nan)
    valid = panel.eligible.to_numpy(dtype=bool) & np.isfinite(values).all(axis=1)
    raw[time[valid], instrument[valid]] = values[valid]
    if len(extra):
        extra_slot = extra.get_indexer(pd.MultiIndex.from_frame(panel[["asset", group_column]]))
        selected = valid & (extra_slot >= 0)
        raw[time[selected], len(tickers) + extra_slot[selected]] = values[selected]
    total = np.arange(count) < len(tickers)
    static = unique.loc[~moving].set_index("asset")[group_column].reindex(tickers)
    membership = [total]
    for group in groups:
        membership.append(np.r_[static.eq(group).fillna(False).to_numpy(dtype=bool),
                                extra.get_level_values(1) == group])
    return raw, membership


def compute_paired_lag_tests(panel, *, candidate, reference, target, group_column, dates,
                             horizon, label=None, offsets=1, min_dates=12, min_block_rows=6,
                             draws=9999, seed=SEED, groups=None):
    """Compare two forecasts across time in each asset, then take paired medians across assets.

    Args:
        panel: One horizon. Columns include asset, formation_date, realisation_date, eligible,
            the two formation scores, the outcome and the formation group. Missing rows are valid.
        candidate: First score in the directional comparison.
        reference: Second score, measured on the identical observations.
        target: Forward outcome in its original units. Beta uses an intercept and the score's
            population SD in each asset/offset, re-estimated on each draw.
        group_column: Classification known at formation. A moving asset is refit on each
            group's eligible dates and contributes only once to Total.
        dates: Complete ordered realisation grid, including dates with no matched pairs.
        horizon: Positive holding length in grid rows. Sets the block floor of twice the horizon.
        label: Display label for this horizon. Defaults to horizon.
        offsets: One for already non-overlapping observations, or the holding length for all
            staggered schedules. Offset zero starts on the first supplied grid date.
        min_dates: Required original matched pairs in every offset.
        min_block_rows: Lower bound for block length on this caller's calendar.
        draws: Shared multinomial calendar-block replicates per horizon.
        seed: Reproducible random seed, combined with the holding length.
        groups: Optional complete ordered group list, including groups with no usable pairs.

    Returns:
        One row per group and metric, including the two marginal medians, paired effect,
        pointwise two-sided 95% basic interval and one-sided improvement p-value.
    """
    for value, least in ((horizon, 1), (min_dates, 2), (min_block_rows, 1), (offsets, 1),
                         (seed, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
            raise ValueError("invalid calendar, count or seed")
    draws = validate_draws(draws)
    if candidate == reference or offsets not in (1, horizon):
        raise ValueError("supply distinct score columns and either one or all starting offsets")
    dates = pd.DatetimeIndex(dates)
    if dates.empty or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("expected a nonempty increasing calendar of unique dates")
    windows = panel[["formation_date", "realisation_date"]].drop_duplicates()
    if windows.realisation_date.duplicated().any():
        raise ValueError("each realisation must have one common formation date")
    windows = windows.sort_values("realisation_date")
    phase_at_end = dates.get_indexer(windows.realisation_date) % offsets
    previous = windows.groupby(phase_at_end).realisation_date.shift()
    if windows.formation_date.lt(previous).any():
        raise ValueError("expected non-overlapping windows within each starting offset")
    groups = list(panel[group_column].unique() if groups is None else groups)
    pairs, memberships = _matched_panel(panel, dates, candidate, reference, target,
                                       group_column, groups)
    phase = np.arange(len(dates)) % offsets
    k = len(dates) // max(min_block_rows, 2 * horizon)
    blocks = np.arange(len(dates)) * max(1, k) // len(dates)
    lengths = np.bincount(blocks)
    # Drop unqualified histories before allocating the expensive block/offset array.
    keep = np.ones(pairs.shape[1], dtype=bool)
    for i in range(offsets):
        keep &= np.isfinite(pairs[i::offsets, :, 0]).sum(axis=0) >= min_dates
    pairs = np.ascontiguousarray(pairs[:, keep, :])
    memberships = [mask[keep] for mask in memberships]
    samples = None
    # Empty populations retain their planned place in the Holm family.
    observed = np.full((keep.sum(), 2), np.nan)
    components = np.full((keep.sum(), 2, 2), np.nan)
    if keep.any():
        scales = np.nanstd(pairs, axis=0)
        pairs = (pairs - np.nanmean(pairs, axis=0)) / np.where(scales > 0., scales, 1.)
        for i in range(offsets):
            y = pairs[i::offsets, :, 2]
            flat = np.nanmax(y, axis=0) == np.nanmin(y, axis=0)
            if flat.any():
                y[:, flat] = np.where(np.isfinite(y[:, flat]), 0., np.nan)
        moments = _block_moments(pairs, blocks, phase, max(1, k), offsets)
        changes, components = _asset_fits(moments.sum(axis=0, keepdims=True), scales[:, 2],
                                           min_dates, observed=True)
        observed = changes[0]
    populations = [(j, mask & np.isfinite(observed[:, j])) for mask in memberships
                   for j in range(len(METRICS))]
    if k >= 2 and any(mask.any() for _, mask in populations):
        samples = _resample(moments, horizon, draws, populations, scales[:, 2], seed)

    rows = []
    group_names = ["Total", *groups]
    for col, (j, mask) in enumerate(populations):
        count = int(mask.sum())
        effect = np.median(observed[mask, j]) if count else np.nan
        a, b = np.median(components[mask, j], axis=0) if count else (np.nan, np.nan)
        row = dict(lag=horizon if label is None else label, lag_rows=horizon,
                   group=group_names[col // 2], metric=METRICS[j], n_assets=count,
                   candidate_median=a, reference_median=b, effect=effect, time_blocks=k,
                   min_block_rows=lengths.min() if k else np.nan,
                   max_block_rows=lengths.max() if k else np.nan, draws=0, undefined_draws=0,
                   ci95_low=np.nan, ci95_high=np.nan, p_one_sided=np.nan,
                   status="no_qualifying_assets" if not count else "fewer_than_two_blocks")
        if count and samples is not None:
            values = samples[:, col]
            finite = np.isfinite(values)
            missing = int((~finite).sum())
            exceed = missing + np.count_nonzero(values[finite] - effect >= effect)
            lo, hi = _bootstrap_interval(values, effect, finite, METRICS[j])
            row.update(status="ok" if finite.any() else "all_draws_undefined", draws=draws,
                       undefined_draws=missing, ci95_low=lo, ci95_high=hi,
                       p_one_sided=(1 + exceed) / (1 + draws))
        rows.append(row)
    return pd.DataFrame(rows)


def adjust_paired_tests(tables):
    """Control the full planned family, retaining untestable cells in its size."""
    from qis.perfstats.multiple_testing import adjust_pvalues

    result = pd.concat(tables, ignore_index=True).set_index(["group", "lag"])
    p = result.p_one_sided
    family = p.fillna(1.)
    result["p_holm_family"] = adjust_pvalues(family, "all_groups_and_lags").pvalue_adjusted.where(
        p.notna()
    )
    conjunctions = []
    for group, part in result.groupby(level="group", sort=False):
        raw = part.p_one_sided
        corrected = adjust_pvalues(raw.fillna(1.), "lags_in_group").pvalue_adjusted
        result.loc[part.index, "p_holm_in_group"] = corrected.where(raw.notna()).to_numpy()
        all_lags = raw.max() if raw.notna().all() else np.nan
        conjunctions.append(dict(group=group, n_lags=len(raw), n_tested=int(raw.notna().sum()),
                                 positive_lags=int(part.effect.gt(0).sum()), p_all_lags=all_lags))
    joint = pd.DataFrame(conjunctions).set_index("group")
    joint["p_all_lags_holm"] = adjust_pvalues(
        joint.p_all_lags.fillna(1.), "all_lag_claims_by_group"
    ).pvalue_adjusted.where(joint.p_all_lags.notna())
    return result.reset_index(), joint.reset_index()


@dataclass
class PairedSignalReport:
    """Point estimates and calendar-block inference for one named forecast comparison."""

    tests: pd.DataFrame
    all_lags: pd.DataFrame


def compute_paired_signal_report(panel, *, candidate, reference, targets, group_column,
                                 dates, min_dates=12, min_block_rows=6, draws=9999, seed=SEED,
                                 groups=None):
    """Test preformed non-overlapping decision windows on common coverage across targets.

    Each target and metric defines one Holm family across all reported groups and horizons.
    Dates are the complete base decision grid. Input horizon values count base decisions.
    For older single-offset archives without that grid, pass None to use each horizon's
    ordered completed windows, converting the block floor to that horizon's window units.
    """
    primary, _ = compute_paired_history_sensitivity(
        panel, candidate=candidate, reference=reference, targets=targets, group_column=group_column,
        dates=dates, min_dates=min_dates, cutoffs=(min_dates,), min_block_rows=min_block_rows,
        draws=draws, seed=seed, groups=groups,
    )
    return primary


DEFAULT_HISTORY_CUTOFFS = (12, 24, 36, 50)
HISTORY_FILES = {"ic": "paired_ic_history_sensitivity.csv",
                 "beta_per_signal_sd": "paired_beta_history_sensitivity.csv"}


def _history_cutoffs(values):
    values = tuple(values)
    if not values or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 2
                         for v in values):
        raise ValueError("history cutoffs must be integers of at least two matched dates")
    return tuple(sorted(set(values)))


def compute_paired_lag_history_tests(panel, *, min_dates=12, cutoffs=DEFAULT_HISTORY_CUTOFFS,
                                     **lag_options):
    """Fit one lag at each distinct requested or primary cutoff using identical block draws.

    Accepts the calendar, offsets, and forecast options of compute_paired_lag_tests. Callers
    streaming large panels can discard the observations after retaining these small tables.
    """
    requested = _history_cutoffs(cutoffs)
    return {n: compute_paired_lag_tests(panel, min_dates=n, **lag_options)
            for n in _history_cutoffs((*requested, min_dates))}


def assemble_paired_history_sensitivity(lag_tables, *, candidate, reference, min_dates, cutoffs,
                                        draws, seed, min_block_rows, calendar, staggered=False):
    """Adjust complete lag/group families separately for each metric, target and cutoff.

    lag_tables maps each target to its ordered list of compute_paired_lag_history_tests
    results. Return the primary PairedSignalReport and the requested cutoff rows. A primary
    cutoff outside the requested grid is available only in the primary report.
    """
    requested = _history_cutoffs(cutoffs)
    history = []
    for n in _history_cutoffs((*requested, min_dates)):
        tests, conjunctions = [], []
        for target, lags in lag_tables.items():
            combined = pd.concat([lag[n] for lag in lags], ignore_index=True)
            for metric, sub in combined.groupby("metric", sort=False):
                cells, joint = adjust_paired_tests([sub])
                identity = dict(candidate=candidate, reference=reference, target=target,
                                metric=metric, requested_draws=draws, seed=seed,
                                block_floor=min_block_rows, min_dates=n,
                                offsets="all starting offsets" if staggered else 1,
                                calendar=calendar)
                cells = cells.assign(**identity)
                if staggered:
                    cells["offsets"] = cells.lag_rows
                tests.append(cells)
                if n == min_dates:
                    conjunctions.append(joint.assign(**identity))
        cells = pd.concat(tests, ignore_index=True)
        if n == min_dates:
            primary = PairedSignalReport(cells, pd.concat(conjunctions, ignore_index=True))
        if n in requested:
            history.append(cells)
    return primary, pd.concat(history, ignore_index=True)


def compute_paired_history_sensitivity(panel, *, candidate, reference, targets, group_column,
                                       dates, min_dates=12, cutoffs=DEFAULT_HISTORY_CUTOFFS,
                                       min_block_rows=6, draws=9999, seed=SEED, groups=None):
    """Compare minimum histories for paired Pearson IC and beta per signal SD.

    Uses the preformed decision windows, common target coverage and calendar conventions of
    compute_paired_signal_report. Counts refer to original matched observations per asset.

    Args:
        panel: Decision windows with asset, formation and realisation dates, horizon,
            eligibility, group, both scores and the requested forward outcomes.
        candidate: Column containing the first score in the paired difference.
        reference: Comparison score column fitted on the same observations as the candidate.
        targets: Forward outcome columns. All targets share the same eligibility mask.
        group_column: Column containing the asset classification known at formation.
        dates: Ordered base decision grid, or None to use each horizon's completed windows.
        min_dates: Minimum matched dates per asset for the primary report.
        cutoffs: Minimum histories for the sensitivity table, by default 12, 24, 36 and 50.
        min_block_rows: Lower bound on bootstrap block length in base decision rows.
        draws: Number of shared calendar-block bootstrap draws per horizon.
        seed: Random seed for reproducible paired draws.
        groups: Optional ordered group labels. Defaults to the observed groups.

    Returns:
        A pair containing the primary PairedSignalReport and the sensitivity DataFrame.
        The table reports paired IC and beta differences for each cutoff, target, group
        and horizon, with pointwise intervals and Holm adjustments within each cutoff,
        target and metric.
    """
    targets = list(targets)
    cutoffs = _history_cutoffs(cutoffs)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("supply unique target columns")
    if panel.empty:
        raise ValueError("supply at least one horizon of decision windows")
    panel = panel.assign(eligible=panel.eligible & np.isfinite(panel[targets]).all(axis=1))
    groups = list(panel[group_column].unique() if groups is None else groups)
    tables = {target: [] for target in targets}
    for horizon, block in panel.groupby("horizon", sort=True):
        window_grid = dates is None
        calendar = (pd.DatetimeIndex(block.realisation_date.unique()).sort_values()
                    if window_grid else dates)
        floor = max(1, int(np.ceil(min_block_rows / horizon))) if window_grid else min_block_rows
        for target in targets:
            tables[target].append(compute_paired_lag_history_tests(
                block, candidate=candidate, reference=reference, target=target, groups=groups,
                group_column=group_column, dates=calendar, horizon=1 if window_grid else horizon,
                label=horizon, min_dates=min_dates, cutoffs=cutoffs, min_block_rows=floor,
                draws=draws, seed=seed,
            ))
    return assemble_paired_history_sensitivity(
        tables, candidate=candidate, reference=reference, min_dates=min_dates, cutoffs=cutoffs,
        draws=draws, seed=seed, min_block_rows=min_block_rows,
        calendar="completed horizon windows" if dates is None else "decisions",
    )
