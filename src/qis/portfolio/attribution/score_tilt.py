"""Attribute gross model-layer alpha to a formation-time score and its unexplained terms."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qis.perfstats.signal_ic import compute_matched_signal_ic
from qis.portfolio.attribution.model_layer import ALPHA_CONFIDENCE_LEVEL, ALPHA_HAC_LAGS
from qis.utils.annualisation import get_annualization_factor
from qis.utils.regression import estimate_ols_alpha_beta_hac


@dataclass(frozen=True)
class ScoreTiltAttribution:
    """Common-sample score-tilt results.

    Attributes:
        dated_terms: Realisation dates by (layer, term), in periodic return units.
        summary: (Layer, term) rows with annual alpha and HAC bounds, and unannualised beta.
            The Layer row regresses the actual log NAV return, or the paired difference.
        window_statistics: Formation date, breadth, IC, slope, scored weights and tilts.
        memo: Equal-date means and counts of retained and excluded windows.
        excluded_windows: Formation date, scored breadth and fit status of each excluded date.
    """

    dated_terms: pd.DataFrame
    summary: pd.DataFrame
    window_statistics: pd.DataFrame
    memo: pd.Series
    excluded_windows: pd.DataFrame

    @property
    def window_diagnostics(self) -> pd.DataFrame:
        """Return monthly or other native-frequency fits and gross active score contributions.

        The index is the realisation date. Excluded windows retain their formation date,
        matched asset count and exclusion reason, with undefined fits and contributions.
        Slopes and contributions use arithmetic returns in decimal units.
        """
        fits = self.window_statistics.assign(
            status='Fitted',
            active_tilt=self.window_statistics['full_tilt'] - self.window_statistics['risk_tilt'],
            score_contribution=self.dated_terms[('Signals in the model', 'Score tilt')],
        )
        if self.excluded_windows.empty:
            return fits
        return pd.concat([fits, self.excluded_windows]).sort_index()


def compute_score_tilt_attribution(
        observations: pd.DataFrame, risk_weights: pd.DataFrame, full_weights: pd.DataFrame,
        benchmark_nav: pd.Series, risk_layer_nav: pd.Series, full_model_nav: pd.Series,
        *, freq: str = 'ME', min_obs_per_date: int = 5, hac_lags: int = ALPHA_HAC_LAGS,
        confidence_level: float = ALPHA_CONFIDENCE_LEVEL,
) -> ScoreTiltAttribution:
    """Split model-layer alpha using the cross-sectional slope and actual opening weights.

    Args:
        observations: One row per formation_date, realisation_date and asset, with numeric
            score, arithmetic return (column `return`), and formation eligibility (`eligible`).
            Supply disjoint windows at the stated frequency, including unscored holdings.
        risk_weights: Risk layer realised opening weights, formation dates by asset. An absent
            asset column denotes a zero position. Supplied weights must be finite.
        full_weights: Full-model realised opening weights on the same basis.
        benchmark_nav: Gross static benchmark NAV with a level at each window boundary.
        risk_layer_nav: Gross risk-layer NAV on the same boundaries.
        full_model_nav: Gross full-model NAV on the same boundaries.
        freq: Attribution frequency used for linear annualisation of the intercept.
        min_obs_per_date: Minimum number of scored names for the shared Pearson fit.
        hac_lags: Bartlett lags for each intercept and its interval.
        confidence_level: Two-sided confidence level for each annualised alpha.

    Returns:
        Dated contributions, full-sample OLS/HAC estimates, coverage and exclusions.
        Insufficient breadth or a constant score excludes the window from every fit.
        A flat return cross-section has slope zero and an undefined Pearson IC.

    Raises:
        ValueError: For ambiguous windows, missing opening weights or held asset returns,
            invalid NAV endpoints, or an insufficient or unidentified benchmark regression.
    """
    panel = observations.loc[:, ['formation_date', 'realisation_date', 'asset',
                                 'eligible', 'score', 'return']].copy()
    for col in ('formation_date', 'realisation_date'):
        panel[col] = pd.to_datetime(panel[col], errors='raise')
    if panel[['formation_date', 'realisation_date', 'asset']].isna().any().any():
        raise ValueError('window dates and asset must be present')
    periods = panel[['formation_date', 'realisation_date']].drop_duplicates().sort_values(
        'formation_date').set_index('formation_date')['realisation_date']
    if (periods.index.has_duplicates or (periods.index >= pd.DatetimeIndex(periods)).any()
            or (periods.to_numpy()[:-1] > periods.index.to_numpy()[1:]).any()):
        raise ValueError('supply one non-overlapping attribution window per formation date')
    for col in ('score', 'return'):
        panel[col] = pd.to_numeric(panel[col], errors='raise').astype(float)
    scored = panel['eligible'].eq(True) & np.isfinite(panel.score) & np.isfinite(panel['return'])
    raw = panel.score.where(scored)
    by_date = raw.groupby(panel.formation_date)
    scale = by_date.transform('std', ddof=0)
    centered = raw - by_date.transform('mean')
    panel['z'] = centered.div(scale.where(scale > 0)).mask(scored & scale.eq(0), 0.0)
    panel['horizon'] = 1
    fits = compute_matched_signal_ic(
        panel, signals=['z'], targets=['return'], reference_target='return', method='pearson',
        slopes=True, min_obs_per_date=min_obs_per_date)
    fits = fits.loc[fits['sample'].eq('common')].set_index('realisation_date').sort_index()
    keep = fits.slope.notna()
    excluded = fits.loc[~keep, ['formation_date', 'n_assets', 'status']].copy()
    windows = fits.loc[keep, ['formation_date', 'n_assets', 'ic', 'slope']].copy()
    if len(windows) < 3:
        raise ValueError('score attribution needs at least three retained windows')
    starts = pd.DatetimeIndex(windows.formation_date)
    ends = windows.index
    y = panel.pivot(index='formation_date', columns='asset', values='return').loc[starts]
    z = panel.pivot(index='formation_date', columns='asset', values='z').loc[starts]
    y.index = z.index = ends
    universe = z.notna()
    mean_return = y.where(universe).mean(axis=1)
    residual = y.sub(mean_return, axis=0) - z.mul(windows.slope, axis=0)

    def nav_ratios(nav):
        if not isinstance(nav.index, pd.DatetimeIndex) or not nav.index.is_unique:
            raise ValueError('NAV requires unique dated levels')
        opening = nav.reindex(starts).to_numpy(dtype=float)
        closing = nav.reindex(ends).to_numpy(dtype=float)
        if not (np.isfinite(opening) & (opening > 0) & np.isfinite(closing) & (closing > 0)).all():
            raise ValueError('NAV levels must be finite and positive at both window boundaries')
        return pd.Series(closing / opening, index=ends)

    bench = nav_ratios(benchmark_nav)
    x = np.log(bench)
    if x.nunique() < 2:
        raise ValueError('score attribution requires varying benchmark returns')
    terms = {}
    layer_returns = {}
    for label, short, weights, nav in [('Risk layer', 'risk', risk_weights, risk_layer_nav),
                                       ('Total', 'full', full_weights, full_model_nav)]:
        if not weights.columns.is_unique or not weights.index.is_unique:
            raise ValueError('opening weights require unique dates and assets')
        opening = weights.reindex(starts).astype(float)
        if not np.isfinite(opening.to_numpy()).all():
            raise ValueError(f'{label}: missing or nonfinite opening weights')
        extra = opening.columns.difference(y.columns)
        if opening[extra].ne(0).any().any():
            raise ValueError(f'{label}: missing observation for a held asset')
        opening = opening.reindex(columns=y.columns, fill_value=0.0)
        opening.index = ends
        if (opening.ne(0) & ~np.isfinite(y)).any().any():
            raise ValueError(f'{label}: missing return for a held asset')
        weighted = opening * y.where(opening.ne(0), 0.0)
        active = weighted.sum(axis=1) - (bench - 1)
        scored_weight = opening.where(universe, 0.0).sum(axis=1)
        tilt = (opening * z).sum(axis=1)
        windows[f'{short}_weight'] = scored_weight
        windows[f'{short}_tilt'] = tilt
        layer_returns[label] = np.log(nav_ratios(nav))
        terms[label] = pd.DataFrame({
            'Score tilt': windows.slope * tilt,
            'Universe': scored_weight * mean_return + weighted.where(~universe, 0.0).sum(axis=1)
                        - (bench - 1),
            'Remainder': (opening * residual).sum(axis=1),
            'Log-return reconciliation': layer_returns[label] - x - active,
        })
    difference = 'Signals in the model'
    terms[difference] = terms['Total'] - terms['Risk layer']
    layer_returns[difference] = layer_returns['Total'] - layer_returns['Risk layer']
    layers = ['Risk layer', difference, 'Total']
    annual = get_annualization_factor(freq=freq)
    rows = []
    for label in layers:
        series = terms[label].assign(Layer=layer_returns[label])
        for name, values in series.items():
            fit = estimate_ols_alpha_beta_hac(x, values, hac_lags, confidence_level)
            lo, hi = fit.alpha_confidence_interval
            rows.append((label, name, annual * fit.alpha, annual * lo, annual * hi, fit.beta))
    summary = pd.DataFrame(rows, columns=['layer', 'term', 'alpha_an', 'alpha_low_an',
                                          'alpha_high_an', 'beta']).set_index(['layer', 'term'])
    memo = windows.drop(columns='formation_date').mean().add_prefix('mean_')
    memo['n_windows'], memo['n_excluded'] = len(windows), len(excluded)
    dated = pd.concat([terms[label] for label in layers], axis=1, keys=layers, sort=False,
                      names=['layer', 'term'])
    return ScoreTiltAttribution(dated, summary, windows, memo, excluded)
