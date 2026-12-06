"""Attribute gross model-layer returns to partial score payoffs on disjoint eligibility sleeves."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from qis.portfolio.attribution.model_layer import ModelLayerAlphaBetaAttribution
from qis.utils.annualisation import get_annualization_factor
from qis.utils.regression import estimate_ols_alpha_beta_hac, fit_ols


LAYERS = ('Risk layer', 'Signals in the model', 'Total')
OTHER_TERMS = ('Sleeve means and outside holdings', 'Within-sleeve residual',
               'Log-return reconciliation')


@dataclass(frozen=True)
class ComponentScoreTilt:
    """Gross score attribution on a common sample.

    Attributes:
        summary: Annual intercept and pointwise HAC bounds, and unannualised benchmark beta.
        contributions: Realisation dates by (layer, term), in periodic return units.
        coverage: Formation dates, score overlaps, eligibility, retained capital and fit status.
        fits: Dated partial slopes, sleeve means, condition number and opening portfolio tilts.
    """

    summary: pd.DataFrame
    contributions: pd.DataFrame
    coverage: pd.DataFrame
    fits: pd.DataFrame

    def signals_alpha_bridge(self, bridge: ModelLayerAlphaBetaAttribution) -> pd.DataFrame:
        """Explain full-minus-risk alpha by mean contribution and benchmark adjustment.

        Args:
            bridge: The benchmark log returns and frequency used for the original fit.

        Returns:
            Annual return contributions and pointwise alpha bounds in decimal units.
            Benchmark beta is unannualised. Only retained regression dates enter the means.
        """
        layer = 'Signals in the model'
        dated = self.contributions[layer]
        benchmark = bridge.periodic_returns.loc[dated.index, 'Benchmark']
        annual = get_annualization_factor(freq=bridge.freq)
        table = self.summary.loc[layer].copy()
        table['Mean contribution'] = annual * dated.mean()
        table['Benchmark adjustment'] = -annual * benchmark.mean() * table['Benchmark beta']
        return table[['Mean contribution', 'Benchmark beta', 'Benchmark adjustment',
                      'Annual alpha', 'CI low', 'CI high']]


def _design_matrix(start, names_by_sleeve, sleeve_scores, panels, columns):
    """Build the cross-section in sleeve order with one intercept per sleeve."""
    if min(map(len, names_by_sleeve.values())) < 5:
        return None, 'Fewer than five names in a sleeve'
    instruments = [asset for names in names_by_sleeve.values() for asset in names]
    design = pd.DataFrame(0., index=instruments, columns=columns)
    for sleeve, names in names_by_sleeve.items():
        design.loc[names, f'{sleeve} sleeve'] = 1.
        for score in sleeve_scores[sleeve]:
            raw = panels[score].loc[start, names]
            scale = raw.std(ddof=0)
            if not np.isfinite(scale) or scale == 0:
                return None, f'Constant {score} score'
            design.loc[names, score] = (raw - raw.mean()) / scale
    if np.linalg.matrix_rank(design) != len(columns):
        return None, 'Collinear component scores'
    return design, 'Fitted'


def compute_component_score_tilt(
    panels: Mapping[str, pd.DataFrame], aggregate: pd.DataFrame, priced: pd.DataFrame,
    returns: pd.DataFrame, sleeves: pd.Series, sleeve_scores: Mapping[str, Sequence[str]],
    risk_weights: pd.DataFrame, full_weights: pd.DataFrame, bridge: ModelLayerAlphaBetaAttribution,
) -> ComponentScoreTilt:
    """Fit within-sleeve cross-sectional payoffs and attribute paired gross layer alpha.

    Args:
        panels: Named formation-date instrument score panels.
        aggregate: Formation score defining the reference universe wherever finite.
        priced: Boolean mask indicating that both return endpoints were observed.
        returns: Subsequent arithmetic instrument returns, indexed by formation date.
            Include valuation returns for held names outside the fit.
        sleeves: Static instrument-to-sleeve labels. Other instruments remain outside the fit.
        sleeve_scores: Applicable score names per sleeve in design order. Each score belongs
            to one sleeve. All its scores and the aggregate must be present for a name to enter.
        risk_weights: Realised risk-layer opening weights, indexed by formation date.
        full_weights: Realised full-model opening weights on the same windows.
        bridge: Common gross NAV and benchmark log returns indexed by realisation date,
            with frequency, Bartlett lag count and confidence level for the time-series fits.

    Returns:
        The dated score, sleeve, residual and log-reconciliation contributions and their
        full-sample regressions. Insufficient breadth, constant scores or deficient rank
        exclude a date from all layers. Fewer than three retained dates or a constant
        benchmark leaves the time-series estimates undefined.
    """
    scores = [score for group in sleeve_scores.values() for score in group]
    intercepts = [f'{sleeve} sleeve' for sleeve in sleeve_scores]
    columns = [*intercepts, *scores]
    if (not scores or any(not group for group in sleeve_scores.values())
            or set(scores) != set(panels)
            or not pd.Index([*columns, *OTHER_TERMS, 'Layer']).is_unique):
        raise ValueError('Each sleeve needs distinct applicable scores matching the score panels')
    pairs = list(combinations(scores, 2))
    coverage_labels = [
        'Formation date', 'Aggregate', *scores, *(f'{a} and {b}' for a, b in pairs),
        'All scores', *intercepts, 'Eligible', 'Status', 'Retained', 'Retained / aggregate',
        *(f'{leg} {key} gross share' for leg in ('Risk layer', 'Total', 'Active')
          for key in ('retained', 'aggregate')),
    ]
    if not pd.Index(coverage_labels).is_unique:
        raise ValueError('Score and sleeve names must give distinct coverage columns')
    starts, assets = returns.index, returns.columns
    nav_returns = bridge.periodic_returns[['Benchmark', 'Risk Layer', 'Full Model']]
    ends = nav_returns.index
    if (not len(starts) or len(starts) != len(ends) or not starts.is_unique or not ends.is_unique
            or not starts.is_monotonic_increasing or not ends.is_monotonic_increasing
            or (starts >= ends).any() or (ends[:-1] > starts[1:]).any()):
        raise ValueError('Score windows must align one-to-one with disjoint bridge dates')
    if (not assets.is_unique or not sleeves.index.is_unique
            or not np.isfinite(nav_returns).all().all()):
        raise ValueError('Require unique instrument labels and finite gross bridge returns')
    for panel in (priced, aggregate, *panels.values()):
        if not panel.index.equals(starts) or not panel.columns.equals(assets):
            raise ValueError('Component panels must share the return dates and instruments')
    if priced.isna().any().any() or not all(pd.api.types.is_bool_dtype(t) for t in priced.dtypes):
        raise ValueError('Observed-price eligibility must be a complete boolean panel')

    observed = {k: np.isfinite(panels[k]) & priced for k in scores}
    reference = np.isfinite(aggregate) & priced
    labels = sleeves.reindex(assets)
    coverage = pd.DataFrame({'Aggregate': reference.sum(axis=1)}, index=starts)
    for score, mask in observed.items():
        coverage[score] = mask.sum(axis=1)
    for a, b in pairs:
        coverage[f'{a} and {b}'] = (observed[a] & observed[b]).sum(axis=1)
    all_scores = priced.copy()
    for mask in observed.values():
        all_scores &= mask
    coverage['All scores'] = all_scores.sum(axis=1)
    by_sleeve = {}
    eligible = pd.DataFrame(False, index=starts, columns=assets)
    for sleeve, applicable in sleeve_scores.items():
        mask = reference & labels.eq(sleeve)
        for score in applicable:
            mask &= observed[score]
        by_sleeve[sleeve] = mask
        coverage[f'{sleeve} sleeve'] = mask.sum(axis=1)
        eligible |= mask
    coverage['Eligible'] = eligible.sum(axis=1)
    if (eligible & ~np.isfinite(returns)).any().any():
        raise ValueError('A scored instrument lacks its subsequent return')

    weights = {}
    for layer, opening in [('Risk layer', risk_weights), ('Total', full_weights)]:
        if not opening.index.is_unique or not opening.columns.is_unique:
            raise ValueError(f'{layer} requires unique opening dates and instruments')
        opening = opening.reindex(starts)
        if opening[opening.columns.difference(assets)].ne(0).any().any():
            raise ValueError(f'{layer} holds assets absent from the return panel')
        opening = opening.reindex(columns=assets, fill_value=0.)
        if (not np.isfinite(opening).all().all()
                or (opening.ne(0) & ~np.isfinite(returns)).any().any()):
            raise ValueError(f'{layer} has a missing opening weight or held return')
        weights[layer] = opening

    dates, details = [], []
    layers = {key: [] for key in weights}
    for start, end in zip(starts, ends, strict=True):
        names_by_sleeve = {s: assets[mask.loc[start]] for s, mask in by_sleeve.items()}
        design, status = _design_matrix(start, names_by_sleeve, sleeve_scores, panels, columns)
        coverage.loc[start, 'Status'] = status
        if design is None:
            continue
        names = design.index
        fit = fit_ols(x=design, y=returns.loc[start, names], fit_intercept=False)
        slopes = pd.Series(fit.params, index=columns)
        diagnostics = {f'Slope | {k}': slopes[k] for k in scores}
        diagnostics.update({f'{s} mean': slopes[s] for s in intercepts})
        diagnostics['Condition number'] = np.linalg.cond(design)
        benchmark = nav_returns.at[end, 'Benchmark']
        for layer, nav in [('Risk layer', 'Risk Layer'), ('Total', 'Full Model')]:
            opening = weights[layer].loc[start]
            exposure = opening.loc[names] @ design
            pnl = opening * returns.loc[start].where(opening.ne(0), 0.)
            terms = {k: slopes[k] * exposure[k] for k in scores}
            sleeve_means = sum(exposure[s] * slopes[s] for s in intercepts)
            terms['Sleeve means and outside holdings'] = (
                sleeve_means + pnl.drop(names).sum() - np.expm1(benchmark))
            terms['Within-sleeve residual'] = opening.loc[names] @ fit.resid
            layer_return = nav_returns.at[end, nav]
            terms['Log-return reconciliation'] = (
                layer_return - benchmark - (pnl.sum() - np.expm1(benchmark)))
            if not np.isclose(sum(terms.values()), layer_return - benchmark, atol=1e-12, rtol=0):
                raise ValueError(f'{layer}: joint attribution fails to reconcile at {end}')
            terms['Layer'] = layer_return
            layers[layer].append(terms)
            diagnostics.update({f'{layer} tilt | {k}': exposure[k] for k in scores})
        dates.append(end)
        details.append(diagnostics)

    retained = eligible.mul(coverage['Status'].eq('Fitted'), axis=0)
    coverage['Retained'] = retained.sum(axis=1)
    reference_count = coverage['Aggregate'].replace(0, np.nan)
    coverage['Retained / aggregate'] = coverage['Retained'] / reference_count
    for layer, opening in {**weights, 'Active': weights['Total'] - weights['Risk layer']}.items():
        absolute = opening.abs()
        denominator = absolute.sum(axis=1).replace(0, np.nan)
        for key, mask in [('retained', retained), ('aggregate', reference)]:
            gross = absolute.where(mask, 0.).sum(axis=1)
            coverage[f'{layer} {key} gross share'] = gross / denominator
    coverage.insert(0, 'Formation date', starts)
    coverage.index = ends.rename('Realisation date')

    dates = pd.DatetimeIndex(dates, name='Realisation date')
    terms = [*scores, *OTHER_TERMS, 'Layer']
    dated = {key: pd.DataFrame(rows, index=dates, columns=terms, dtype=float)
             for key, rows in layers.items()}
    dated['Signals in the model'] = dated['Total'] - dated['Risk layer']
    x = nav_returns['Benchmark'].reindex(dates)
    annual = get_annualization_factor(freq=bridge.freq)
    rows = []
    for layer in LAYERS:
        for name, series in dated[layer].items():
            values = [np.nan] * 4
            if len(x) >= 3 and x.nunique() >= 2:
                fit = estimate_ols_alpha_beta_hac(
                    x, series, bridge.hac_lags, bridge.confidence_level)
                lo, hi = fit.alpha_confidence_interval
                values = [annual * fit.alpha, annual * lo, annual * hi, fit.beta]
            rows.append((layer, name, *values))
    summary = pd.DataFrame(rows, columns=['Layer', 'Term', 'Annual alpha', 'CI low', 'CI high',
                                          'Benchmark beta']).set_index(['Layer', 'Term'])
    contributions = pd.concat([dated[layer] for layer in LAYERS], axis=1, keys=LAYERS, sort=True)
    return ComponentScoreTilt(summary, contributions, coverage, pd.DataFrame(details, index=dates))
