"""Independent term, coverage and paired HAC references for sleeve score attribution."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from qis.portfolio.attribution.component_score_tilt import compute_component_score_tilt


def test_component_terms_and_paired_hac_on_retained_windows():
    rng = np.random.default_rng(1029)
    dates = pd.date_range('2019-12-31', periods=22, freq='ME')
    starts, ends = dates[:-1], dates[1:]
    assets = list('abcdefghijklm')
    sleeves = pd.Series(['Funds'] * 6 + ['Markets'] * 6 + ['Other'], index=assets)
    specification = {'Markets': ('Value', 'Trend'), 'Funds': ('Selection',)}
    slopes = {'Value': -.008, 'Trend': .005, 'Selection': .003}
    panels = {key: pd.DataFrame(np.nan, index=starts, columns=assets) for key in slopes}
    returns = pd.DataFrame(.007, index=starts, columns=assets)
    weights = {leg: pd.DataFrame(rng.dirichlet(np.ones(13), len(starts)), starts, assets)
               for leg in ('Risk layer', 'Total')}
    reference = {leg: [] for leg in weights}
    market = rng.normal(.004, .035, len(ends))
    nav = pd.DataFrame({'Benchmark': market}, index=ends)
    for t, (start, end) in enumerate(zip(starts, ends, strict=True)):
        benchmark = market[t]
        rows = {leg: {'Within-sleeve residual': 0.,
                      'Sleeve means and outside holdings': w.at[start, 'm'] * .007
                      - np.expm1(benchmark)} for leg, w in weights.items()}
        for sleeve, keys in specification.items():
            names = sleeves.index[sleeves.eq(sleeve)]
            raw = rng.normal(size=(len(names), len(keys)))
            standardized = (raw - raw.mean(axis=0)) / raw.std(axis=0)
            design = np.column_stack((np.ones(len(names)), standardized))
            noise = rng.normal(0, .01, len(names))
            residual = noise - design @ np.linalg.lstsq(design, noise, rcond=None)[0]
            mean = .002 + (.5 if sleeve == 'Funds' else 1.15) * benchmark
            returns.loc[start, names] = mean + residual
            for j, key in enumerate(keys):
                panels[key].loc[start, names] = raw[:, j]
                returns.loc[start, names] += slopes[key] * standardized[:, j]
            for leg, opening in weights.items():
                w = opening.loc[start, names].to_numpy()
                rows[leg]['Within-sleeve residual'] += w @ residual
                rows[leg]['Sleeve means and outside holdings'] += w.sum() * mean
                for j, key in enumerate(keys):
                    rows[leg][key] = slopes[key] * (w @ standardized[:, j])
        for leg, col in [('Risk layer', 'Risk Layer'), ('Total', 'Full Model')]:
            pnl = weights[leg].loc[start] @ returns.loc[start]
            nav.at[end, col] = layer = np.log1p(pnl)
            rows[leg]['Log-return reconciliation'] = layer - benchmark - (pnl - np.expm1(benchmark))
            rows[leg]['Layer'] = layer
            reference[leg].append(rows[leg])

    aggregate = pd.DataFrame(1., index=starts, columns=assets)
    observed = aggregate.eq(1.)
    panels['Trend'].loc[starts[1]] = panels['Value'].loc[starts[1]]
    panels['Selection'].loc[starts[2], assets[:6]] = 1.
    observed.loc[starts[3], assets[:2]] = False
    bridge = SimpleNamespace(periodic_returns=nav, hac_lags=3, freq='ME', confidence_level=.95)
    result = compute_component_score_tilt(panels, aggregate, observed, returns, sleeves,
                                          specification, weights['Risk layer'], weights['Total'],
                                          bridge)
    cv = result.coverage
    assert cv.Status.iloc[1:4].tolist() == ['Collinear component scores',
                                            'Constant Selection score',
                                            'Fewer than five names in a sleeve']
    assert cv.Retained.iloc[1:4].eq(0).all()
    assert cv['All scores'].eq(0).all()
    assert cv.at[ends[0], 'Retained'] == 12 and cv.at[ends[0], 'Aggregate'] == 13
    np.testing.assert_allclose(cv.at[ends[0], 'Total retained gross share'],
                               1 - weights['Total'].at[starts[0], 'm'])

    valid = ends.delete([1, 2, 3])
    expected = {leg: pd.DataFrame(rows, index=ends).loc[valid] for leg, rows in reference.items()}
    expected['Signals in the model'] = expected['Total'] - expected['Risk layer']
    report = result.signals_alpha_bridge(bridge)
    for term, y in expected['Signals in the model'].items():
        x = nav.loc[valid, 'Benchmark']
        beta = y.cov(x) / x.var()
        assert report.at[term, 'Mean contribution'] == pytest.approx(12 * y.mean())
        assert report.at[term, 'Benchmark adjustment'] == pytest.approx(-12 * beta * x.mean())
        assert report.at[term, 'Annual alpha'] == pytest.approx(12 * (y.mean() - beta * x.mean()))
    for leg, terms in expected.items():
        for term, y in terms.items():
            np.testing.assert_allclose(result.contributions[leg, term].loc[valid], y, atol=1e-14)
            fit = sm.OLS(y, sm.add_constant(nav.loc[valid, 'Benchmark'])).fit(
                cov_type='HAC', cov_kwds={'maxlags': 3, 'use_correction': True}, use_t=False)
            low, high = fit.conf_int().iloc[0]
            np.testing.assert_allclose(result.summary.loc[(leg, term)],
                                       [12 * fit.params.iloc[0], 12 * low, 12 * high,
                                        fit.params.iloc[1]], atol=1e-13)
    assert result.contributions.index.equals(valid)
    for key, slope in slopes.items():
        np.testing.assert_allclose(result.fits[f'Slope | {key}'], slope, atol=1e-14)

    renamed = dict(panels)
    renamed['Aggregate'] = renamed.pop('Value')
    with pytest.raises(ValueError, match='distinct coverage columns'):
        compute_component_score_tilt(
            renamed, aggregate, observed, returns, sleeves,
            {**specification, 'Markets': ('Aggregate', 'Trend')},
            weights['Risk layer'], weights['Total'], bridge)
