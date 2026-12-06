"""Reference identities for attribution of active layer returns to a formation score."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from qis.perfstats.config import PerfStat
from qis.portfolio.attribution.model_layer import compute_model_layer_alpha_beta_attribution
from qis.portfolio.attribution.score_tilt import compute_score_tilt_attribution


def _inputs():
    # Frozen Stage 0 data-generating process. Expected estimates below are independent OLS.
    rng = np.random.default_rng(20261206)
    beta = rng.uniform(0.6, 1.4, 60)
    market = rng.normal(0.006, 0.04, 240)
    raw = -0.5 * (beta - beta.mean()) / beta.std() + rng.standard_normal((240, 60))
    z = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, keepdims=True)
    noise = rng.standard_normal(z.shape)
    returns = market[:, None] * beta + 0.001 + 0.03 * (0.05 * z + np.sqrt(1 - 0.05**2) * noise)
    risk = np.tile((1 / beta) / (1 / beta).sum(), (240, 1))
    full = risk * (1 + 0.3 * z)
    full /= full.sum(axis=1, keepdims=True)
    dates = pd.date_range('2000-01-31', periods=241, freq='ME')
    panels = dict(formation_date=np.repeat(dates[:-1], 60),
                  realisation_date=np.repeat(dates[1:], 60), asset=np.tile(np.arange(60), 240),
                  score=raw.ravel(), eligible=True)
    obs = pd.DataFrame(panels).assign(**{'return': returns.ravel()})
    navs = pd.DataFrame({'Benchmark': market, 'Risk layer': (risk * returns).sum(axis=1),
                         'Total': (full * returns).sum(axis=1)}, index=dates[1:])
    navs = (1 + navs.reindex(dates, fill_value=0)).cumprod()
    return dict(observations=obs, risk_weights=pd.DataFrame(risk, index=dates[:-1]),
                full_weights=pd.DataFrame(full, index=dates[:-1]), benchmark_nav=navs.Benchmark,
                risk_layer_nav=navs['Risk layer'], full_model_nav=navs.Total)


def test_stage_zero_reference_and_nav_bridge():
    args = _inputs()
    result = compute_score_tilt_attribution(**args)
    expected = [[.001726327759, .005090038964, .006816366723],
                [.012569411653, 0., .012569411653],
                [.000749790852, .000338411038, .001088201890],
                [.001248223840, .000488174285, .001736398124],
                [.016293754103, .005916624287, .022210378390]]
    labels = ['Risk layer', 'Signals in the model', 'Total']
    alpha = result.summary['alpha_an'].unstack('layer')[labels]
    terms = list(result.dated_terms['Total'])
    np.testing.assert_allclose(alpha.loc[terms + ['Layer']], expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.memo[['mean_ic', 'mean_slope', 'mean_risk_tilt',
                                           'mean_full_tilt']],
                               [.030577305862, .000888974387, .111917050452, .399605122711],
                               atol=1e-10, rtol=0)
    block = compute_model_layer_alpha_beta_attribution(
        args['benchmark_nav'], args['risk_layer_nav'], args['risk_layer_nav'],
        args['full_model_nav'], freq='ME')
    for label, nav, original in [('Total', 'full_model_nav', 'Full Model'),
                                 ('Risk layer', 'risk_layer_nav', 'Risk Layer')]:
        dated = result.dated_terms[label]
        active = (args[nav].pct_change() - args['benchmark_nav'].pct_change()).dropna()
        np.testing.assert_allclose(dated.iloc[:, :3].sum(axis=1), active, atol=1e-12, rtol=0)
        np.testing.assert_allclose(dated.sum(axis=1), block.periodic_returns[original]
                                   - block.periodic_returns.Benchmark, atol=1e-12, rtol=0)
        fit = block.regression_table.loc[original]
        np.testing.assert_allclose(alpha.loc[terms, label].sum(), fit[PerfStat.ALPHA_AN.to_str()],
                                   atol=1e-10, rtol=0)
        beta = result.summary.xs(label, level='layer').beta
        np.testing.assert_allclose(beta.loc[terms].sum(), fit[PerfStat.BETA.to_str()] - 1,
                                   atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.dated_terms[labels[1]], result.dated_terms['Total']
                               - result.dated_terms['Risk layer'], atol=1e-15)
    bounds = result.summary.loc[('Signals in the model', 'Score tilt')]
    design = sm.add_constant(block.periodic_returns.Benchmark)
    paired = result.dated_terms[('Total', 'Score tilt')] - result.dated_terms[
        ('Risk layer', 'Score tilt')]
    reference = sm.OLS(paired, design).fit(cov_type='HAC',
                                          cov_kwds={'maxlags': 3, 'use_correction': True})
    np.testing.assert_allclose([bounds.alpha_low_an, bounds.alpha_high_an],
                               reference.conf_int().iloc[0] * 12, atol=1e-12)


def test_unscored_holding_and_common_date_exclusions():
    args = _inputs()
    obs = args['observations']
    obs.loc[obs.asset == 0, 'score'] = np.nan
    dates = args['risk_weights'].index
    obs.loc[(obs.formation_date == dates[0]) & (obs.asset > 2), 'eligible'] = False
    obs.loc[obs.formation_date == dates[1], 'score'] = 1.0
    result = compute_score_tilt_attribution(**args)
    assert result.memo['n_windows'] == 238
    assert result.memo['n_excluded'] == 2
    assert result.excluded_windows.index.tolist() == dates[1:3].tolist()
    windows = result.window_diagnostics
    assert len(windows) == 240
    assert windows.index.name == 'realisation_date'
    pd.testing.assert_series_equal(windows.loc[result.excluded_windows.index, 'status'],
                                   result.excluded_windows['status'], check_freq=False)
    assert windows.loc[dates[1:3], 'score_contribution'].isna().all()
    valid = windows.loc[windows.status.eq('Fitted')]
    np.testing.assert_allclose(valid.active_tilt, valid.full_tilt - valid.risk_tilt)
    np.testing.assert_allclose(valid.score_contribution, valid.slope * valid.active_tilt,
                               atol=1e-14)
    rows = obs[obs.formation_date == dates[2]].set_index('asset')
    r = rows['return']
    w = args['risk_weights'].loc[dates[2]]
    bench = args['benchmark_nav'].pct_change().loc[dates[3]]
    universe = w.iloc[1:].sum() * r.iloc[1:].mean() + w.iloc[0] * r.iloc[0] - bench
    terms = result.dated_terms['Risk layer'].iloc[0]
    assert terms['Universe'] == pytest.approx(universe, abs=1e-14)
    assert terms.iloc[:3].sum() == pytest.approx(w @ r - bench, abs=1e-12)
    obs.loc[(obs.asset == 0) & (obs.formation_date == dates[2]), 'return'] = np.nan
    with pytest.raises(ValueError, match='held asset'):
        compute_score_tilt_attribution(**args)
