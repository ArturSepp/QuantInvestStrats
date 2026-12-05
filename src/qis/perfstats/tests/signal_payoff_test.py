"""Check formation-time score scaling and the cross-sectional payoff identity."""
import numpy as np
import pandas as pd
import pytest

from qis.perfstats import signal_ic


def test_standardisation_uses_only_each_scoped_assets_observed_history():
    dates = pd.date_range('2020-01-01', periods=5)
    panel = pd.DataFrame(dict(
        asset='A', horizon=1, fund='one', formation_date=dates, x=[1, 3, np.inf, 5, 9],
    ))
    other = panel.assign(fund='two', x=6.0)
    long = pd.concat([panel, other, panel.assign(horizon=2, x=7.0)])
    options = dict(signals=['x'], group_by=['fund'], min_history=2)
    result = signal_ic.standardise_scores_at_formation(long.iloc[::-1], **options).iloc[::-1]
    expected = [np.nan, 1, np.nan, 2 / np.std([1, 3, 5]), 4.5 / np.std([1, 3, 5, 9])]
    np.testing.assert_allclose(result.x_std.iloc[:5], expected)
    assert result.x_std.iloc[5:].isna().all()
    prefix = signal_ic.standardise_scores_at_formation(panel.iloc[:4], **options)
    np.testing.assert_allclose(prefix.x_std, expected[:4])
    pd.testing.assert_frame_equal(result.drop(columns='x_std'), long)
    repeated = pd.concat([panel, panel.iloc[[1]]], ignore_index=True)
    same = signal_ic.standardise_scores_at_formation(repeated, **options)
    np.testing.assert_allclose(same.x_std, [*expected, 1])
    repeated.loc[5, 'x'] += 1
    with pytest.raises(ValueError, match='conflicting scores'):
        signal_ic.standardise_scores_at_formation(repeated, **options)


def test_payoff_legs_use_the_same_assets_and_survive_constant_scores():
    panel = pd.DataFrame(dict(
        horizon=1, formation_date=pd.Timestamp('2020-01-01'),
        realisation_date=pd.Timestamp('2020-02-01'), asset=list('ABCD'), eligible=True,
        x=[1., 2., 4., 8.], other=[1., 1., 1., 1.],
        raw=[2., -1., 4., 7.], residual=[-2., 1., 2., np.nan],
    ))
    opts = dict(signals=['x', 'other'], targets=['raw', 'residual'],
                reference_target='raw', slopes=True, min_obs_per_date=3)
    previous = signal_ic.compute_matched_signal_ic(panel, **opts)
    dated = signal_ic.compute_matched_signal_ic(panel, payoffs=True, **opts)
    pd.testing.assert_frame_equal(previous, dated[previous.columns])
    for row in dated.itertuples():
        window = panel if row.sample == 'available_raw' else panel.iloc[:3]
        x = window[row.signal].to_numpy()
        y = window[row.target].to_numpy()
        assert row.payoff == pytest.approx(np.dot(x, y) / len(x))
        assert row.payoff_timing == pytest.approx(x.mean() * y.mean())
        assert row.payoff_selection == pytest.approx(row.payoff - row.payoff_timing)
        if row.signal == 'x':
            assert row.payoff_selection == pytest.approx(row.slope * np.var(x))
        else:
            assert row.payoff_selection == pytest.approx(0)
    small = signal_ic.compute_matched_signal_ic(panel.iloc[:2], payoffs=True, **opts)
    assert small[['payoff', 'payoff_timing', 'payoff_selection']].isna().all().all()
    summary = signal_ic.compute_signal_ic_summary(dated, extra_values=['payoff']).summary
    flat = summary.loc[summary.signal.eq('other')]
    assert flat.effective_n.eq(0).all() and flat.payoff_effective_n.eq(1).all()


def test_zero_skill_trailing_momentum_per_asset_ic_has_negative_level():
    rng = np.random.default_rng(20261205)
    periods, assets = 100, 600
    returns = rng.normal(size=(periods + 12, assets))
    scores = pd.DataFrame(returns).rolling(12).mean().to_numpy()[11:-1]
    dates = pd.date_range('2000-01-01', periods=periods + 1)
    panel = pd.DataFrame(dict(
        horizon=1, formation_date=dates[:-1].repeat(assets),
        realisation_date=dates[1:].repeat(assets), asset=np.tile(np.arange(assets), periods),
        eligible=True, score=scores.ravel(), outcome=returns[12:].ravel(),
    ))
    fitted = signal_ic.compute_per_asset_ic(panel, signals=['score'], targets=['outcome'],
                                            reference_target='outcome', method='pearson')
    level = fitted.loc[fitted['sample'] == 'common', 'ic'].mean()
    assert level == pytest.approx(-5 / periods, rel=0.2)
