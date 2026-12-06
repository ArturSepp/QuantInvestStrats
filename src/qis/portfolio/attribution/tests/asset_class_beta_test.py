"""Independent OLS checks for the opening-holdings active beta bridge."""

import numpy as np
import pandas as pd
import pytest

from qis.portfolio.attribution.asset_class_beta import compute_asset_class_active_beta
from qis.portfolio.attribution.model_layer import compute_model_layer_alpha_beta_attribution


def test_active_beta_matches_instrument_regressions_and_nav_spread():
    dates = pd.date_range('2020-12-31', periods=9, freq='ME')
    x = np.array([.10, -.08, .04, .07, -.05, .03, -.09, .06])
    full = np.array([0., -.14, .08, .12, -.08, .06, -.19, .11])
    risk = np.array([.06, -.09, .05, .09, -.03, .03, -.14, .08])

    def nav(log_returns):
        return pd.Series(np.exp(np.r_[0., log_returns.cumsum()]), index=dates)

    bridge = compute_model_layer_alpha_beta_attribution(
        nav(x), nav(np.log1p(risk)), nav(x), nav(np.log1p(full)), freq='ME')
    wf = pd.DataFrame([[.5, .1, .4]] * len(x), index=dates[:-1], columns=list('ABC'))
    wr = pd.DataFrame([[.2, .3, .5]] * len(x), index=dates[:-1], columns=list('ABD'))
    pf = pd.DataFrame({'C': .15*full - .15*x, 'A': .75*full + .5*x,
                       'B': .1*full - .35*x}, index=dates[1:])
    gap = .03*x
    pr = pd.DataFrame({'D': .5*risk - gap, 'B': .3*risk, 'A': .2*risk}, index=dates[1:])
    classes = pd.Series({'A': 'Equity', 'B': 'Equity', 'C': 'Credit'})
    table = compute_asset_class_active_beta(bridge, wf, wr, pf, pr, classes, ['Credit', 'Equity'])
    assert list(table.columns) == ['Overweight', 'Underweight', 'Net active', 'Log beta']
    assert list(table.index[:2]) == ['Credit', 'Equity']
    assert table.index[-1] == 'Total'
    assert table.loc['NAV less opening holdings'].iloc[:3].isna().all()
    np.testing.assert_allclose(table.loc['Equity'].iloc[:3], [.3, -.2, .1])
    np.testing.assert_allclose(table.loc['Total'].iloc[:3], [.7, -.7, 0.], atol=1e-15)

    design = np.column_stack((np.ones_like(x), x))

    def instrument_betas(pnl, simple):
        scale = np.divide(np.log1p(simple), simple, where=simple != 0, out=np.ones_like(simple))
        slopes = np.linalg.lstsq(design, pnl.mul(scale, axis=0), rcond=None)[0][1]
        return pd.Series(slopes, index=pnl.columns)

    betas = instrument_betas(pf, full).sub(instrument_betas(pr.assign(gap=gap), risk),
                                           fill_value=0.)
    expected = [betas.A + betas.B, betas.C, betas.D, betas.gap]
    rows = ['Equity', 'Credit', 'Unclassified', 'NAV less opening holdings']
    np.testing.assert_allclose(table.loc[rows, 'Log beta'], expected, rtol=0, atol=1e-13)
    spread_beta = np.linalg.lstsq(design, np.log1p(full) - np.log1p(risk), rcond=None)[0][1]
    assert table.at['Total', 'Log beta'] == pytest.approx(spread_beta, abs=1e-13)

    with pytest.raises(ValueError, match='every bridge date'):
        compute_asset_class_active_beta(bridge, wf, wr, pf.iloc[::-1], pr, classes)
    with pytest.raises(ValueError, match='opening|Opening'):
        compute_asset_class_active_beta(bridge, wf.set_axis(dates[1:]), wr, pf, pr, classes)
