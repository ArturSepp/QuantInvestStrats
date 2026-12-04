"""Analytical checks for the December 2026 signal IC to portfolio Sharpe note."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from qis.perfstats.signal_ic_model import (
    compute_gaussian_signal_moments,
    compute_signal_effective_breadth,
    compute_signal_portfolio,
    compute_signal_pnl_autocorrelation,
    compute_signal_variance_ratio,
    compute_signal_sharpe_limit,
    compute_expected_dated_rank_ic,
)


@pytest.mark.parametrize(('cross_ic', 'timing', 'selection'), [(0., 0.01, 2.46), (.03, .34, .98)])
def test_timing_and_selection_exhibit(cross_ic, timing, selection):
    model = compute_signal_portfolio(100, .3, .3, .05, cross_ic)
    assert round(model.portfolio.sharpe(12), 2) == .55
    assert round(model.timing.sharpe(12), 2) == timing
    assert round(model.selection.sharpe(12), 2) == selection
    assert model.portfolio.mean == pytest.approx(model.timing.mean + model.selection.mean)
    assert model.portfolio.variance == pytest.approx(
        model.timing.variance + model.selection.variance)


def test_tilt_and_null_selection():
    model = compute_signal_portfolio(100, .3, .3, .05, signal_mean=2., return_mean=.1)
    assert model.portfolio.mean == .25
    assert round(model.portfolio.variance, 4) == 1.3304
    assert round(model.active.variance, 4) == .1022
    assert round(model.active.sharpe(12), 2) == .54
    assert round(model.portfolio.sharpe(12), 2) == .75
    assert model.portfolio.variance == pytest.approx(
        model.timing.variance + model.selection.variance)
    timing_only = compute_signal_portfolio(100, .3, .3, .05, .05)
    assert timing_only.selection_correlation == timing_only.selection.sharpe() == 0
    assert timing_only.timing.mean == pytest.approx(.05)
    assert compute_expected_dated_rank_ic(100, timing_only.selection_correlation) == 0
    assert compute_expected_dated_rank_ic(2, .5) == pytest.approx(1/3)
    assert compute_expected_dated_rank_ic(10, -1.) == pytest.approx(-1.)


@pytest.mark.parametrize(('pair_product', 'breadth', 'sr02', 'sr05'), [
    (.00375, 85.3, .64, 1.60), (.0088, 59.8, .54, 1.34),
    (.060657, 14.7, .27, .66), (.310606, 3.2, .12, .31)])
def test_mac_cases(pair_product, breadth, sr02, sr05):
    assert round(compute_signal_effective_breadth(125, pair_product), 1) == breadth
    for ic, sr in [(.02, sr02), (.05, sr05)]:
        rho = np.sqrt(pair_product)
        model = compute_signal_portfolio(125, rho, rho, ic)
        assert round(model.effective_breadth, 1) == breadth
        assert round(model.portfolio.sharpe(12), 2) == sr


def test_general_blocks_against_exact_gaussian_quadrature():
    # Three-point Gauss-Hermite integration is exact through degree five in each component.
    loadings = np.array([[1., -.4, .2], [.2, .5, -.7], [.8, -.3, .1], [-.5, .6, .7]])
    cov = loadings @ loadings.T
    means = np.array([.4, -.2, .1, .7])
    w = np.array([.8, -.3])
    result = compute_gaussian_signal_moments(w, cov[:2, :2], cov[2:, 2:], cov[:2, 2:],
                                             signal_mean=means[:2], return_mean=means[2:])
    nodes, prob = np.polynomial.hermite_e.hermegauss(3)
    prob /= np.sqrt(2 * np.pi)
    moments = np.zeros(2)
    for idx in product(range(3), repeat=3):
        draw = means + loadings @ nodes[list(idx)]
        payoff = w @ (draw[:2] * draw[2:])
        moments += np.prod(prob[list(idx)]) * np.array([payoff, payoff**2])
    assert result.mean == pytest.approx(moments[0])
    assert result.variance == pytest.approx(moments[1] - moments[0]**2)


def test_two_class_exhibit_and_labelled_inputs():
    n = 40
    group = np.arange(n) // 20
    same = group[:, None] == group
    cs, cr = np.where(same, .5, 0.), np.where(same, .6, .1)
    np.fill_diagonal(cs, 1.)
    np.fill_diagonal(cr, 1.)
    result = compute_gaussian_signal_moments(np.ones(n)/n, cs, cr, np.eye(n)*.05)
    assert round(result.sharpe(12), 2) == .42
    labels = pd.Index([f'a{i}' for i in range(n)])
    def frame(x):
        return pd.DataFrame(x, index=labels, columns=labels)
    w = pd.Series(1/n, index=labels)
    labelled = compute_gaussian_signal_moments(w, frame(cs), frame(cr), frame(np.eye(n)*.05))
    assert labelled == result
    with pytest.raises(ValueError, match='label'):
        compute_gaussian_signal_moments(w, frame(cs).iloc[::-1], frame(cr), frame(np.eye(n)*.05))


@pytest.mark.parametrize(('theta', 'lag_one', 'vr12', 'vr_long'), [
    (0., .0160, 1.101, 1.169), (1., .0933, 1.586, 1.982)])
def test_serial_exhibit(theta, lag_one, vr12, vr_long):
    assert round(compute_signal_pnl_autocorrelation(.1, .9, theta, 1), 4) == lag_one
    assert round(compute_signal_variance_ratio(.1, .9, theta, 12), 3) == vr12
    assert round(compute_signal_variance_ratio(.1, .9, theta), 3) == vr_long


@pytest.mark.parametrize('phi', [.0, .9, np.nextafter(1., 0.)])
@pytest.mark.parametrize('horizon', [1, 2, 12, 252])
def test_finite_horizon_against_direct_joint_gaussian_covariance(phi, horizon):
    ic, theta = .17, -.85
    times = np.arange(horizon)
    lag = np.abs(times[:, None] - times)
    # Direct covariances of s_t, x_{t+1}, s_u, x_{u+1}, followed by Isserlis.
    ss = phi**lag
    noise = np.sqrt((1-phi**2)*(1-ic**2))*theta
    sr = ic*ss + np.where(times[:, None] > times, noise*phi**np.maximum(lag-1, 0), 0)
    rr = ic**2*ss + ic*noise*phi**np.maximum(lag-1, 0)
    np.fill_diagonal(rr, 1.)
    product_cov = ss*rr + sr*sr.T
    expected = product_cov.sum()/(horizon*(1+ic**2))
    assert compute_signal_variance_ratio(ic, phi, theta, horizon) == pytest.approx(
        expected, rel=5e-13)
    one = compute_signal_portfolio(1, 0., 0., ic)
    assert one.portfolio.sharpe(horizon, variance_ratio=expected) == pytest.approx(
        ic*horizon/np.sqrt(product_cov.sum()))


def test_single_asset_singular_modes_and_large_n_limits():
    one = compute_signal_portfolio(1, 0., 0., -.2)
    assert one.portfolio == one.timing and one.effective_breadth == 1.
    assert np.isnan(one.selection.sharpe()) and np.isnan(one.selection_correlation)
    zero = compute_signal_portfolio(2, 1., -1., 0.)
    assert zero.portfolio.variance == 0 and np.isnan(zero.portfolio.sharpe())
    assert np.isnan(zero.effective_breadth)
    boundary = compute_signal_portfolio(50, 1., -1/49, 0.)
    assert boundary.portfolio.variance == 0. and np.isnan(boundary.effective_breadth)
    near = compute_signal_portfolio(50, 1., np.nextafter(-1/49, 0.), 0.)
    assert near.portfolio.variance > 0. and np.isfinite(near.effective_breadth)
    assert compute_signal_effective_breadth(2, -.5) == 4.
    assert compute_signal_sharpe_limit(.3, .3, .05, periods_per_year=12) == pytest.approx(
        np.sqrt(12)/6)
    assert np.isneginf(compute_signal_sharpe_limit(0., 0., -.1))
    assert compute_signal_sharpe_limit(0., 0., 0.) == 0.


def test_reject_inadmissible_inputs():
    with pytest.raises(ValueError):
        compute_signal_portfolio(3, .5, .5, .9, -.8)
    with pytest.raises(ValueError):
        compute_signal_portfolio(3, -.8, .5, .1)
    with pytest.raises(ValueError):
        compute_signal_portfolio(True, 0, 0, 0)
    with pytest.raises(ValueError):
        compute_signal_effective_breadth(20, -.1)
    with pytest.raises(ValueError):
        compute_gaussian_signal_moments(np.ones(2), np.eye(2), np.eye(2), np.eye(2)*1.01)
    with pytest.raises(ValueError):
        compute_signal_variance_ratio(.1, 1., 1., 2)
    with pytest.raises(ValueError):
        compute_signal_variance_ratio(.1, .5, 1., 0)
