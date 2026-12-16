"""Offline contracts for selecting and attributing one factor in a full stress result."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qis.portfolio.risk.risk_model import RiskModel
from qis.portfolio.stress import (
    InstrumentLeg, InstrumentType, PortfolioHolding, ResponseBasis, ScenarioMode,
    ShockConvention, StressScenarios, Underlying, run_portfolio_stress_test,
)
from qis.portfolio.stress.factor_exposure import (
    FactorExposureSpec, _validate_selection, compute_factor_exposure,
)


def _spec():
    """Use arbitrary IDs, a distinct grid name and a deliberate row order."""
    return FactorExposureSpec("Theme", "theme path", {"up": .10, "fall": -.10}, "up", "Market")


def _snapshot(market, *, cross=.01, n=3):
    """Build a single detached result with shared responses and different holding IDs."""
    date = pd.Timestamp("2026-08-31")
    names = ["Market", "Theme", "Credit"]
    cov = pd.DataFrame([[.09, cross, 0], [cross, .04, 0], [0, 0, .01]],
                       index=names, columns=names)
    beta = pd.DataFrame([[1.2, .2, .1], [.4, -.5, .8]],
                        index=["stock", "proxy"], columns=names)
    residual = pd.Series([.01, .02], index=beta.index)
    model = RiskModel({date: beta @ cov @ beta.T + np.diag(residual)},
                      {date: beta}, {date: cov}, {date: residual})
    holdings = []
    for i in range(n):
        amount = [400., 200., -100.][i % 3]
        asset = "proxy" if i % 3 == 1 else "stock"
        holdings.append(PortfolioHolding(
            f"H{i}", f"Instrument {i}", amount,
            (InstrumentLeg(InstrumentType.DELTA_1, asset + "-quote", np.sign(amount)),)))
    quotes = {k + "-quote": Underlying(k + "-quote", 100., "USD", k, ResponseBasis.REFERENCE)
              for k in beta.index}
    portfolio = market(holdings, model_override=model, underlyings=quotes)
    requests = StressScenarios(pd.DataFrame(
        {"Theme": [-.10, .10, np.nan], "Credit": [np.nan, np.nan, -.04]},
        index=["fall", "up", "credit loss"]), convention=ShockConvention.SIMPLE)
    grids = {}
    for name, key, step in [("Theme", "theme path", .1), ("Credit", "bonds", .04)]:
        axis = np.arange(-2, 3) * step
        grids[key] = StressScenarios(pd.DataFrame({name: axis}, index=axis),
                                     mode=ScenarioMode.CONDITIONAL,
                                     convention=ShockConvention.SIMPLE)
    return run_portfolio_stress_test(portfolio, requests, factor_grids=grids)


@pytest.fixture
def snapshot(market):
    """Provide one synthetic result per test."""
    return _snapshot(market)


def test_validation_two_targets(snapshot):
    """Select separate shocks and responses without modifying the source result."""
    response, slopes, _, rows, _, _ = _validate_selection(snapshot, _spec())
    assert response.tolist() == ["stock", "proxy", "stock"]
    assert list(rows.index) == ["up", "fall"]
    assert slopes.Market == pytest.approx(.25)
    shocks = {"credit loss": -.04}
    spec = FactorExposureSpec("Credit", "bonds", shocks, "credit loss")
    shocks.clear()
    assert _validate_selection(snapshot, spec)[3].index.tolist() == ["credit loss"]


@pytest.mark.parametrize("change", [
    {"headline": "absent"}, {"shocks": {"up": -1}}, {"shocks": {"up": np.inf}},
    {"shocks": {}}, {"shocks": {"up": True}}, {"channel_factor": "Theme"}, {"grid_key": ""},
])
def test_validation_bad_spec(change):
    """Disallow invalid labels, channels and simple returns."""
    with pytest.raises(ValueError):
        replace(_spec(), **change)


def test_validation_mismatches(snapshot):
    """Detect a pinned second factor, an independent override and a wrong grid."""
    for key in ("independent", "conditional"):
        shocks = snapshot.valuations[key].factor_log_shocks.copy()
        shocks.loc["up", "Market"] = 0 if key == "conditional" else .25 * np.log1p(.1)
        bad = replace(snapshot.valuations[key], factor_log_shocks=shocks)
        with pytest.raises(ValueError, match="vectors"):
            _validate_selection(replace(snapshot, valuations={**snapshot.valuations, key: bad}),
                                _spec())
    for change in ({"factor": "missing"}, {"channel_factor": "missing"},
                   {"grid_key": "bonds"}, {"grid_key": "none"},
                   {"shocks": {"up": .09}}, {"shocks": {"up": .1, "absent": -.1}}):
        with pytest.raises(ValueError):
            _validate_selection(snapshot, replace(_spec(), **change))


def test_validation_invalid_inputs(snapshot):
    """Reject incomplete results and unsupported units before any rendering."""
    for change in ({"all_funded": False}, {"factor_return_types": {"Theme": "DIFFERENCE"}},
                   {"reporting_denominator": 0}, {"risk_bands_enabled": False}):
        with pytest.raises(ValueError):
            _validate_selection(replace(snapshot, metadata={**snapshot.metadata, **change}),
                                _spec())
    cov = snapshot.factor_covariance.copy()
    cov.loc["Theme", "Theme"] = 0
    grid = snapshot.grid_summaries["theme path"]
    valuations = snapshot.valuations["conditional"]
    duplicate = pd.concat([valuations.pnl, valuations.pnl.iloc[:1]])
    for change in ({"factor_covariance": cov}, {"valuations": {}},
                   {"positions": snapshot.positions.assign(observed_mtm=0)},
                   {"leg_terms": snapshot.leg_terms.assign(response_basis="local")},
                   {"leg_terms": snapshot.leg_terms.assign(type="future")},
                   {"grid_summaries": {"theme path": grid.iloc[:-1]}},
                   {"grid_summaries": {"theme path": grid.drop(columns="lower_1sigma")}},
                   {"grid_summaries": {"theme path": grid.iloc[::-1]}},
                   {"grid_summaries": {"theme path": grid.assign(
                       upper_1sigma=grid.upper_1sigma + .01)}},
                   {"valuations": {**snapshot.valuations,
                                   "conditional": replace(valuations, pnl=duplicate)}}):
        with pytest.raises(ValueError):
            _validate_selection(replace(snapshot, **change), _spec())


def test_exact_projection_and_full_valuation(snapshot):
    """Check annual slopes, holdings and exponential returns against analytic values."""
    exposure = compute_factor_exposure(snapshot, _spec())
    holding = exposure.holdings.loc["H0"]
    np.testing.assert_allclose(
        [holding.unit_direct, holding.unit_via_channel, holding.unit_total, holding.total],
        [.2, .3, .5, .2], rtol=0, atol=1e-12)
    assert exposure.channel.total == pytest.approx(.25)
    assert exposure.channel.conditional == pytest.approx(1.1 ** .25 - 1)
    assert exposure.channel.variance_share == pytest.approx(.01 ** 2 / (.04 * .09))
    np.testing.assert_allclose(exposure.comoves.co_move,
                               snapshot.factor_covariance.Theme / .04, atol=1e-12, rtol=0)
    row = exposure.holding_scenarios.loc[("fall", "H0")]
    np.testing.assert_allclose([row.fixed_return, row.conditional_return],
                               [.9 ** .2 - 1, np.sqrt(.9) - 1], rtol=0, atol=1e-12)
    assert row.conditional_pnl == pytest.approx(400 * (np.sqrt(.9) - 1))
    assert row.conditional_return != pytest.approx(-.05)
    assert exposure.holdings.at["H2", "total"] == pytest.approx(-.05)
    assert exposure.portfolio.total == pytest.approx(.2 - .08 - .05)
    assert exposure.portfolio.variance_share == pytest.approx(
        .07 ** 2 * .04 / snapshot.risk.annual_factor_model_vol ** 2)
    assert exposure.scenarios.at["fall", "conditional"] == pytest.approx(
        .3 * (np.sqrt(.9) - 1) + .2 * (.9 ** -.4 - 1))
    assert len(exposure.checks) == 6
    assert all(v <= 1e-12 for k, v in exposure.checks.items() if k != "grid_linear")


def test_no_channel_and_zero_covariance(market):
    """Omit the channel without losing indirect beta or imposing a factor name."""
    x = compute_factor_exposure(_snapshot(market), replace(_spec(), channel_factor=None))
    assert x.channel is None and "via_channel" not in x.holdings
    assert x.holdings.at["H0", "unit_other"] == pytest.approx(.3)
    credit = FactorExposureSpec("Credit", "bonds", {"credit loss": -.04}, "credit loss")
    y = compute_factor_exposure(_snapshot(market, cross=0), credit)
    assert y.portfolio.fixed == pytest.approx(y.portfolio.conditional)
    assert y.portfolio.direct == pytest.approx(y.portfolio.total)


def test_label_alignment_and_copies(snapshot):
    """Permutations with labels are harmless and mutating the result cannot affect the input."""
    original = snapshot.holding_factor_exposures.copy()
    x = compute_factor_exposure(snapshot, _spec())
    y = compute_factor_exposure(replace(
        snapshot, holding_factor_exposures=original.iloc[::-1, ::-1],
        factor_betas=snapshot.factor_betas.iloc[::-1]), _spec())
    pd.testing.assert_frame_equal(x.holdings, y.holdings)
    y.holdings.iloc[0, 0] = "changed"
    y.grid.iloc[0, 0] = 0.
    pd.testing.assert_frame_equal(snapshot.holding_factor_exposures, original)
    assert snapshot.positions.iloc[0]["name"] == "Instrument 0"
    assert snapshot.grid_summaries["theme path"].iloc[0, 0] != 0.


def test_signed_exposure_and_denominator_errors(snapshot):
    """Detect sign changes, numeric swaps under fixed labels and sleeve renormalisation."""
    frame = snapshot.holding_factor_exposures
    for bad in (-frame, frame.iloc[:, ::-1].set_axis(frame.columns, axis=1)):
        with pytest.raises(ValueError, match="signed holding"):
            compute_factor_exposure(replace(snapshot, holding_factor_exposures=bad), _spec())
    with pytest.raises(ValueError, match="returns"):
        compute_factor_exposure(replace(snapshot, metadata={
            **snapshot.metadata, "reporting_denominator": 500}), _spec())
    with pytest.raises(ValueError, match="Jacobian"):
        compute_factor_exposure(replace(snapshot, response_jacobian=-snapshot.response_jacobian),
                                _spec())
    with pytest.raises(ValueError, match="volatility"):
        compute_factor_exposure(replace(snapshot, risk=snapshot.risk * 0.), _spec())
