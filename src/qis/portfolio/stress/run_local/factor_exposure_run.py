"""Generate two selected-factor briefs from a single synthetic stress valuation."""

from enum import Enum
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd

import qis


class Locals(Enum):
    """Offline demonstrations."""

    BOTH_FACTORS = "both"


def _example():
    """Value two sets of single-anchor shocks on a common synthetic book."""
    date = pd.Timestamp("2026-09-30")
    factors = ["Market", "Innovation", "Credit"]
    names = ["Growth equity", "Core equity", "Infrastructure", "Investment grade",
             "High yield", "Defensive equity", "Private credit", "Diversified income"]
    ids = [f"Asset {i}" for i in range(1, 9)]
    weights = pd.Series([.14, .16, .12, .12, .09, .14, .13, .10], index=ids)
    beta = pd.DataFrame([
        [1.20, .65, .15], [1.05, .08, 0.], [.85, .20, .50], [.02, -.02, .65],
        [.24, -.05, 1.5], [.60, -.30, .0], [.20, .04, 1.10], [.40, -.22, .50],
    ], index=ids, columns=factors)
    cov = pd.DataFrame([[.04, .01, .003], [.01, .0625, -.001], [.003, -.001, .01]],
                       index=factors, columns=factors)
    residual = pd.Series(.01, index=ids)
    model = qis.RiskModel(
        {date: beta @ cov @ beta.T + np.diag(residual)}, {date: beta},
        {date: cov}, {date: residual})
    holdings = tuple(qis.PortfolioHolding(
        key, name, weights[key] * 1e6, (qis.InstrumentLeg(qis.InstrumentType.DELTA_1, key, 1.),))
        for key, name in zip(ids, names))
    quotes = {key: qis.Underlying(key, 100., "USD", key, qis.ResponseBasis.REFERENCE)
              for key in ids}
    portfolio = qis.InstrumentPortfolio(holdings, quotes, model, date, date, "USD", 1e6, "NAV")
    specs, anchors, grids = [], {}, {}
    for factor, limit in (("Innovation", 20), ("Credit", 10)):
        axis = pd.Index(np.arange(-limit, limit + 1) / 100.)
        moves = dict(zip(("Decline", "Deep decline", "Rise"), [
            -limit / 200, -limit / 100, limit / 200]))
        shocks = {f"{factor} {label}": value for label, value in moves.items()}
        specs.append(qis.FactorExposureSpec(factor, factor, shocks, factor + " Rise", "Market"))
        anchors.update({label: {factor: move} for label, move in shocks.items()})
        grids[factor] = qis.StressScenarios(
            pd.DataFrame({factor: axis}, index=axis), mode=qis.ScenarioMode.CONDITIONAL,
            convention=qis.ShockConvention.SIMPLE)
    request = qis.StressScenarios(pd.DataFrame.from_dict(anchors, orient="index"),
                                  convention=qis.ShockConvention.SIMPLE)
    return qis.run_portfolio_stress_test(portfolio, request, factor_grids=grids), specs


def run_local(local: Locals = Locals.BOTH_FACTORS):
    """Write fresh offline examples below the configured C-local output root."""
    if local is not Locals.BOTH_FACTORS:
        raise ValueError(f"Unknown factor example {local}")
    output = Path(os.environ["AGENT_LOCAL_ROOT"]) / "outputs" / "factor_exposure"
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="synthetic_", dir=output))
    result, specs = _example()
    config = qis.FactorExposureReportConfig(
        portfolio_name="Diversified portfolio", write_previews=True,
        note="Synthetic example. Loadings and covariance are illustrative model inputs.")
    for spec in specs:
        exposure = qis.compute_factor_exposure(result, spec)
        paths = qis.generate_factor_exposure_report(exposure, folder / spec.factor, config)
        print(paths.pdf_path)
    return folder


if __name__ == "__main__":
    run_local(local=Locals.BOTH_FACTORS)
