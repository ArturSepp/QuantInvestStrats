"""Selected-factor attribution from detached portfolio stress valuations."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from qis.portfolio.risk.stress_testing import conditional_factor_shock
from qis.portfolio.stress.analytics import PortfolioStressResult
from qis.portfolio.stress.instruments import InstrumentType, ResponseBasis
from qis.utils.np_ops import covar_to_corr


_TOL = 1e-12


@dataclass(frozen=True)
class FactorExposureSpec:
    """Choose a single factor from a full stress model.

    Attributes:
        factor: Atomic log-return factor key.
        grid_key: Key of its conditional simple-return grid.
        shocks: Ordered scenario IDs mapped to decimal simple returns.
        headline: Key of the shock shown alongside the beta decomposition.
        channel_factor: Optional distinct factor to separate from other indirect effects.
    """

    factor: str
    grid_key: str
    shocks: Mapping[str, float]
    headline: str
    channel_factor: str | None = None

    def __post_init__(self):
        """Copy the selection and reject ambiguous or invalid shock specifications."""
        keys = [self.factor, self.grid_key, self.headline, *self.shocks]
        if self.channel_factor is not None:
            keys.append(self.channel_factor)
        if any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ValueError("Expected nonempty factor, grid and scenario names")
        if self.channel_factor == self.factor:
            raise ValueError("The channel and target factor must differ")
        if (not self.shocks or self.headline not in self.shocks
                or len(set(self.shocks)) != len(self.shocks)):
            raise ValueError("Specify unique scenario IDs including the headline")
        shocks = {}
        for key, value in self.shocks.items():
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (float, int, np.integer, np.floating))
                    or not np.isfinite(value) or value <= -1):
                raise ValueError("Simple returns must be finite and greater than -100%")
            shocks[key] = float(value)
        object.__setattr__(self, "shocks", MappingProxyType(shocks))


def _finite(data, name):
    """Reject missing labelled numerical inputs before arithmetic can skip them."""
    if not np.isfinite(np.asarray(data, dtype=float)).all():
        raise ValueError(f"Missing or nonfinite {name}")
    return data


def _align(frame, rows, cols, name, *, subset=False):
    """Select by label and fail on duplicates, missing labels and unexpected axes."""
    if (not frame.index.is_unique or not frame.columns.is_unique
            or not rows.isin(frame.index).all() or not cols.isin(frame.columns).all()
            or (not subset and frame.shape != (len(rows), len(cols)))):
        raise ValueError(f"Inconsistent or duplicate labels in {name}")
    return _finite(frame.loc[rows, cols], name)


def _error(actual, expected, label):
    """Return the maximum absolute reconciliation residual or reject a mismatch."""
    delta = np.asarray(actual) - np.asarray(expected)
    error = float(np.max(np.abs(delta)))
    if not np.isfinite(error) or error > _TOL:
        raise ValueError(f"Inconsistent {label} (absolute error {error:g})")
    return error


def _responses(result):
    """Map each funded mark to exactly one reference-currency response."""
    terms = result.leg_terms
    marks = result.positions["observed_mtm"]
    ids = marks.index
    if (not result.metadata["all_funded"] or marks.empty or not ids.is_unique
            or ids.hasnans or not np.isfinite(marks).all() or marks.eq(0).any()
            or len(terms) != len(ids) or not terms.holding_id.is_unique
            or not terms.holding_id.isin(ids).all()
            or not terms.type.eq(InstrumentType.DELTA_1.value).all()
            or not terms.response_basis.eq(ResponseBasis.REFERENCE.value).all()
            or terms.response_id.isna().any()):
        raise ValueError("Require funded nonzero marks with one reference response per holding")
    response = terms.set_index("holding_id").response_id.reindex(ids)
    names = result.factor_loadings.index
    if not names.is_unique or not response.isin(names).all():
        raise ValueError("Missing or duplicate response")
    jac = _align(result.response_jacobian, ids, names, "response Jacobian")
    expected = np.zeros_like(jac, dtype=float)
    expected[np.arange(len(ids)), names.get_indexer(response)] = marks
    _error(jac, expected, "response Jacobian")
    return response


def _projection(result, spec):
    """Validate the model units and return the one-anchor conditional slopes."""
    cov = result.factor_covariance
    meta = result.metadata
    kinds = meta.get("factor_return_types", {})
    if kinds and (set(kinds) != set(cov.index) or any(k != "LOG" for k in kinds.values())):
        raise ValueError("Factor exposure requires an all-log model")
    if (spec.factor not in cov.index or not cov.index.is_unique
            or not cov.columns.is_unique or not cov.index.equals(cov.columns)
            or (spec.channel_factor is not None and spec.channel_factor not in cov.index)):
        raise ValueError("Unknown factor or invalid covariance axes")
    for key in ("horizon_years", "reporting_denominator"):
        if not np.isfinite(meta[key]) or meta[key] <= 0:
            raise ValueError(f"Positive {key} required")
    if not cov.at[spec.factor, spec.factor] > 0:
        raise ValueError("Positive target variance required")
    slopes = conditional_factor_shock(cov, {spec.factor: 1.0})
    _error(slopes[spec.factor], 1.0, "target anchor")
    return slopes


def _batch(value, summary, shocks, slopes, marks, denominator, name):
    """Validate actual vectors, signed P&L and returns for a labelled scenario batch."""
    index = shocks.index
    vectors = _align(value.factor_log_shocks, index, slopes.index, name, subset=True)
    if len(value.factor_log_shocks.columns) != len(slopes):
        raise ValueError(f"Unexpected factors in {name}")
    _error(vectors, np.outer(np.log1p(shocks), slopes), f"{name} vectors")
    pnl = _align(value.pnl, index, marks.index, name, subset=True)
    if len(value.pnl.columns) != len(marks):
        raise ValueError(f"Unexpected holdings in {name}")
    returns = _align(summary, index, pd.Index(["portfolio_return"]), name,
                     subset=True).portfolio_return
    _error(pnl.sum(axis=1) / denominator, returns, f"{name} returns")
    return pnl, returns


def _validate_selection(result, spec):
    """Return aligned responses, slopes, revaluations and a verified conditional grid."""
    slopes = _projection(result, spec)
    response = _responses(result)
    marks = result.positions.observed_mtm
    denom = result.metadata["reporting_denominator"]
    shocks = pd.Series(dict(spec.shocks), name="factor_return")
    grid_key = spec.grid_key
    if (not result.grid_metadata.index.is_unique or grid_key not in result.grid_metadata.index
            or grid_key not in result.grid_summaries or grid_key not in result.grids):
        raise ValueError("Missing or duplicate conditional grid")
    meta = result.grid_metadata.loc[grid_key]
    if (meta.bump_convention != "simple" or meta.completion != "conditional"
            or meta.requested_keys != spec.factor or meta.expanded_factors != spec.factor
            or not result.metadata["risk_bands_enabled"]):
        raise ValueError("Require a conditional simple-return grid for the target with bands")
    grid = result.grid_summaries[grid_key].copy(deep=True)
    axis = grid.index
    required = {"portfolio_return", "lower_1sigma", "upper_1sigma", "conditional_vol_horizon"}
    if (not grid.columns.is_unique or not required.issubset(grid)
            or not pd.api.types.is_numeric_dtype(axis) or not axis.is_unique
            or len(axis) < 2 or not axis.is_monotonic_increasing or not np.isfinite(axis).all()
            or axis.min() <= -1 or not result.grids[grid_key].pnl.index.equals(axis)
            or not result.grids[grid_key].factor_log_shocks.index.equals(axis)):
        raise ValueError("Invalid conditional grid or missing bounds")
    _finite(grid[list(required)], "grid")
    sigma = grid.conditional_vol_horizon
    if (sigma < 0).any():
        raise ValueError("Invalid grid volatility")
    _error(grid.lower_1sigma, grid.portfolio_return - sigma, "lower grid band")
    _error(grid.upper_1sigma, grid.portfolio_return + sigma, "upper grid band")
    _batch(result.grids[grid_key], grid, axis.to_series(), slopes, marks, denom, "grid")
    matches = np.isclose(np.asarray(shocks)[:, None], np.asarray(axis), rtol=0, atol=_TOL)
    if not (matches.sum(axis=1) == 1).all():
        raise ValueError("Each selected shock needs one matching grid point")
    points = matches.argmax(axis=1)
    fixed = slopes * 0.0
    fixed.loc[spec.factor] = 1.0
    scenarios = shocks.to_frame()
    pnls = {}
    for view, label, vector in (("independent", "fixed", fixed),
                                ("conditional", "conditional", slopes)):
        if view not in result.valuations or view not in result.summaries:
            raise ValueError(f"Missing {view} scenario valuations")
        pnls[label], scenarios[label] = _batch(
            result.valuations[view], result.summaries[view], shocks, vector, marks, denom, view)
    error = _error(grid.portfolio_return.iloc[points], scenarios.conditional, "grid shocks")
    _error(result.grids[grid_key].pnl.loc[:, marks.index].iloc[points] / denom,
           pnls["conditional"] / denom, "grid holding P&L")
    return response, slopes, grid, scenarios, pnls, error


@dataclass(frozen=True)
class FactorExposureResult:
    """Independent snapshot of the selected factor. Treat the copied tables as read-only.

    Attributes:
        spec: Immutable factor and scenario selection.
        portfolio: Signed contribution totals, headline decimal returns and variance share.
        channel: Optional unit channel comparison in the same coordinates.
        holdings: Holding IDs with signed contributions and per-unit fields prefixed ``unit_``.
        comoves: Local slopes and correlations indexed by factor.
        scenarios: Decimal shock and two exact portfolio returns by scenario ID.
        holding_scenarios: Currency P&L and unit returns by scenario and holding ID.
        grid: Conditional revaluation and bounds indexed by simple factor return.
        checks: Absolute arithmetic errors, plus the separate grid curvature diagnostic.
        metadata: Selected conventions and dates, without consumer-specific provenance.
    """

    spec: FactorExposureSpec
    portfolio: pd.Series
    channel: pd.Series | None
    holdings: pd.DataFrame
    comoves: pd.DataFrame
    scenarios: pd.DataFrame
    holding_scenarios: pd.DataFrame
    grid: pd.DataFrame
    checks: Mapping[str, float]
    metadata: Mapping[str, object]


def _project(exposures, slopes, spec):
    """Split exposures into disjoint components before projecting their sum."""
    terms = exposures.mul(slopes, axis="columns")
    selected = [spec.factor]
    parts = pd.DataFrame({"direct": terms[spec.factor]})
    if spec.channel_factor is not None:
        selected.append(spec.channel_factor)
        parts["via_channel"] = terms[spec.channel_factor]
    parts["other"] = terms.drop(columns=selected).sum(axis=1)
    parts["total"] = exposures @ slopes
    return parts


def _share(beta, variance, vol):
    """Return squared model correlation on one consistent annual basis."""
    if not np.all(np.isfinite(vol)) or np.any(vol <= 0):
        raise ValueError("Positive factor-model volatility required")
    share = beta ** 2 * variance / vol ** 2
    if not np.all(np.isfinite(share)) or np.any(share > 1 + _TOL):
        raise ValueError("Invalid model variance share")
    return np.minimum(share, 1.0)


def compute_factor_exposure(
    result: PortfolioStressResult, spec: FactorExposureSpec,
) -> FactorExposureResult:
    """Explain one factor using a completed stress valuation and its full covariance.

    Args:
        result: Funded reference-response portfolio with independent and conditional
            scenarios and a conditional simple-return grid with risk bands.
        spec: Explicit mapping from selected scenario IDs to target returns.

    Returns:
        Detached unrounded data. Holding contributions use the original denominator.

    Raises:
        ValueError: The supplied result cannot support the requested decomposition.
    """
    response, slopes, grid, scenarios, pnls, grid_error = _validate_selection(result, spec)
    ids = response.index
    marks = result.positions.observed_mtm
    cov = result.factor_covariance
    variance = cov.at[spec.factor, spec.factor]
    denom = result.metadata["reporting_denominator"]
    diag = result.report_diagnostics
    loads = _align(result.factor_loadings, result.factor_loadings.index, slopes.index,
                   "response loadings").loc[response].set_axis(ids)
    contribution = _align(result.holding_factor_exposures, ids, slopes.index,
                          "holding exposures") / denom
    weights = marks / denom
    _error(contribution, loads.mul(weights, axis=0), "signed holding exposures")
    unit = _project(loads, slopes, spec)
    parts = _project(contribution, slopes, spec)
    portfolio = parts.sum().rename("Portfolio")
    betas = result.factor_betas
    if not betas.index.is_unique or set(betas.index) != set(slopes.index):
        raise ValueError("Inconsistent portfolio factors")
    _error(contribution.sum(), betas.loc[slopes.index], "portfolio factors")
    checks = {
        "holding_parts": _error(parts.drop(columns="total").sum(axis=1),
                                parts.total, "holding parts"),
        "holding_units": _error(unit.mul(weights, axis=0), parts, "holding units"),
        "portfolio_parts": _error(portfolio.drop("total").sum(), portfolio.total,
                                  "portfolio parts"),
        "portfolio_beta": _error(betas @ slopes, portfolio.total, "portfolio beta"),
        "grid_shocks": grid_error,
    }
    regressions = diag.get("Grid polynomial regressions")
    if regressions is not None and spec.grid_key in regressions.index:
        slope = regressions.at[spec.grid_key, "linear"]
        checks["grid_linear"] = float(abs(_finite(slope, "grid slope") - portfolio.total))
    risk = diag["Unit response risk"]["Model total vol"]
    if not risk.index.is_unique or not response.isin(risk.index).all():
        raise ValueError("Missing or duplicate unit risk")
    unit["variance_share"] = _share(unit.total, variance, risk.loc[response].set_axis(ids))
    portfolio["variance_share"] = _share(
        portfolio.total, variance, result.risk["annual_factor_model_vol"])
    scenario_index = pd.MultiIndex.from_product(
        [scenarios.index, ids], names=["scenario", "holding_id"])
    holding_scenarios = pd.DataFrame(index=scenario_index)
    for key, pnl in pnls.items():
        returns = pnl.div(marks, axis=1)
        holding_scenarios[key + "_pnl"] = pnl.to_numpy().ravel()
        holding_scenarios[key + "_return"] = returns.to_numpy().ravel()
        unit[key] = returns.loc[spec.headline]
        portfolio[key] = scenarios.at[spec.headline, key]
    holdings = pd.DataFrame({"name": result.positions["name"], "response_id": response,
                             "observed_mtm": marks, "weight": weights})
    holdings = holdings.join(parts).join(unit.add_prefix("unit_"))
    holdings.index = holdings.index.rename("holding_id")
    grid.index = grid.index.rename("factor_return")
    scenarios.index = scenarios.index.rename("scenario")
    comoves = pd.DataFrame({"co_move": slopes, "correlation": covar_to_corr(cov)[spec.factor]})
    channel = None
    if spec.channel_factor is not None:
        key = spec.channel_factor
        if cov.at[key, key] <= 0:
            raise ValueError("Positive channel variance required")
        shock = result.valuations["conditional"].factor_log_shocks.at[spec.headline, key]
        channel = pd.Series({"direct": 0., "via_channel": slopes[key], "other": 0.,
                             "total": slopes[key], "variance_share": comoves.at[
                                 key, "correlation"] ** 2, "fixed": 0.,
                             "conditional": np.expm1(shock)}, name=key)
        _finite(channel, "channel")
    metadata = {key: result.metadata[key] for key in (
        "risk_date", "valuation_date", "reference_currency", "reporting_denominator",
        "denominator_label", "horizon_years")}
    return FactorExposureResult(
        spec, portfolio, channel, holdings, comoves, scenarios, holding_scenarios,
        grid, MappingProxyType(checks), MappingProxyType(metadata))
