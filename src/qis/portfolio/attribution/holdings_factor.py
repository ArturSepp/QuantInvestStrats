"""Holdings-based attribution with point-in-time loadings and supplied factor moves.

All contributions are in decimal return units. NAV differences are kept outside the
model residual so the independent reconciliation remains testable. No model is fitted.
"""
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass

import numpy as np
import pandas as pd

from qis.perfstats.config import ReturnTypes
from qis.portfolio.attribution.brinson import _link_effects
from qis.portfolio.risk.factor_model import LinearModel


@dataclass(frozen=True)
class AttributionBook:
    """One funded portfolio on a native holding grid.

    Attributes:
        nav: Net wealth levels including the opening baseline.
        opening_weights: Actual signed positions per unit of NAV on nav.index[:-1].
        instrument_pnl: Optional gross instrument P&L divided by opening NAV on
            nav.index[1:]. Includes any trading or timing effects within the interval.
        other_contributions: Optional named signed legs, e.g. funding or FX, on closes.
        costs: Optional named costs in positive debit units on closes. Pass costs and
            other legs only if excluded from instrument P&L. Names must be distinct.
    """

    nav: pd.Series
    opening_weights: pd.DataFrame
    _: KW_ONLY
    instrument_pnl: pd.DataFrame | None = None
    other_contributions: pd.DataFrame | None = None
    costs: pd.DataFrame | None = None


@dataclass(frozen=True)
class FactorAttributionLeg:
    """Portfolio, benchmark or portfolio-minus-benchmark attribution.

    Attributes:
        opening_weights: Signed weights on opening dates.
        exposures: Covered factor exposures on opening dates without rescaling.
        coverage: Opening gross weight, covered gross weight and fraction (NaN if flat).
        contributions: Close-dated effects, excluding any unexplained accounting gap.
        asset_contributions: Close-dated effects with (component, asset) columns.
        linked_increments: Sum down rows for cumulative effects relative to the baseline.
        linked_asset_increments: Corresponding linked effects for the asset matrix.
        returns: Actual net simple returns or their arithmetic active difference.
        gross_returns: Returns before the explicit costs.
        cumulative_returns: Net and gross cumulative returns or differences in wealth.
        nav_gap: Net return less the recognised components on each date.
    """

    opening_weights: pd.DataFrame
    exposures: pd.DataFrame
    coverage: pd.DataFrame
    contributions: pd.DataFrame
    asset_contributions: pd.DataFrame
    linked_increments: pd.DataFrame
    linked_asset_increments: pd.DataFrame
    returns: pd.Series
    gross_returns: pd.Series
    cumulative_returns: pd.DataFrame
    nav_gap: pd.Series

    @property
    def linked_nav_gap(self) -> pd.Series:
        """Cumulative net wealth less recognised effects at each endpoint."""
        return self.cumulative_returns.Net - self.linked_increments.sum(axis=1).cumsum()


@dataclass(frozen=True)
class HoldingsFactorAttribution:
    """Common model inputs and results for the supplied books.

    Attributes:
        portfolio: Absolute portfolio attribution.
        benchmark: Optional absolute benchmark attribution.
        active: Optional active attribution linked by the Frongello recurrence.
        snapshot_cutoffs: Selected fit cutoff for each opening, NaT before first release.
        snapshot_releases: Corresponding release timestamps on the opening grid.
        factor_returns: Realised factor moves on closing dates, in the supplied units.
        factor_units: Per-factor unit labels from the model.
        currency: Common reference currency.
        model_return_type: Asset return coordinate, simple or log.
        cash_returns: Optional simple cash returns used to form excess returns.
        specific_returns: Unweighted model residuals by asset, NaN outside coverage.
        exclusions: Reason for each uncovered asset at each close, empty if covered.
    """

    portfolio: FactorAttributionLeg
    benchmark: FactorAttributionLeg | None
    active: FactorAttributionLeg | None
    snapshot_cutoffs: pd.Series
    snapshot_releases: pd.Series
    factor_returns: pd.DataFrame
    factor_units: dict[str, str]
    currency: str
    model_return_type: ReturnTypes
    cash_returns: pd.Series | None
    specific_returns: pd.DataFrame
    exclusions: pd.DataFrame


_BRIDGE = ('Specific', 'Cash', 'Log to simple', 'Outside model', 'Trading and timing')


def _panel(data: pd.DataFrame, dates: pd.Index, label: str,
           *, allow_missing: bool = False) -> pd.DataFrame:
    if not data.index.equals(dates) or not data.columns.is_unique or data.columns.hasnans:
        raise ValueError(f'{label} needs aligned dates and unique, nonmissing columns')
    data = data.astype(float)
    if np.isinf(data).any().any() or (not allow_missing and data.isna().any().any()):
        raise ValueError(f'{label} has invalid or missing values')
    return data


def _opening_loadings(loadings, available_at, openings, assets, factors):
    """Select whole snapshots by latest eligible cutoff, including out-of-order releases."""
    if not loadings or set(loadings) != set(available_at):
        raise ValueError('Supply a release time for every loading cutoff')
    snapshots = {}
    for cutoff, matrix in loadings.items():
        release = available_at[cutoff]
        for date in (cutoff, release):
            if not isinstance(date, pd.Timestamp) or str(date.tz) != str(openings.tz):
                raise ValueError('Cutoff and release timestamps must match the grid timezone')
        if not matrix.index.is_unique or matrix.index.hasnans or set(matrix) != set(factors):
            raise ValueError('Loading snapshots require unique assets and matching factors')
        snapshots[cutoff] = _panel(matrix, matrix.index, 'Loadings', allow_missing=True).reindex(
            index=assets, columns=factors).to_numpy()

    # A late release of an older vintage must never displace a more recent fit.
    events = sorted((max(cut, available_at[cut]), cut) for cut in snapshots)
    chosen = []
    latest = pd.NaT
    j = 0
    for date in openings:
        while j < len(events) and events[j][0] <= date:
            if pd.isna(latest) or events[j][1] > latest:
                latest = events[j][1]
            j += 1
        chosen.append(latest)
    cutoffs = pd.Series(chosen, index=openings, name='Cutoff')
    releases = pd.Series([available_at.get(c, pd.NaT) for c in chosen],
                         index=openings, name='Released')
    empty = np.full((len(assets), len(factors)), np.nan)
    cube = np.stack([snapshots.get(c, empty) for c in chosen])
    betas = {k: pd.DataFrame(cube[:, :, j], index=openings, columns=assets)
             for j, k in enumerate(factors)}
    return betas, cutoffs, releases


def _components(returns, moves, betas, cutoffs, model_return_type, cash_returns):
    """Construct unweighted model effects, leaving unsupported observations missing."""
    if model_return_type not in (ReturnTypes.LOG, ReturnTypes.RELATIVE):
        raise ValueError('Model asset returns require LOG or RELATIVE')
    log = model_return_type == ReturnTypes.LOG
    cash = pd.Series(0., index=returns.index) if cash_returns is None else cash_returns
    if (not cash.index.equals(returns.index) or cash.isna().any()
            or not np.isfinite(cash).all()):
        raise ValueError('Cash returns must be finite on closing dates')
    cash = cash.astype(float)
    if log and ((returns <= -1).any().any() or (cash <= -1).any()):
        raise ValueError('Log returns require asset and cash returns above -100%')
    total = np.log1p(returns) if log else returns
    funding = np.log1p(cash) if log else cash
    response = total.sub(funding, axis=0)
    reasons = pd.DataFrame('', index=returns.index, columns=returns.columns)
    effects = {}
    for factor, panel in betas.items():
        opening = panel.set_axis(returns.index)
        reasons = reasons.mask(opening.isna(), 'Missing loading')
        effects[factor] = opening.mul(moves[factor], axis=0)
    reasons.loc[moves.isna().any(axis=1)] = 'Missing factor move'
    reasons.loc[cutoffs.isna().to_numpy()] = 'No released snapshot'
    reasons = reasons.mask(returns.isna(), 'Missing asset return')
    covered = reasons.eq('')
    specific = (response - sum(effects.values())).where(covered)
    effects['Specific'] = specific
    effects['Cash'] = pd.DataFrame(
        np.broadcast_to(funding.to_numpy()[:, None], returns.shape),
        index=returns.index, columns=returns.columns)
    effects['Log to simple'] = returns - total
    return effects, reasons


def _ledger(book, closes, reserved):
    other = pd.DataFrame(index=closes) if book.other_contributions is None else _panel(
        book.other_contributions, closes, 'Other contributions')
    costs = pd.DataFrame(index=closes) if book.costs is None else _panel(
        book.costs, closes, 'Costs')
    if (costs < 0).any().any():
        raise ValueError('Supply costs as positive debits')
    if set(other).intersection(costs) or reserved.intersection(set(other) | set(costs)):
        raise ValueError('Ledger names must be distinct from factors and reconciliation rows')
    return pd.concat([other, -costs], axis=1, sort=True), costs.sum(axis=1)


def _instrument_effects(book, weights, returns, covered, effects):
    held = weights.set_axis(returns.index)
    implied = (held * returns).where(held.ne(0), 0.)
    actual = implied
    if book.instrument_pnl is not None:
        actual = _panel(book.instrument_pnl, returns.index, 'Instrument P&L')
        if not actual.columns.isin(held.columns).all():
            raise ValueError('Instrument P&L requires an opening weight column for each asset')
        if held.loc[:, ~held.columns.isin(actual.columns)].ne(0).any().any():
            raise ValueError('Held asset missing from instrument P&L')
        actual = actual.reindex(columns=held.columns, fill_value=0.)
    if actual.isna().any().any():
        raise ValueError('Missing held asset return requires observed instrument P&L')
    parts = {name: held * data.where(covered, 0.) for name, data in effects.items()}
    parts['Outside model'] = actual.where(~covered, 0.)
    parts['Trading and timing'] = (actual - implied).where(covered, 0.)
    return pd.concat(parts, axis=1, names=['component', 'asset'], sort=True)


def _make_leg(weights, model, covered, matrix, contributions, net, gross, cumulative,
              strategy_returns, benchmark_returns):
    """Link known contributions only. A discrepancy stays visible even after linking."""
    eligible = weights.where(covered.set_axis(weights.index), 0.)
    exposures = model.compute_agg_factor_exposures(eligible)
    total = weights.abs().sum(axis=1)
    included = eligible.abs().sum(axis=1)
    coverage = pd.DataFrame({'Gross weight': total, 'Covered gross weight': included,
                             'Covered fraction': included / total.where(total.ne(0))})
    return FactorAttributionLeg(
        opening_weights=weights, exposures=exposures, coverage=coverage,
        asset_contributions=matrix, contributions=contributions,
        linked_increments=_link_effects(contributions, strategy_returns, benchmark_returns),
        linked_asset_increments=_link_effects(matrix, strategy_returns, benchmark_returns),
        returns=net, gross_returns=gross, cumulative_returns=cumulative,
        nav_gap=net - contributions.sum(axis=1, skipna=False))


def compute_holdings_factor_attribution(
        portfolio: AttributionBook, *, asset_returns: pd.DataFrame,
        factor_returns: pd.DataFrame, loadings: Mapping[pd.Timestamp, pd.DataFrame],
        available_at: Mapping[pd.Timestamp, pd.Timestamp], factor_units: Mapping[str, str],
        currency: str, model_return_type: ReturnTypes,
        cash_returns: pd.Series | None = None, benchmark: AttributionBook | None = None,
) -> HoldingsFactorAttribution:
    """Attribute portfolio and optional benchmark returns to a common supplied model.

    For each native interval use the most recent cutoff released by its opening.
    A factor earns opening weight times loading times its subsequent move. Specific
    return includes any intercept. Missing model data put the entire affected asset
    outside the model. Unknown held P&L raises rather than being inferred from NAV.
    Absolute effects use beginning wealth. Active effects use Frongello linking
    after subtraction, so active wealth equals the difference of the two rebased NAVs.

    Args:
        portfolio: Actual opening positions, net wealth and any additional accounting legs.
        asset_returns: Simple total returns by asset on the interval closing dates.
        factor_returns: Realised factor moves on those dates, transformed as in the fit.
            For levels use qis.perfstats.returns.to_factor_returns before attribution.
        loadings: Cutoff timestamps mapped to asset-by-factor loading matrices.
        available_at: First release timestamp for each cutoff. Supply the cutoff itself
            only when the fit was already available then.
        factor_units: Exact factor-to-unit labels, e.g. log return or yield change in bp.
            The caller supplies moves and loadings on mutually consistent scales.
        currency: Common reference currency of returns, NAVs and model.
        model_return_type: LOG or RELATIVE for the model response.
        cash_returns: Simple cash returns on closing dates for an excess model. For LOG
            subtract log(1 + cash) from log(1 + asset). Omit for total-return models.
        benchmark: Optional comparison portfolio on exactly the same grid.

    Returns:
        Dated model diagnostics, asset and aggregate contributions and linked increments.
        The gap between observed NAV returns and known effects is reported separately.
    """
    dates = portfolio.nav.index
    if (not isinstance(dates, pd.DatetimeIndex) or len(dates) < 2 or dates.hasnans
            or not dates.is_unique or not dates.is_monotonic_increasing):
        raise ValueError('Require a baseline and unique, increasing NAV dates')
    starts, ends = dates[:-1], dates[1:]
    moves = _panel(factor_returns, ends, 'Factor moves', allow_missing=True)
    if (moves.empty or set(factor_units) != set(moves)
            or any(not isinstance(u, str) or not u.strip() for u in factor_units.values())
            or not currency.strip() or set(moves).intersection(_BRIDGE)):
        raise ValueError('Require distinct factors, matching units and a reference currency')
    assets = portfolio.opening_weights.columns
    if benchmark is not None:
        assets = assets.union(benchmark.opening_weights.columns, sort=False)
        for left, right in ((portfolio, benchmark), (benchmark, portfolio)):
            if (left.costs is not None and right.other_contributions is not None
                    and set(left.costs).intersection(right.other_contributions)):
                raise ValueError('Use the same cost classification in both books')
    if assets.empty or not assets.is_unique:
        raise ValueError('Require unique opening asset identifiers')
    returns = _panel(asset_returns, ends, 'Asset returns', allow_missing=True).reindex(
        columns=assets)
    betas, cutoffs, releases = _opening_loadings(
        loadings, available_at, starts, assets, moves.columns)
    model = LinearModel(x=moves, y=returns, loadings=betas)
    effects, reasons = _components(returns, moves, betas, cutoffs, model_return_type, cash_returns)
    covered = reasons.eq('')

    def absolute(book: AttributionBook) -> FactorAttributionLeg:
        if (not book.nav.index.equals(dates) or book.nav.isna().any()
                or not np.isfinite(book.nav).all()
                or (book.nav <= 0).any()):
            raise ValueError('Both NAVs must be positive and finite on the same grid')
        weights = _panel(book.opening_weights, starts, 'Opening weights').reindex(
            columns=assets, fill_value=0.)
        matrix = _instrument_effects(book, weights, returns, covered, effects)
        extra, debits = _ledger(book, ends, set(moves) | set(_BRIDGE))
        by_component = matrix.T.groupby(level='component', sort=False).sum().T
        contributions = pd.concat([by_component, extra], axis=1, sort=True)
        nav = book.nav.astype(float)
        net = nav.pct_change(fill_method=None).iloc[1:]
        gross = net + debits
        cumulative = pd.DataFrame({'Net': nav.iloc[1:] / nav.iloc[0] - 1.,
                                   'Gross': (1. + gross).cumprod() - 1.})
        # A zero benchmark reduces the same recurrence to prior-wealth linking.
        return _make_leg(weights, model, covered, matrix, contributions, net, gross,
                         cumulative, net, pd.Series(0., index=ends))

    p = absolute(portfolio)
    b = active = None
    if benchmark is not None:
        b = absolute(benchmark)
        active = _make_leg(
            p.opening_weights - b.opening_weights, model, covered,
            p.asset_contributions - b.asset_contributions,
            p.contributions.subtract(b.contributions, fill_value=0.).reindex(
                columns=p.contributions.columns.union(b.contributions.columns, sort=False)),
            p.returns - b.returns, p.gross_returns - b.gross_returns,
            p.cumulative_returns - b.cumulative_returns, p.returns, b.returns)
    return HoldingsFactorAttribution(
        portfolio=p, benchmark=b, active=active, snapshot_cutoffs=cutoffs,
        snapshot_releases=releases, factor_returns=moves, factor_units=dict(factor_units),
        currency=currency, model_return_type=model_return_type, cash_returns=cash_returns,
        specific_returns=effects['Specific'], exclusions=reasons)
