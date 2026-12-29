"""Align explicit books and existing QIS attribution engines on one native grid."""
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from qis.portfolio.attribution.brinson import _link_effects, compute_brinson_attribution_table
from qis.portfolio.attribution.group_exposures import resolve_group_partition
from qis.portfolio.attribution.holdings_factor import (
    AttributionBook, HoldingsFactorAttribution, _ledger, _panel,
)
from qis.utils.regression import estimate_hac_regression


_METHODS = ('holdings', 'brinson', 'regression', 'factors')


@dataclass(frozen=True)
class ReturnAttribution:
    """Native and linked return tables with an explicit display order.

    Attributes:
        navs: Named levels including the baseline, portfolio first.
        currency: Common currency of the NAVs and booked contributions.
        methods: Selected methods in reporting order.
        tables: Decimal data for each selected method.
        groups: Asset labels for the holdings-based factor pages.
        model: Optional supplied attribution with point-in-time loadings.
        model_name: Display label for this model.
    """

    navs: pd.DataFrame
    currency: str
    methods: tuple[str, ...]
    tables: dict[str, pd.DataFrame]
    groups: pd.Series | None
    model: HoldingsFactorAttribution | None
    model_name: str


def _levels(book):
    nav = book.nav if isinstance(book, AttributionBook) else book
    if (not isinstance(nav, pd.Series) or not isinstance(nav.name, str) or not nav.name
            or not isinstance(nav.index, pd.DatetimeIndex) or not nav.index.is_unique
            or not nav.index.is_monotonic_increasing or len(nav) < 2 or nav.isna().any()
            or not np.isfinite(nav).all() or nav.le(0).any()):
        raise ValueError('Require positive named NAV levels with a baseline and ordered dates')
    return nav


def _book(book, dates):
    if not isinstance(book, AttributionBook) or book.instrument_pnl is None:
        raise ValueError('Require actual opening weights and gross instrument P&L per opening NAV')
    weights = _panel(book.opening_weights, dates[:-1], 'Opening weights')
    pnl = _panel(book.instrument_pnl, dates[1:], 'Instrument P&L')
    if weights.empty or set(pnl) != set(weights):
        raise ValueError('Supply the same instruments for gross P&L and opening weights')
    other, _ = _ledger(book, dates[1:], set(weights))
    return weights.set_axis(dates[1:]), pnl[weights.columns], other


def _paths(p, b, components, increments):
    """Keep the discrepancy observable on both the native and the linked basis."""
    target = p - b
    cumulative = (1+p).cumprod() - (1+b).cumprod()
    return pd.DataFrame({'Portfolio': p, 'Benchmark': b, 'Target': target,
                         'Gap': target - components.sum(axis=1), 'Cumulative': cumulative,
                         'Linked gap': cumulative - increments.sum(axis=1).cumsum()})


def _holdings(books, partition, p, b):
    weights, pnl, ledger = books[0]
    tables = {}
    for role, (w, pnl_i, extra), returns in zip(
            ('Portfolio', 'Benchmark'), books, (p, b)):
        data = pd.concat([pnl_i, extra], axis=1, sort=True)
        linked = _link_effects(data, returns, returns*0.)
        tables[role+' contributions'] = data
        tables[role+' increments'] = linked
        tables[role+' returns'] = _paths(returns, returns*0., data, linked)
        tables[role+' weights'] = w
    if len(books) == 2:
        weights, pnl, ledger = [a.subtract(z, fill_value=0.) for a, z in zip(*books)]
    if set(pnl).intersection(ledger):
        raise ValueError('Ledger names must be distinct from both instrument sets')
    data = pd.concat([pnl, ledger], axis=1, sort=True)
    linked = _link_effects(data, p, b)
    tables.update({'contributions': data, 'increments': linked,
                   'returns': _paths(p, b, data, linked),
                   'positions': pd.DataFrame({'Weight': weights.mean(),
                                              'Contribution': linked[pnl.columns].sum()}),
                   'ledger': linked[ledger.columns]})
    if partition is not None:
        tables['groups'] = partition.T.dot(tables['positions'])
    return tables


def _brinson(books, partition, separate):
    (pw, pp, _), (bw, bp, _) = books
    options = dict(strategy_pnl=pp, benchmark_pnl=bp, strategy_weights=pw, benchmark_weights=bw,
                   lookthrough_matrix=partition, is_exclude_interaction_term=not separate)
    totals, linked, allocation, selection, interaction = compute_brinson_attribution_table(
        **options)
    native = compute_brinson_attribution_table(**options, is_linked=False)[1]
    zero = {}
    for label, weights, pnl in [('Portfolio', pw, pp), ('Benchmark', bw, bp)]:
        mapping = partition.loc[weights.columns]
        zero[label] = weights.dot(mapping).eq(0) & pnl.dot(mapping).ne(0)
    return {'contributions': native, 'increments': linked, 'summary': totals,
            'allocation': allocation, 'selection': selection, 'interaction': interaction,
            'zero weight with pnl': pd.concat(zero, axis=1, sort=True),
            'returns': _paths(pp.sum(axis=1), bp.sum(axis=1), native, linked)}


def _regression(p, b, factors, units, span, hac_lags, cash):
    if factors is None or factors.empty or 'Residual' in factors:
        raise ValueError('Supply factor moves with unique names excluding Residual and Intercept')
    x = _panel(factors, p.index, 'Factor moves')
    if (not units or set(units) != set(x)
            or any(not isinstance(v, str) or not v.strip() for v in units.values())):
        raise ValueError('Declare a unit for every factor')
    y = p - b
    if cash is not None:
        if 'Cash' in x:
            raise ValueError('Reserve Cash for the cash add-back')
        cash = _panel(cash.to_frame(), p.index, 'Cash returns').iloc[:, 0]
        y = y - cash
    fit = estimate_hac_regression(y, x, span=span, hac_lags=hac_lags)
    coef = pd.DataFrame({'Estimate': fit.coefficients.iloc[:, 0],
                         'Lower': fit.confidence_lower.iloc[:, 0],
                         'Upper': fit.confidence_upper.iloc[:, 0],
                         'Unit': {'Intercept': 'per interval', **units}})
    data = x.mul(coef.Estimate.loc[x.columns], axis=1)
    data['Intercept'] = coef.Estimate.iloc[0]
    data['Residual'] = y - data.sum(axis=1)
    if cash is not None:
        data['Cash'] = cash
    linked = _link_effects(data, p, b)
    stats = pd.DataFrame([{'N': fit.nobs, 'Effective N': fit.effective_nobs,
                           'Span': fit.span, 'HAC lags': fit.hac_lags,
                           'R squared': fit.r_squared.iloc[0]}])
    return {'coefficients': coef, 'fit': stats, 'moves': x, 'contributions': data,
            'increments': linked, 'returns': _paths(p, b, data, linked)}


def _check_model(model, navs, books, currency):
    if model is None or (model.benchmark is None) != (len(navs.columns) == 1):
        raise ValueError('Supply holdings_factor with the same portfolio and benchmark legs')
    if model.currency != currency:
        raise ValueError('Factor attribution currency must match the NAV currency')
    for i, leg in enumerate((model.portfolio, model.benchmark)[:len(navs.columns)]):
        if (not leg.opening_weights.index.equals(navs.index[:-1])
                or not leg.returns.index.equals(navs.index[1:])
                or not np.allclose(leg.returns, navs.iloc[:, i].pct_change().iloc[1:],
                                   atol=1e-12, rtol=1e-10)):
            raise ValueError('Factor attribution NAV dates and returns must match')
        if books:
            w, pnl, other = books[i]
            observed = leg.asset_contributions.T.groupby(level='asset').sum().T
            for actual, expected in [(leg.opening_weights, w), (observed, pnl)]:
                if (not expected.columns.isin(actual.columns).all()
                        or not np.allclose(actual, expected.reindex(
                            columns=actual.columns, fill_value=0.), atol=1e-12, rtol=1e-10)):
                    raise ValueError('Factor attribution weights and instrument P&L must match')
            extra = leg.contributions.drop(columns=leg.asset_contributions.columns.unique(
                'component'))
            if set(extra) != set(other) or not np.allclose(
                    extra, other[extra.columns], atol=1e-12, rtol=1e-10):
                raise ValueError('Factor attribution ledger must match')


def compute_return_attribution(
        portfolio: pd.Series | AttributionBook, *, methods: Sequence[str], currency: str,
        benchmark: pd.Series | AttributionBook | None = None, groups: pd.Series | None = None,
        lookthrough_matrix: pd.DataFrame | None = None, separate_interaction: bool = True,
        factors: pd.DataFrame | None = None, factor_units: dict[str, str] | None = None,
        span: float | None = 36, hac_lags: int = 3, cash_returns: pd.Series | None = None,
        holdings_factor: HoldingsFactorAttribution | None = None, model_name: str = 'Factor model',
) -> ReturnAttribution:
    """Prepare a selected subset of four return explanations without refitting supplied loadings.

    Args:
        portfolio: Named net NAV including baseline, or a book with this NAV. For holdings
            and Brinson supply the book with explicit gross instrument contributions.
        methods: Nonempty subset of holdings, brinson, regression and factors.
        currency: Common reporting currency.
        benchmark: Matching named levels or book. Selects active attribution.
        groups: Static instrument classification. Required for Brinson unless fully mapped.
        lookthrough_matrix: Fractional overrides for holdings and Brinson.
        separate_interaction: Show Brinson interaction separately or merge into selection.
        factors: Observed regressors on closing dates for the descriptive joint fit.
        factor_units: Declared unit for each regressor.
        span: Regression EWMA span in observations. None selects equal weights.
        hac_lags: Bartlett lag count for pointwise 95% intervals.
        cash_returns: Optional simple cash returns for an absolute excess regression.
        holdings_factor: Matching precomputed holdings-based attribution for factors.
        model_name: Label for supplied factor loadings.

    Returns:
        Tables on one exact date grid. Brinson explains gross instrument returns, all other
        methods explain net NAV with explicit gaps. No returns are annualised.
    """
    selected = tuple(m for m in _METHODS if m in methods)
    if not selected or len(selected) != len(methods):
        raise ValueError(f'Choose distinct methods from {_METHODS}')
    inputs = [portfolio] if benchmark is None else [portfolio, benchmark]
    nav = _levels(portfolio)
    if benchmark is not None and not _levels(benchmark).index.equals(nav.index):
        raise ValueError('Portfolio and benchmark NAV dates must match')
    navs = pd.concat([_levels(x) for x in inputs], axis=1, sort=True)
    if not navs.columns.is_unique or not currency.strip():
        raise ValueError('Require distinct NAV names and a reporting currency')
    if cash_returns is not None and (benchmark is not None or 'regression' not in selected):
        raise ValueError('Use cash_returns only for an absolute regression')
    returns = navs.pct_change(fill_method=None).iloc[1:]
    p = returns.iloc[:, 0]
    b = p*0. if benchmark is None else returns.iloc[:, 1]
    books, tables = [], {}
    if 'holdings' in selected or 'brinson' in selected:
        books = [_book(book, nav.index) for book in inputs]
        assets = books[0][0].columns
        if benchmark is not None:
            assets = assets.union(books[1][0].columns, sort=False)
        partition = None
        if groups is not None or lookthrough_matrix is not None:
            partition = resolve_group_partition(groups, assets, lookthrough_matrix)
        if 'holdings' in selected:
            tables['Holdings'] = _holdings(books, partition, p, b)
        if 'brinson' in selected:
            if benchmark is None or partition is None:
                raise ValueError('Brinson requires benchmark holdings and group assignments')
            tables['Brinson'] = _brinson(books, partition, separate_interaction)
    if 'regression' in selected:
        tables['Regression'] = _regression(
            p, b, factors, factor_units, span, hac_lags, cash_returns)
    model = holdings_factor if 'factors' in selected else None
    if 'factors' in selected:
        _check_model(model, navs, books, currency)
        target = model.active or model.portfolio
        tables['Factors'] = {'contributions': target.contributions,
                             'increments': target.linked_increments,
                             'returns': _paths(p, b, target.contributions,
                                               target.linked_increments)}
    frames = {f'{name} {key}': df for name, view in tables.items() for key, df in view.items()}
    return ReturnAttribution(navs, currency, selected, frames, groups, model, model_name)
