"""Native and independently rebased controls for the return-explain period ledger."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qis.datasets import generate_synthetic_universe
from qis.portfolio.attribution.holdings_factor import AttributionBook
from qis.portfolio.attribution.return_explain import compute_return_explain_periods


def _book(dates, pnl, *, name='Fund', weights=None, costs=None, other=None, level=100.):
    pnl = pd.DataFrame(pnl, index=dates[1:], dtype=float)
    if weights is None:
        weights = dict.fromkeys(pnl.columns, 1. / len(pnl.columns))
    weights = pd.DataFrame(weights, index=dates[:-1], dtype=float)
    debits = pd.DataFrame(costs, index=dates[1:], dtype=float)
    extra = pd.DataFrame(other, index=dates[1:], dtype=float)
    net = pnl.sum(axis=1) + extra.sum(axis=1) - debits.sum(axis=1)
    nav = pd.Series(level * np.r_[1., np.cumprod(1. + net)], index=dates, name=name)
    return AttributionBook(nav, weights, instrument_pnl=pnl, costs=debits if costs else None,
                           other_contributions=extra if other else None)


def _pair(dates):
    n = len(dates) - 1
    p = _book(dates, {'A': np.linspace(-.04, .08, n)}, level=200.,
              costs={'Fee': .001, 'Trade': .0002}, other={'Carry': .0003})
    b = _book(dates, {'A': np.linspace(.02, .06, n)}, name='Base', level=40.,
              costs={'Fee': .001}, other={'Funding': -.0001})
    return p, b


def _compute(p, b, **kwargs):
    return compute_return_explain_periods(
        p, benchmark=b, currency='USD', groups=pd.Series({'A': 'Risk', 'B': 'Defensive'}),
        **kwargs)


def test_calendar_boundaries_are_exact_and_rebased_for_each_endpoint():
    dates = pd.date_range('2020-12-31', '2024-05-31', freq='ME')
    p, b = _pair(dates)
    starts = {'1M': -2, 'MTD': -2, '3M': -4, 'QTD': -3, 'YTD': -6, '12M': -13,
              '36M': -37, 'inception': 0, 'Decision': 7}
    result = _compute(p, b, horizons=tuple(starts)[:-1], custom_baselines={'Decision': dates[7]})
    assert not result.unavailable and 'MTD' not in result.summary.index
    assert result.periods['1M'] is result.periods['MTD']
    for label, i in starts.items():
        period = result.periods[label]
        assert period.baseline == dates[i]
        assert period.cumulative.index.equals(dates[i:][1:])
        for role, leg in [('Portfolio', p), ('Benchmark', b)]:
            nav = leg.nav.iloc[i:]
            gross = leg.instrument_pnl.A.loc[nav.index[1:]]
            np.testing.assert_allclose(period.cumulative[role+' net'], nav.iloc[1:]/nav.iloc[0]-1,
                                       atol=1e-12, rtol=0)
            np.testing.assert_allclose(period.cumulative[role+' gross'], (1.+gross).cumprod()-1,
                                       atol=1e-12, rtol=0)
        net = period.cumulative['Active net']
        np.testing.assert_allclose(period.holdings.sum(axis=1), net, atol=1e-12, rtol=0)
        np.testing.assert_allclose(period.brinson.sum(axis=1) + period.bridge.sum(axis=1),
                                   net, atol=1e-12, rtol=0)
        assert period.gaps.abs().to_numpy().max() < 1e-12


def test_month_end_calendar_partial_selection_and_unavailable_reasons():
    dates = pd.to_datetime(['2023-12-29', '2024-01-31', '2024-02-15', '2024-02-29',
                            '2024-03-12'])
    p, b = _pair(dates)
    opts = dict(month_ends=dates[[0, 1, 3]], horizons=('1M', 'MTD', '3M', 'QTD', 'YTD'))
    complete = _compute(p, b, **opts)
    assert complete.as_of == dates[3] and not complete.partial_month
    assert complete.periods['1M'].baseline == dates[1]
    assert complete.periods['QTD'].baseline == dates[0]
    assert '3M' in complete.unavailable and complete.unavailable['3M']
    with pytest.raises(ValueError, match='partial'):
        _compute(p, b, as_of=dates[-1], **opts)
    partial = _compute(p, b, as_of=dates[-1], allow_partial_month=True, **opts)
    assert partial.partial_month and partial.periods['MTD'].baseline == dates[3]
    assert '1M' in partial.unavailable and 'MTD' in partial.summary.index
    assert partial.periods['YTD'].baseline == dates[0]
    historical = _compute(p, b, as_of=dates[1], **opts)
    assert historical.portfolio.nav.index.equals(dates[:2])
    assert historical.periods['1M'].baseline == dates[0]
    assert historical.native.index.equals(dates[1:2])


def test_missing_baseline_is_not_replaced_by_an_earlier_date():
    dates = pd.to_datetime(['2023-12-31', '2024-01-31', '2024-03-31'])
    p, b = _pair(dates)
    view = _compute(p, b, custom_baselines={'Missing': '2024-02-29', 'Empty': dates[-1]})
    assert {'1M', 'Missing', 'Empty'} <= set(view.unavailable)
    assert '1M' not in view.periods
    assert view.periods['3M'].baseline == dates[0]
    with pytest.raises(ValueError, match='as_of'):
        _compute(p, b, as_of='2024-02-29')
    with pytest.raises(ValueError, match='horizon'):
        _compute(p, b, horizons=('0M',))


def test_equal_fees_cancel_natively_but_compound_on_distinct_books():
    dates = pd.date_range('2023-12-31', periods=3, freq='ME')
    p = _book(dates, {'A': [.09, .01], 'B': [.01, .09]}, costs={'Fee': .001},
              weights={'A': [.75, .25], 'B': [.25, .75]})
    b = _book(dates, {'A': [.06, .02], 'B': [.02, .06]}, costs={'Fee': .001})
    view = _compute(p, b, horizons=('inception',))
    period = view.periods['inception']
    assert period.brinson['Allocation'].iloc[-1].sum() == pytest.approx(.0436)
    assert period.brinson['Selection'].abs().sum().sum() < 1e-14
    np.testing.assert_allclose(view.holdings['Cost', 'Fee'], 0., atol=1e-15)
    assert view.portfolio.costs.Fee.iloc[0] == .001
    assert period.portfolio_bridge['Cost', 'Fee'].iloc[-1] == pytest.approx(1.099**2 - 1.1**2)
    assert period.benchmark_bridge['Cost', 'Fee'].iloc[-1] == pytest.approx(1.079**2 - 1.08**2)
    assert period.bridge['Cost', 'Fee'].iloc[-1] == pytest.approx(-.00004)
    assert view.summary.loc['inception', 'Active net'] == pytest.approx(.04356)
    assert view.summary.loc['inception', 'Costs'] == pytest.approx(-.00004)


def test_signed_entries_and_costs_link_separately_with_no_double_count():
    dates = pd.date_range('2023-12-31', periods=3, freq='ME')
    p, b = _pair(dates)
    view = _compute(p, b, horizons=('inception',))
    period = view.periods['inception']
    # Direct two-step recurrence for each book. Funding is a signed entry, not a fee.
    pm = 1.08 + p.nav.iloc[1]/p.nav.iloc[0]
    bm = 1.06 + b.nav.iloc[1]/b.nav.iloc[0]
    row = period.bridge.iloc[-1]
    assert row['Cost', 'Trade'] == pytest.approx(-.0002 * pm)
    assert row['Cost', 'Fee'] == pytest.approx(-.001 * (pm-bm))
    assert row['Other', 'Carry'] == pytest.approx(.0003 * pm)
    assert row['Other', 'Funding'] == pytest.approx(.0001 * bm)
    assert view.summary.loc['inception', 'Other'] == pytest.approx(.0003 * pm + .0001 * bm)


def test_trade_zero_opening_weight_and_delayed_mark_use_booked_pnl():
    dates = pd.to_datetime(['2024-01-31', '2024-02-15', '2024-02-29'])
    p = _book(dates, {'A': [.10, 0.], 'B': [0., .10]}, weights={'A': [1., 0.], 'B': [0., 1.]})
    b = _book(dates, {'A': [0., 0.]})
    flags = pd.DataFrame({'A': ['', 'No new mark']}, index=dates[1:])
    view = _compute(p, b, valuation_flags=flags)
    assert view.portfolio.opening_weights.index.equals(dates[:-1])
    pd.testing.assert_frame_equal(view.valuation_flags, flags)
    assert view.periods['1M'].holdings['Instrument', 'B'].iloc[-1] == pytest.approx(.11)
    # An aggregated ledger preserves the trade despite zero initial B weight.
    month = _book(dates[[0, 2]], {'A': [.10], 'B': [.11]}, weights={'A': 1., 'B': 0.})
    collapsed = _compute(month, _book(dates[[0, 2]], {'A': [0.]}))
    assert collapsed.zero_weight_with_pnl['Portfolio', 'Defensive'].item()
    assert collapsed.periods['1M'].brinson.sum(axis=1).item() == pytest.approx(.21)
    assert collapsed.summary.loc['1M', 'Active net'] == pytest.approx(.21)
    with pytest.raises(ValueError, match='missing'):
        _compute(replace(p, instrument_pnl=p.instrument_pnl.mask(p.instrument_pnl == 0.)),
                 b, valuation_flags=flags)


def test_identical_short_books_and_fractional_membership():
    prices = generate_synthetic_universe(
        start='2022-12-01', end='2023-04-30', apply_quirks=False,
    ).prices[['SEQ_US', 'SBD_TSY']].resample('ME').last()
    pnl = prices.pct_change(fill_method=None).iloc[1:] * [1.2, -.2]
    leg = _book(prices.index, {'A': pnl.iloc[:, 0], 'B': pnl.iloc[:, 1]},
                weights={'A': 1.2, 'B': -.2}, costs={'Trade': .0001})
    fractions = pd.DataFrame([[.25, .75]], index=['A'], columns=['Risk', 'Defensive'])
    view = _compute(leg, leg, lookthrough_matrix=fractions, horizons=('inception',))
    assert view.partition.loc['A', 'Risk'] == .25
    assert view.portfolio.opening_weights.B.iloc[0] == -.2
    period = view.periods['inception']
    for frame in (period.holdings, period.brinson, period.bridge):
        np.testing.assert_allclose(frame, 0., atol=1e-14)
    assert view.summary.loc['inception', 'Active net'] == 0.


def test_wrong_ledger_cannot_cancel_between_books_or_at_terminal_date():
    dates = pd.date_range('2021-01-31', periods=3, freq='ME')
    p, b = _pair(dates)
    wrong = p.nav.copy()
    wrong.iloc[1] += .1
    bad = replace(p, nav=wrong)
    with pytest.raises(ValueError, match='Portfolio.*2021-02-28'):
        _compute(bad, bad)
    with pytest.raises(ValueError, match='positive debits'):
        _compute(replace(p, costs=-p.costs), b)
    with pytest.raises(ValueError, match='dates'):
        _compute(p, replace(b, nav=b.nav.iloc[1:]))
    tiny = p.nav.copy()
    tiny.iloc[1] += 1e-11
    view = _compute(replace(p, nav=tiny), b)
    assert 0. < view.gaps.Portfolio.iloc[0] < 1e-12


def test_one_sided_fees_and_distinct_entry_types_with_the_same_label():
    dates = pd.date_range('2024-02-29', periods=3, freq='ME')
    p = _book(dates, {'A': [.04, -.01]}, costs={'Service': .001})
    b = _book(dates, {'A': [.02, -.03]}, other={'Service': .0002})
    row = _compute(p, b).summary.loc['1M']
    assert row['Costs'] == pytest.approx(-.001)
    assert row['Other'] == pytest.approx(-.0002)
    assert row['Bridge'] == pytest.approx(-.0012)
    no_ledger = _book(dates, {'A': [.02, -.03]})
    view = _compute(p, no_ledger, horizons=('inception',))
    assert view.periods['inception'].benchmark_bridge.empty
    assert view.summary.loc['inception', 'Bridge'] == pytest.approx(
        (1.039 * .989) - (1.04 * .99))


def test_calendar_labels_and_invalid_valuation_metadata():
    dates = pd.to_datetime(['2024-03-28', '2024-04-30', '2024-05-31'])
    p, b = _pair(dates)
    view = _compute(p, b, month_ends=dates, horizons=('QTD',))
    assert view.periods['QTD'].baseline == dates[0]
    with pytest.raises(ValueError, match='month_ends'):
        _compute(p, b, month_ends=dates + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match='Valuation flags'):
        _compute(p, b, valuation_flags=pd.DataFrame({'A': ['stale']}, index=dates[:1]))
    with pytest.raises(ValueError, match='custom horizon'):
        _compute(p, b, custom_baselines={'1M': dates[0]})
