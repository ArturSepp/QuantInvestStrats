"""Regime estimation retains native benchmark observations on coarse report grids."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import qis
from qis.datasets import generate_synthetic_universe


@pytest.mark.parametrize('plot_frequency', ['ME', 'QE'])
def test_regime_shadows_keep_native_prices_on_coarse_plot_grid(
        plot_frequency: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monthly regimes use actual monthly marks, including on a quarterly exposure panel."""
    universe = generate_synthetic_universe(start='2020-01-01', end='2025-12-31')
    benchmark = universe.benchmark_prices.iloc[:, 0]
    portfolio = qis.PortfolioData(nav=benchmark.rename('Strategy'))
    multi = qis.MultiPortfolioData([portfolio], benchmark_prices=benchmark.to_frame())
    plot_index = pd.date_range('2021-03-31', '2024-12-31', freq=plot_frequency)
    classifier = qis.BenchmarkReturnsQuantilesRegime(freq='ME')
    captured = []
    draw_shadows = qis.add_bnb_regime_shadows

    def record_prices(**kwargs) -> None:
        captured.append(kwargs['pivot_prices'])
        draw_shadows(**kwargs)

    monkeypatch.setattr(qis, 'add_bnb_regime_shadows', record_prices)
    fig, ax = plt.subplots()
    try:
        multi.add_regime_shadows(
            ax=ax, regime_benchmark=benchmark.name, index=plot_index,
            regime_classifier=classifier,
        )
        native_window = benchmark.loc['2021-03-31':'2024-12-31']
        pd.testing.assert_series_equal(captured[0], native_window)
        classified = classifier.compute_sampled_returns_with_regime_id(
            prices=captured[0], benchmark=benchmark.name,
        )
        # An independent monthly close-to-close calculation has no repeated quarterly marks.
        expected_returns = native_window.resample('ME').last().pct_change(fill_method=None)
        pd.testing.assert_series_equal(
            classified[benchmark.name].dropna(), expected_returns.dropna(), check_freq=False,
        )
        assert classified[classifier.REGIME_COLUMN].nunique() == 3
        assert ax.patches
    finally:
        plt.close(fig)


def _two_benchmark_portfolio() -> qis.MultiPortfolioData:
    """Distinct monthly levels make a positional benchmark substitution visible."""
    dates = pd.date_range("2020-01-31", periods=37, freq="ME")
    months = np.arange(len(dates))
    prices = pd.DataFrame({"Equity": 100.0 + months, "Bond": 100.0 + months / 2}, index=dates)
    portfolio = qis.PortfolioData(nav=prices.mean(axis=1).rename("Strategy"), prices=prices)
    benchmarks = pd.DataFrame({"First": 100.0 + months, "Chosen": 200.0 + 3 * months}, index=dates)
    return qis.MultiPortfolioData([portfolio], benchmark_prices=benchmarks)


@pytest.mark.parametrize("order", [("First", "Chosen"), ("Chosen", "First")])
def test_get_group_navs_selects_the_named_benchmark_in_either_order(order) -> None:
    """Only the requested series belongs beside the groups on the inclusive report window."""
    multi = _two_benchmark_portfolio()
    benchmarks = multi.benchmark_prices.copy()
    multi.set_benchmark_prices(benchmarks[list(order)])
    period = qis.TimePeriod("2020-04-30", "2022-12-31")
    groups = multi.portfolio_datas[0].get_group_navs(time_period=period)
    pd.testing.assert_frame_equal(multi.get_group_navs(time_period=period), groups)
    for name in order:
        expected = groups.copy()
        expected[name] = benchmarks[name].iloc[3:36]
        actual = multi.get_group_navs(benchmark=name, time_period=period)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_plot_regime_data_draws_the_selected_grouped_benchmark() -> None:
    """The grouped regime consumer must find the same benchmark that the caller selected."""
    multi = _two_benchmark_portfolio()
    fig, ax = plt.subplots()
    try:
        multi.plot_regime_data(benchmark="Chosen", is_grouped=True, ax=ax)
        fig.canvas.draw()
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["Equity", "Bond", "Chosen"]
        assert ax.patches
    finally:
        plt.close(fig)
