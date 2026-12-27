"""Handbook figures: one teaching exhibit per methodology chapter.

Every figure is computed with qis on the frozen synthetic universe (or on an explicitly stated
teaching construction) and each has an independent numerical check: a closed form or a direct
numpy calculation of the plotted quantity. Tables hold the plotted values at full precision so
captions can be traced to the same numbers.
"""

import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

import qis
from qis.datasets import generate_synthetic_universe
from tools.docs_analytics.style import MUTED, SERIES, handbook_exhibit


def _universe(params: dict) -> pd.DataFrame:
    """Complete synthetic price panel on the manifest sample."""
    universe = generate_synthetic_universe(start=params['start'], end=params['end'],
                                           seed=params['seed'], apply_quirks=False)
    return universe.prices


def _new_figure(nrows: int = 1, ncols: int = 1, **kwargs):
    """Create a figure with the given axes grid."""
    import matplotlib.pyplot as plt
    return plt.subplots(nrows=nrows, ncols=ncols, **kwargs)


def ewm_kernels(params: dict):
    """EWM weights by lag against equal-weight windows of the same length."""
    spans = params['ewm_spans']
    lags = np.arange(0, 3001)
    impulse = np.zeros(len(lags) + 1)
    impulse[1] = 1.0  # a zero seed and one unit shock: the response is the weight on each lag
    table = pd.DataFrame(index=pd.Index(lags, name='lag'))
    checks = []
    fig, ax = _new_figure()
    shown = lags <= 72
    for color, span in zip(SERIES, spans):
        lam = 1.0 - 2.0 / (span + 1.0)
        weights = qis.compute_ewm(impulse, span=span, init_type=qis.InitType.ZERO)[1:]
        window = np.where(lags < span, 1.0 / span, 0.0)
        checks.append(np.allclose(weights, (1.0 - lam) * lam ** lags, atol=1e-15))
        checks.append(abs(np.sum(lags * weights) - (span - 1) / 2) < 1e-9)
        checks.append(abs(np.sum(weights) ** 2 / np.sum(weights ** 2) - span) < 1e-6)
        table[f'ewm_span_{span}'] = weights
        table[f'window_{span}'] = window
        ax.plot(lags[shown], weights[shown], color=color, linewidth=2.0,
                label=f'EWM, span {span}')
        ax.step(lags[shown], window[shown], where='post', color=color, linewidth=2.0,
                linestyle='--', label=f'Equal window, {span} obs')
        ax.axvline((span - 1) / 2, color=color, linewidth=1.0, linestyle=':')
        ax.annotate(f'mean lag {(span - 1) / 2:g}', xy=((span - 1) / 2, 1.0 / span),
                    xytext=(6, 6), textcoords='offset points', color=MUTED, fontsize=11)
    ax.set_xlabel('Lag in observations')
    ax.set_ylabel('Weight')
    ax.set_xlim(0, 72)
    ax.legend(loc='upper right')
    handbook_exhibit(
        fig, title='Exponential weights and equal windows',
        subtitle='Weights recovered from qis.compute_ewm as the response to a unit shock',
        footer='An EWM of span N and an N-observation window share the mean lag (N-1)/2 '
               'and the effective sample size N.\nDotted lines mark the mean lags.')
    half_lives = {str(span): float(np.log(2) / -np.log(1 - 2 / (span + 1))) for span in spans}
    return fig, table.loc[lags <= 120], all(checks), {'half_lives': half_lives}


def pca_eigenvalues(params: dict):
    """Eigenvalues of the correlation matrix of monthly log returns with the noise edge."""
    prices = _universe(params)
    returns = qis.to_returns(prices, freq='ME', is_log_returns=True, drop_first=True).dropna()
    corr = returns.corr().to_numpy()
    eigenvalues, _ = qis.apply_pca(corr)
    eigenvalues = np.sort(np.asarray(eigenvalues, dtype=float))[::-1]
    reference = np.sort(np.linalg.eigvalsh(corr))[::-1]
    n, t = corr.shape[0], len(returns)
    edge = (1.0 + np.sqrt(n / t)) ** 2
    check = bool(np.allclose(eigenvalues, reference, atol=1e-10)
                 and abs(eigenvalues.sum() - n) < 1e-10)
    table = pd.DataFrame({'eigenvalue': eigenvalues, 'share': eigenvalues / n},
                         index=pd.Index(np.arange(1, n + 1), name='component'))
    fig, ax = _new_figure()
    ax.bar(table.index, table['eigenvalue'], color=SERIES[0], width=0.7,
           label='Correlation eigenvalue')
    ax.axhline(edge, color=SERIES[1], linewidth=2.0, linestyle='--',
               label=f'Noise upper edge {edge:.2f}')
    for component, value in table['share'].head(3).items():
        ax.annotate(f'{value:.0%}', xy=(component, table.loc[component, 'eigenvalue']),
                    xytext=(0, 4), textcoords='offset points', ha='center', fontsize=11,
                    zorder=4, bbox=dict(facecolor='white', edgecolor='none', pad=1.0))
    ax.set_xlabel('Principal component')
    ax.set_ylabel('Eigenvalue')
    ax.set_xticks(table.index)
    ax.legend(loc='upper right')
    handbook_exhibit(
        fig, title='How many independent directions?',
        subtitle=f'Synthetic universe | {n} assets | {t} monthly log returns | 2005-2025',
        footer='Bars: eigenvalues of the sample correlation matrix, labelled with their variance '
               'share.\nDashed: (1 + sqrt(n/T))^2, the largest eigenvalue expected from '
               'uncorrelated noise.')
    return fig, table, check, {'noise_edge': float(edge),
                               'first_share': float(table['share'].iloc[0])}


def smoothed_acf(params: dict):
    """Autocorrelation of a liquid series and of its AR(1)-smoothed version."""
    prices = _universe(params)
    liquid = qis.to_returns(prices['SEQ_US'], freq='ME', is_log_returns=True,
                            drop_first=True).dropna()
    theta = params['smoothing_theta']
    smoothed = np.empty(len(liquid))
    smoothed[0] = liquid.iloc[0]
    for i in range(1, len(liquid)):
        smoothed[i] = (1.0 - theta) * liquid.iloc[i] + theta * smoothed[i - 1]
    panel = pd.DataFrame({'Liquid (SEQ_US)': liquid.to_numpy(),
                          rf'Smoothed, $\theta$ = {theta}': smoothed}, index=liquid.index)
    num_lags = params['acf_lags'] + 1
    acf = qis.compute_autocorr_df(panel, num_lags=num_lags)
    reference = pd.DataFrame({column: [1.0] + [
        np.corrcoef(panel[column].to_numpy()[k:], panel[column].to_numpy()[:-k])[0, 1]
        for k in range(1, num_lags)] for column in panel.columns}, index=acf.index)
    check = bool(np.allclose(acf.to_numpy(), reference.to_numpy(), atol=1e-12))
    band = 1.96 / np.sqrt(len(panel))
    table = acf.iloc[1:]
    fig, ax = _new_figure()
    width = 0.38
    for offset, color, column in zip((-width / 2, width / 2), SERIES, table.columns):
        ax.bar(table.index + offset, table[column], width=width, color=color, label=column)
    ax.plot(table.index, theta ** table.index.to_numpy(), color=MUTED, linewidth=1.5,
            linestyle=':', marker='o', markersize=4, label=rf'AR(1) theory: ${theta}^k$')
    for level in (band, -band):
        ax.axhline(level, color=MUTED, linewidth=1.0, linestyle='--')
    ax.set_xlabel('Lag in months')
    ax.set_ylabel('Autocorrelation')
    ax.set_xticks(table.index)
    ax.legend(loc='upper right')
    handbook_exhibit(
        fig, title='Smoothing creates autocorrelation',
        subtitle=f'Synthetic monthly log returns | 2005-2025 | teaching AR(1) smoothing, '
                 f'theta = {theta}',
        footer=f'Dashed: approximate 95% band for white noise, +/-1.96/sqrt(T) = +/-{band:.3f}.'
               '\nThe smoothed series is (1-theta) r_t + theta times its own previous value.')
    return fig, table, check, {'band': float(band),
                               'smoothed_lag1': float(table.iloc[0, 1])}


def sharpe_wedge(params: dict):
    """Arithmetic minus p.a. Sharpe ratio against annualised volatility."""
    prices = _universe(params)
    table_all = qis.compute_ra_perf_table(
        prices=prices, perf_params=qis.PerfParams(freq='ME', return_type=qis.ReturnTypes.LOG))
    arith = table_all[qis.PerfStat.SHARPE_ARITH.to_str()]
    pa = table_all[qis.PerfStat.SHARPE_RF0.to_str()]
    vol = table_all[qis.PerfStat.VOL.to_str()]
    simple = qis.to_returns(prices, freq='ME', is_log_returns=False, drop_first=True)
    check = bool(np.allclose(arith, np.sqrt(12.0) * simple.mean() / simple.std(), atol=1e-12))
    table = pd.DataFrame({'sharpe_arith': arith, 'sharpe_pa': pa, 'vol': vol,
                          'wedge': arith - pa, 'half_vol': vol / 2.0})
    fig, ax = _new_figure()
    grid = np.linspace(0.0, float(vol.max()) * 1.08, 50)
    ax.plot(grid, grid / 2.0, color=SERIES[1], linewidth=2.0, linestyle='--',
            label='First-order drag, vol / 2')
    ax.scatter(table['vol'], table['wedge'], s=64, color=SERIES[0], zorder=3,
               edgecolor='white', linewidth=1.5, label='Asset')
    scaled = table[['vol', 'wedge']] / table[['vol', 'wedge']].max()
    for name, row in table.iterrows():
        distance = np.hypot(*(scaled.drop(index=name) - scaled.loc[name]).to_numpy().T)
        neighbour = scaled.drop(index=name).index[int(np.argmin(distance))]
        below = distance.min() < 0.1 and row['wedge'] < table.loc[neighbour, 'wedge']
        ax.annotate(name, xy=(row['vol'], row['wedge']), xytext=(6, -13 if below else 4),
                    textcoords='offset points', fontsize=10, color=MUTED)
    ax.set_xlabel('Annualised volatility of monthly log returns')
    ax.set_ylabel('Arithmetic minus p.a. Sharpe ratio')
    ax.legend(loc='upper left')
    handbook_exhibit(
        fig, title='The volatility drag between Sharpe conventions',
        subtitle='Synthetic universe | monthly returns | 2005-2025 | zero cash rate',
        footer='Points: SHARPE_ARITH minus SHARPE_RF0 from qis.compute_ra_perf_table. Dashed: '
               'the first-order\nwedge sigma/2 implied by mean(log r) = mean(r) - var(r)/2.')
    return fig, table, check, {'max_abs_gap_to_half_vol': float(
        (table['wedge'] - table['half_vol']).abs().max())}


def drawdown_path(params: dict):
    """A NAV and its running drawdown from the peak."""
    prices = _universe(params)['SEQ_US']
    drawdown = qis.compute_rolling_drawdowns(prices)
    reference = prices / prices.cummax() - 1.0
    check = bool(np.allclose(drawdown.to_numpy(), reference.to_numpy(), atol=1e-12))
    table = pd.DataFrame({'price': prices, 'drawdown': drawdown})
    fig, (top, bottom) = _new_figure(2, 1, sharex=True,
                                     gridspec_kw={'height_ratios': [1.6, 1.0]})
    top.plot(prices.index, prices, color=SERIES[0], linewidth=1.5, label='NAV')
    top.plot(prices.index, prices.cummax(), color=MUTED, linewidth=1.0, linestyle='--',
             label='Running peak')
    top.set_ylabel('NAV')
    top.legend(loc='upper left')
    bottom.fill_between(drawdown.index, drawdown.to_numpy(), 0.0, color=SERIES[1],
                        linewidth=0.0)
    trough = drawdown.idxmin()
    bottom.annotate(f'max drawdown {drawdown.min():.1%}', xy=(trough, drawdown.min()),
                    xytext=(10, 4), textcoords='offset points', fontsize=11)
    bottom.set_ylabel('Drawdown')
    bottom.yaxis.set_major_formatter(_percent())
    handbook_exhibit(
        fig, title='Drawdown from the running peak',
        subtitle='Synthetic US equity (SEQ_US) | daily closes | 2005-2025',
        footer='D_t = P_t / max P up to t - 1, from qis.compute_rolling_drawdowns. The lower '
               'panel shows\nhow deep and how long each episode is below the previous peak.')
    return fig, table.resample('W-FRI').last(), check, {'max_drawdown': float(drawdown.min()),
                                                        'trough': str(trough.date())}


def regime_sharpe(params: dict):
    """Additive regime contributions to the arithmetic Sharpe ratio on the regime grid."""
    prices = _universe(params)[params['regime_assets']]
    benchmark = params['regime_assets'][0]
    classifier = qis.BenchmarkReturnsQuantilesRegime(freq='QE')
    perf_params = qis.PerfParams(freq='ME', sharpe_convention=qis.SharpeConvention.ARITHMETIC)
    perf_table, _ = classifier.compute_regimes_pa_perf_table(
        prices=prices, benchmark=benchmark, perf_params=perf_params)
    regimes = ['Bear', 'Normal', 'Bull']
    table = pd.DataFrame({regime: perf_table[f'{regime}-Sharpe'].astype(float)
                          for regime in regimes})
    table['Total'] = table.sum(axis=1)
    sampled = classifier.compute_sampled_returns_with_regime_id(
        prices=prices, benchmark=benchmark, include_start_date=True, include_end_date=True)
    returns = sampled[prices.columns].astype(float)
    reference = 2.0 * returns.mean() / returns.std()
    check = bool(np.allclose(table['Total'], reference[table.index], atol=1e-10))
    fig, ax = _new_figure()
    x = np.arange(len(table))
    width = 0.26
    for offset, color, regime in zip((-width, 0.0, width), SERIES, regimes):
        ax.bar(x + offset, table[regime], width=width, color=color, label=regime)
    ax.scatter(x, table['Total'], color='black', marker='D', s=40, zorder=3,
               label='Sum = Sharpe ratio')
    ax.axhline(0.0, color=MUTED, linewidth=1.0)
    ax.set_xticks(x, table.index)
    ax.set_ylabel('Contribution to the Sharpe ratio')
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.35 * (high - low))
    ax.legend(loc='upper left', ncol=4)
    handbook_exhibit(
        fig, title='Where the Sharpe ratio is earned',
        subtitle=f'Synthetic universe | quarterly returns | regimes by {benchmark} quantiles '
                 '16% / 84% | 2005-2025',
        footer='Bars: sqrt(af) p_g m_g / s(r) for each regime under SharpeConvention.ARITHMETIC. '
               'Diamonds: their\nsum, equal to the arithmetic Sharpe ratio of the same quarterly '
               'returns.')
    return fig, table, check, {'totals': {k: float(v) for k, v in table['Total'].items()}}


def bootstrap_frequencies(params: dict):
    """Draw frequency by source position for truncating and circular stationary blocks."""
    from examples.models.bootstrap_convention import draw_truncating_indices
    n, paths, length, block, seed = (params['bootstrap_n'], params['bootstrap_paths'],
                                     params['bootstrap_n'], params['bootstrap_block'],
                                     params['bootstrap_seed'])
    legacy = draw_truncating_indices(num_data_index=n, num_samples=paths, index_length=length,
                                     block_size=block, seed=seed)
    circular = qis.generate_bootstrapped_indices(
        num_data_index=n, bootstrap_type=qis.BootstrapType.STATIONARY, num_samples=paths,
        index_length=length, block_size=block, min_block_size=1, seed=seed)
    table = pd.DataFrame({
        'Truncating (before 5.1.0)': np.bincount(legacy.ravel(), minlength=n) * n / legacy.size,
        'Circular (qis 5.1.0+)': np.bincount(circular.ravel(), minlength=n) * n / circular.size,
    }, index=pd.Index(np.arange(n), name='source_position'))
    check = bool(np.allclose(table.mean(), 1.0, atol=1e-12))
    fig, ax = _new_figure()
    for color, style, column in zip(SERIES, ('-', '--'), table.columns):
        ax.plot(table.index, table[column], color=color, linewidth=2.0, linestyle=style,
                label=column)
    ax.axhline(1.0, color=MUTED, linewidth=1.0, linestyle=':')
    ax.set_xlabel('Source observation')
    ax.set_ylabel('Relative draw frequency')
    ax.legend(loc='lower right')
    handbook_exhibit(
        fig, title='Circular blocks sample every observation evenly',
        subtitle=f'Stationary bootstrap | n = {n} | {paths} paths | mean block {block} | '
                 f'seed {seed}',
        footer='Frequency 1 is the uniform expected count. Truncating blocks at the end of the '
               'sample\nunder-draws early observations; wrapping circularly removes the bias.')
    return fig, table, check, {
        'first_observation': {k: float(v) for k, v in table.iloc[0].items()}}


def fee_navs(params: dict):
    """Gross and net NAV under management and performance fees with a high-water mark."""
    gross = _universe(params)['SEQ_US']
    gross = gross / gross.iloc[0] * 100.0
    # the function returns a NAV that starts at one; rebase it to the gross starting level
    net = qis.compute_net_navs_ex_perf_man_fees(
        navs=gross, man_fee=params['man_fee'], perf_fee=params['perf_fee'],
        perf_fee_frequency='YE') * gross.iloc[0]
    no_fee = qis.compute_net_navs_ex_perf_man_fees(navs=gross, man_fee=0.0, perf_fee=0.0,
                                                   perf_fee_frequency='YE') * gross.iloc[0]
    check = bool(np.allclose(no_fee.to_numpy(), gross.to_numpy(), rtol=1e-12)
                 and (net.to_numpy() <= gross.to_numpy() * (1.0 + 1e-12)).all()
                 and net.iloc[-1] < gross.iloc[-1])
    table = pd.DataFrame({'gross': gross, 'net': net})
    fig, ax = _new_figure()
    ax.plot(gross.index, gross, color=SERIES[0], linewidth=1.5, label='Gross NAV')
    ax.plot(net.index, net, color=SERIES[1], linewidth=1.5, linestyle='--',
            label=f'Net of {params["man_fee"]:.0%} management and '
                  f'{params["perf_fee"]:.0%} performance fees')
    ax.set_ylabel('NAV, start = 100')
    ax.legend(loc='upper left')
    handbook_exhibit(
        fig, title='Fees compound into the NAV',
        subtitle='Synthetic US equity (SEQ_US) | daily | annual crystallisation above the '
                 'high-water mark',
        footer='Net NAV from qis.compute_net_navs_ex_perf_man_fees. The performance fee is '
               'charged only on gains\nabove the high-water mark, so no fee is paid for a year '
               'that ends below it.')
    return fig, table.resample('W-FRI').last(), check, {
        'terminal_gross': float(gross.iloc[-1]), 'terminal_net': float(net.iloc[-1])}


def benchmark_regression(params: dict):
    """Monthly asset returns against benchmark returns with the OLS line."""
    prices = _universe(params)[[params['benchmark'], params['regression_asset']]]
    perf = qis.compute_ra_perf_table_with_benchmark(
        prices=prices, benchmark=params['benchmark'],
        perf_params=qis.PerfParams(freq='ME', freq_reg='ME'))
    row = perf.loc[params['regression_asset']]
    beta = float(row[qis.PerfStat.BETA.to_str()])
    alpha = float(row[qis.PerfStat.ALPHA.to_str()])
    r2 = float(row[qis.PerfStat.R2.to_str()])
    returns = qis.to_returns(prices, freq='ME', is_log_returns=False, drop_first=True).dropna()
    x = returns[params['benchmark']].to_numpy()
    y = returns[params['regression_asset']].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    check = bool(abs(slope - beta) < 1e-10 and abs(intercept - alpha) < 1e-10
                 and abs(np.corrcoef(x, y)[0, 1] ** 2 - r2) < 1e-10)
    table = returns.rename(columns={params['benchmark']: 'benchmark',
                                    params['regression_asset']: 'asset'})
    fig, ax = _new_figure()
    ax.scatter(x, y, s=24, color=SERIES[0], alpha=0.8, edgecolor='white', linewidth=0.5,
               label='Monthly returns')
    grid = np.linspace(x.min(), x.max(), 50)
    ax.plot(grid, alpha + beta * grid, color=SERIES[1], linewidth=2.0,
            label=f'OLS: beta {beta:.2f}, alpha {12 * alpha:.1%} p.a., $R^2$ {r2:.2f}')
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.axvline(0.0, color=MUTED, linewidth=0.8)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(_percent())
    ax.yaxis.set_major_formatter(_percent())
    ax.set_xlabel(f'Benchmark return ({params["benchmark"]})')
    ax.set_ylabel(f'Asset return ({params["regression_asset"]})')
    ax.legend(loc='upper left')
    handbook_exhibit(
        fig, title='Beta, alpha and the regression line',
        subtitle='Synthetic universe | monthly simple returns | 2005-2025',
        footer='Line: the OLS fit reported as BETA and ALPHA by '
               'qis.compute_ra_perf_table_with_benchmark\nwith freq_reg=\'ME\'. Alpha is '
               'annualised linearly as af x alpha.')
    return fig, table, check, {'beta': beta, 'alpha_annualised': 12 * alpha, 'r2': r2}


def holdings_alpha_beta(params: dict):
    """Factsheet alpha/beta with changing holdings and a NAV-regression comparator."""
    from matplotlib import dates as mdates

    cfg = params['holdings_alpha_beta']
    span, freq = cfg['span'], cfg['freq']
    prices = _universe(params)[cfg['assets']].resample(freq).last()
    benchmark = prices[params['benchmark']]
    targets = pd.DataFrame(np.tile(cfg['initial_weights'], (len(prices), 1)),
                           index=prices.index, columns=prices.columns)
    dynamic = targets.copy()
    for date, weights in cfg['switches']:
        dynamic.loc[pd.Timestamp(date):] = weights
    portfolios = [qis.backtest_model_portfolio(
        prices=prices, weights=weights, rebalancing_freq=None, weight_implementation_lag=0,
        rebalancing_costs=0.0, ticker=label)
        for weights, label in [(dynamic, 'Dynamic holdings'), (targets, 'Fixed allocation')]]
    pair = qis.MultiPortfolioData(portfolio_datas=portfolios, benchmark_prices=benchmark.to_frame())
    period = qis.TimePeriod(start=cfg['report_start'], end=params['end'])
    betas = pd.DataFrame({p.nav.name: p.compute_portfolio_benchmark_betas(
        benchmark_prices=benchmark.to_frame(), freq_beta=freq, factor_beta_span=span
    )[benchmark.name] for p in portfolios})
    alpha = pair.compute_rolling_benchmark_alpha(
        benchmark_price=benchmark, freq_beta=freq, factor_beta_span=span, time_period=period)
    navs = pd.concat([p.nav for p in portfolios], axis=1)
    nav_returns = qis.to_returns(navs, freq=freq, is_log_returns=True)
    instrument_returns = qis.to_returns(prices, freq=freq, is_log_returns=True)
    benchmark_returns = instrument_returns[benchmark.name]
    nav_beta = qis.compute_ewm_beta_alpha_forecast(
        x_data=benchmark_returns, y_data=nav_returns, span=span,
        mean_adj_type=qis.MeanAdjType.EWMA, init_type=qis.InitType.X0,
        beta_init_value=None)[0]
    nav_beta.iloc[:span + 1] = np.nan

    # Independent pandas recursions: centred moments, holdings aggregation and lagged alpha.
    centred = instrument_returns - instrument_returns.ewm(span=span, adjust=False).mean()
    x = centred[benchmark.name]
    variance = x.pow(2).ewm(span=span, adjust=False).mean()
    reference_instrument_beta = centred.mul(x, axis=0).ewm(span=span, adjust=False).mean()
    reference_instrument_beta = reference_instrument_beta.div(variance, axis=0)
    reference_instrument_beta.iloc[:span + 1] = np.nan
    checks = []
    for p, weights in zip(portfolios, [dynamic, targets]):
        checks.append(np.allclose(p.get_weights(freq=None), weights, atol=1e-12))
        expected_return = weights.shift(1).mul(prices.pct_change()).sum(axis=1).iloc[1:]
        checks.append(np.allclose(p.nav.pct_change().iloc[1:], expected_return, atol=1e-12))
        expected_beta = reference_instrument_beta.mul(weights).sum(axis=1, min_count=2)
        checks.append(np.allclose(betas[p.nav.name], expected_beta, equal_nan=True, atol=1e-12))
        residual = nav_returns[p.nav.name] - expected_beta.shift(1) * benchmark_returns
        post_start = residual.loc[residual.index > pd.Timestamp(cfg['report_start'])]
        expected_alpha = 12.0 * post_start.ewm(span=span, adjust=False).mean()
        checks.append(np.allclose(alpha[p.nav.name].loc[post_start.index], expected_alpha,
                                  atol=1e-12))
        checks.append(pd.isna(alpha.loc[cfg['report_start'], p.nav.name]))
        checks.append(alpha[p.nav.name].first_valid_index() == post_start.first_valid_index())
    nav_centred = nav_returns - nav_returns.ewm(span=span, adjust=False).mean()
    nav_reference = nav_centred.mul(x, axis=0).ewm(span=span, adjust=False).mean()
    nav_reference = nav_reference.div(variance, axis=0)
    nav_reference.iloc[:span + 1] = np.nan
    checks.append(np.allclose(nav_beta, nav_reference, equal_nan=True, atol=1e-12))
    checks.append(betas.first_valid_index() == prices.index[span + 1])

    fig, axes = _new_figure(nrows=2, sharex=True)
    for label, color in zip(betas.columns, SERIES):
        axes[0].plot(alpha.index, alpha[label], color=color, linewidth=1.8, label=label)
        shown = period.locate(betas[label])
        axes[1].plot(shown.index, shown, color=color, linewidth=1.8, label=label)
    shown_nav = period.locate(nav_beta['Dynamic holdings'])
    axes[1].plot(shown_nav.index, shown_nav, color=MUTED, linestyle='--', linewidth=1.7,
                 label='Dynamic NAV regression')
    for date, _ in cfg['switches']:
        for ax in axes:
            ax.axvline(pd.Timestamp(date), color=MUTED, linestyle=':', linewidth=1.0)
    start = pd.Timestamp(cfg['report_start']).strftime('%d %b %Y')
    estimation_start = instrument_returns.dropna().index[0].strftime('%d %b %Y')
    axes[0].set_title(f'{span}-span rolling annualised alpha | from {start}', loc='left')
    axes[1].set_title(f'Holdings-weighted beta | instrument estimation from {estimation_start}',
                      loc='left')
    axes[0].yaxis.set_major_formatter(_percent())
    axes[0].set_ylabel('Alpha p.a.')
    axes[1].set_ylabel('Beta to US equity')
    for ax in axes:
        ax.axhline(0.0, color=MUTED, linewidth=0.7)
        ax.legend(loc='upper left', ncol=2)
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    handbook_exhibit(
        fig, title='Dynamic exposures: holdings beta and realised alpha',
        subtitle='Synthetic US equity / Treasury portfolio | monthly log returns | span = 12',
        footer='Dotted dates change equity / bond targets: 80/20 to 20/80 to -40/80 to 120/20%.\n'
               'Alpha uses the previous month\'s holdings beta. Cash/funding rates and costs '
               'are zero.', size=(10.0, 8.8))
    table = pd.concat([
        navs.add_prefix('nav_'), betas.add_prefix('holdings_beta_'),
        nav_beta.add_prefix('nav_beta_'), alpha.add_prefix('annual_alpha_'),
        dynamic.add_prefix('dynamic_weight_'), targets.add_prefix('fixed_weight_'),
        instrument_returns.add_prefix('log_return_'),
        reference_instrument_beta.add_prefix('instrument_beta_')], axis=1)
    switch = cfg['switches'][0][0]
    summary = {
        'first_beta_date': str(betas.first_valid_index().date()),
        'first_alpha_date': str(alpha.first_valid_index().date()),
        'first_switch_holdings_beta': float(betas.loc[switch, 'Dynamic holdings']),
        'first_switch_nav_beta': float(nav_beta.loc[switch, 'Dynamic holdings']),
        'last_annual_alpha': alpha.iloc[-1].to_dict(),
    }
    return fig, table, all(checks), summary


def risk_contributions(params: dict):
    """Capital weights against Euler risk-contribution shares for a balanced allocation."""
    prices = _universe(params)[list(params['allocation'])]
    weights = pd.Series(params['allocation'], dtype=float)
    returns = qis.to_returns(prices, freq='ME', is_log_returns=True, drop_first=True).dropna()
    covar = 12.0 * returns.loc[params['risk_start']:].cov()
    contributions = qis.compute_portfolio_risk_contributions(w=weights, covar=covar)
    vol = float(np.sqrt(weights @ covar @ weights))
    marginal = covar.to_numpy() @ weights.to_numpy() / vol
    check = bool(abs(float(contributions.sum()) - vol) < 1e-12
                 and np.allclose(contributions.to_numpy(), weights.to_numpy() * marginal,
                                 atol=1e-14))
    table = pd.DataFrame({'weight': weights, 'risk_contribution': contributions,
                          'risk_share': contributions / vol})
    fig, ax = _new_figure()
    x = np.arange(len(table))
    width = 0.38
    ax.bar(x - width / 2, table['weight'], width=width, color=SERIES[0], label='Capital weight')
    ax.bar(x + width / 2, table['risk_share'], width=width, color=SERIES[1],
           label='Share of portfolio volatility')
    for position, value in zip(x + width / 2, table['risk_share']):
        ax.annotate(f'{value:.0%}', xy=(position, value), xytext=(0, 4),
                    textcoords='offset points', ha='center', fontsize=11)
    ax.set_xticks(x, table.index)
    ax.yaxis.set_major_formatter(_percent())
    ax.legend(loc='upper right')
    handbook_exhibit(
        fig, title='Capital weights are not risk weights',
        subtitle=f'Synthetic balanced allocation | covariance of monthly log returns '
                 f'{params["risk_start"][:4]}-2025 | portfolio vol {vol:.1%}',
        footer='Euler contributions w_i (Sigma w)_i / sigma from '
               'qis.compute_portfolio_risk_contributions sum to the\nportfolio volatility; '
               'shares are contributions divided by it.')
    return fig, table, check, {'portfolio_vol': vol,
                               'equity_risk_share': float(table['risk_share'].iloc[0])}


def vol_targeting(params: dict):
    """Rolling realised volatility of a regime-scaled asset and of its volatility-targeted version.

    The synthetic equity has nearly constant volatility, so the teaching series multiplies its
    daily returns by an explicit volatility regime (higher in the two stress windows listed in the
    manifest). ``compute_ra_returns`` compares ``vol_target`` with an unannualised EWM volatility,
    so the annual target is passed in per-period units, target / sqrt(252).
    """
    prices = _universe(params)['SEQ_US']
    base = qis.to_returns(prices, freq='B', is_log_returns=False, drop_first=True).dropna()
    multiplier = pd.Series(1.0, index=base.index)
    for start, end, level in params['vol_regimes']:
        multiplier.loc[start:end] = level
    returns = base * multiplier
    per_period_target = params['vol_target'] / np.sqrt(252.0)
    targeted, weights, _ = qis.compute_ra_returns(returns=returns.to_frame(),
                                                  span=params['vol_span'],
                                                  vol_target=per_period_target)
    targeted = targeted.iloc[:, 0].dropna()
    raw = returns.loc[targeted.index]
    window = 63
    rolling = pd.DataFrame({
        'Asset with volatility regimes': raw.rolling(window).std() * np.sqrt(252.0),
        f'Targeted to {params["vol_target"]:.0%}': targeted.rolling(window).std() * np.sqrt(252.0),
    }).dropna()
    lagged = weights.iloc[:, 0].reindex(targeted.index)
    check = bool(np.allclose(targeted, raw * lagged, atol=1e-15)
                 and rolling.iloc[:, 1].std() < 0.5 * rolling.iloc[:, 0].std()
                 and abs(rolling.iloc[:, 1].median() - params['vol_target']) < 0.02)
    fig, ax = _new_figure()
    for color, style, column in zip(SERIES, ('-', '--'), rolling.columns):
        ax.plot(rolling.index, rolling[column], color=color, linewidth=1.5, linestyle=style,
                label=column)
    ax.axhline(params['vol_target'], color=MUTED, linewidth=1.0, linestyle=':')
    ax.yaxis.set_major_formatter(_percent())
    ax.set_ylabel('Trailing three-month realised volatility')
    ax.legend(loc='upper left')
    handbook_exhibit(
        fig, title='Volatility targeting stabilises realised risk',
        subtitle=f'Synthetic US equity scaled by a teaching volatility regime | daily | '
                 f'EWM span {params["vol_span"]} | one-day weight lag',
        footer='Targeted returns from qis.compute_ra_returns: w_t = target / sigma_(t-1), with '
               'the target in per-period units.\nSpikes remain where the EWM estimate lags a '
               'sudden rise in volatility.')
    summary = {column: {'median': float(rolling[column].median()),
                        'std': float(rolling[column].std())} for column in rolling.columns}
    return fig, rolling.resample('W-FRI').last(), check, summary


def _premium_sample(params: dict) -> pd.DataFrame:
    """Quarterly returns of the 60/40 benchmark and the premium assets with their regimes."""
    universe = generate_synthetic_universe(start=params['start'], end=params['end'],
                                           seed=params['seed'], apply_quirks=False)
    prices = pd.concat([universe.benchmark_prices, universe.prices], axis=1)
    prices = prices[params['premium_assets']].loc[params['premium_start']:]
    classifier = qis.BenchmarkReturnsQuantilesRegime(freq='QE')
    return classifier.compute_sampled_returns_with_regime_id(
        prices=prices, benchmark=params['premium_assets'][0])


def convexity_premium(params: dict):
    """Regime contributions of each asset against the Gaussian null of its Bear contribution."""
    from scipy.stats import norm
    from qis.plots.derived.regime_premium import plot_regime_sharpe_decomposition
    from qis.regimes import compute_regime_premium_table

    sampled = _premium_sample(params)
    benchmark = params['premium_assets'][0]
    table = compute_regime_premium_table(sampled, benchmark=benchmark, af=4.0)
    # independent check: numpy moments, the scipy kappa and the OLS form of the adjusted premium
    data = sampled.dropna(subset=['regime'])
    bear = (data['regime'].astype(str) == 'Bear').to_numpy()
    b = data[benchmark].to_numpy()
    kappa = 2.0 * norm.pdf(norm.ppf(0.84))
    checks = []
    for asset in table.index:
        r = data[asset].to_numpy()
        sigma = np.std(r, ddof=1)
        sharpe = 2.0 * np.mean(r) / sigma
        rho = np.corrcoef(r, b)[0, 1]
        contribution = 2.0 * np.mean(bear) * np.mean(r[bear]) / sigma
        premium = contribution - (0.16 * sharpe - kappa * rho)
        slope, intercept = np.polyfit(b, r, 1)
        residual = r - intercept - slope * b
        sharpe_b = 2.0 * np.mean(b) / np.std(b, ddof=1)
        adjusted = (2.0 * np.mean(bear) * np.mean(residual[bear]) / sigma
                    + (np.mean(bear) - 0.16) * (sharpe - rho * sharpe_b))
        row = table.loc[asset]
        checks.append(np.allclose([row['bear_sharpe'], row['convexity_premium'], row['cp_star']],
                                  [contribution, premium, adjusted], atol=1e-12))
        checks.append(abs(row[['bear_sharpe', 'normal_sharpe', 'bull_sharpe']].sum()
                          - row['sharpe']) < 1e-12)
    fig, ax = _new_figure()
    # segment values stay in the table; the plot labels only the premium of each row
    plot_regime_sharpe_decomposition(table, min_label_width=np.inf,
                                     xlabel='Contribution to the Sharpe ratio', legend_loc=None,
                                     ax=ax)
    positions = np.arange(len(table))[::-1]
    for y, (_, row) in zip(positions, table.iterrows()):
        right = row[['bear_sharpe', 'normal_sharpe', 'bull_sharpe']].clip(lower=0.0).sum()
        ax.annotate(f"CP {row['convexity_premium']:+.2f}", xy=(max(right, row['sharpe']), y),
                    xytext=(10, 0), textcoords='offset points', va='center', fontsize=11)
    low, high = ax.get_xlim()
    ax.set_xlim(low, high + 0.18 * (high - low))
    handles, labels = ax.get_legend_handles_labels()
    short = {'Total Sharpe ratio': 'Sharpe ratio', 'Null of the Bear contribution': 'Bear null',
             'Bear contribution': 'Bear', 'Normal contribution': 'Normal',
             'Bull contribution': 'Bull'}
    ax.legend(handles, [short.get(label, label) for label in labels], loc='lower center',
              bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False)
    handbook_exhibit(
        fig, title='Bear contributions against their Gaussian null',
        subtitle=f'Synthetic universe | quarterly returns {params["premium_start"][:4]}-2025 | '
                 f'regimes by {benchmark} quantiles 16% / 84% | af = 4',
        footer='Bars: sqrt(af) p_g m_g / s(r) from qis.regimes.compute_regime_premium_table; '
               'tick: their sum, the Sharpe ratio.\nDiamond: the null 0.16 SR - kappa rho of the '
               f'Bear contribution, kappa = {kappa:.3f}; its gap to the Bear bar is the '
               'convexity premium.')
    summary = {asset: {'convexity_premium': float(table.loc[asset, 'convexity_premium']),
                       'cp_star': float(table.loc[asset, 'cp_star'])} for asset in table.index}
    return fig, table, all(checks), summary


def smart_diversification(params: dict):
    """Bear contribution and Sharpe ratio of funded blends with and without the premium."""
    from qis.regimes import compute_overlay_blend_frontier, compute_regime_premium_table

    sampled = _premium_sample(params)
    benchmark = params['premium_assets'][0]
    table = compute_regime_premium_table(sampled, benchmark=benchmark, af=4.0)
    data = sampled.dropna(subset=['regime'])
    weights = np.linspace(0.0, 1.0, 11)
    rows, checks = [], []
    fig, ax = _new_figure()
    for color, overlay in zip(SERIES, params['overlays']):
        blends = {f'{x:.1f}': (1.0 - x) * data[benchmark] + x * data[overlay] for x in weights}
        frame = pd.concat([data[[benchmark, 'regime']], pd.DataFrame(blends)], axis=1)
        realised = compute_regime_premium_table(frame, benchmark=benchmark,
                                                af=4.0).loc[list(blends)]
        kwargs = dict(sr_b=table.loc[benchmark, 'sharpe'], vol_b=table.loc[benchmark, 'ann_vol'],
                      sr_a=table.loc[overlay, 'sharpe'], vol_a=table.loc[overlay, 'ann_vol'],
                      rho=table.loc[overlay, 'rho'], af=4.0, overlay_weights=weights)
        frontier = compute_overlay_blend_frontier(
            premium_a=table.loc[overlay, 'convexity_premium'], **kwargs)
        at_null = compute_overlay_blend_frontier(premium_a=0.0, **kwargs)
        # the frontier sets the benchmark's own premium to zero; add it back for the realised blends
        benchmark_term = ((1.0 - weights) * table.loc[benchmark, 'ann_vol']
                          / frontier['portfolio_vol'].to_numpy()
                          * table.loc[benchmark, 'convexity_premium'])
        checks.append(np.allclose(frontier['bear_sharpe'].to_numpy() + benchmark_term,
                                  realised['bear_sharpe'].to_numpy(), atol=1e-12))
        checks.append(np.allclose(frontier['sharpe'].to_numpy(), realised['sharpe'].to_numpy(),
                                  atol=1e-12))
        null_bear = at_null['bear_sharpe'].to_numpy() + benchmark_term
        ax.plot(realised['bear_sharpe'], realised['sharpe'], color=color, marker='o',
                linewidth=2.0, label=overlay)
        ax.plot(null_bear, realised['sharpe'], color=color, linestyle='--', linewidth=1.5)
        ax.annotate(f'100% {overlay}', xy=(realised['bear_sharpe'].iloc[-1],
                                           realised['sharpe'].iloc[-1]),
                    xytext=(6, -14), textcoords='offset points', color=color, fontsize=11)
        rows.append(pd.DataFrame({'overlay': overlay, 'overlay_weight': weights,
                                  'sharpe': realised['sharpe'].to_numpy(),
                                  'benchmark_corr': realised['rho'].to_numpy(),
                                  'bear_sharpe': realised['bear_sharpe'].to_numpy(),
                                  'bear_sharpe_at_null': null_bear}))
    from matplotlib.lines import Line2D
    ax.scatter([table.loc[benchmark, 'bear_sharpe']], [table.loc[benchmark, 'sharpe']],
               color='black', marker='D', s=50, zorder=4, label=f'100% {benchmark}')
    ax.axvline(0.0, color=MUTED, linewidth=1.0)
    ax.set_xlabel('Bear contribution to the Sharpe ratio')
    ax.set_ylabel('Sharpe ratio')
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color='black', linewidth=2.0),
                Line2D([], [], color='black', linewidth=1.5, linestyle='--')]
    labels += ['realised', 'overlay at its null']
    low, high = ax.get_ylim()
    ax.set_ylim(low - 0.35 * (high - low), high)
    ax.legend(handles, labels, loc='lower right', ncol=3)
    handbook_exhibit(
        fig, title='Diversifying through correlation and through convexity',
        subtitle=f'Synthetic universe | quarterly returns {params["premium_start"][:4]}-2025 | '
                 f'funded blends (1 - x) {benchmark} + x overlay, x = 0, 0.1, ..., 1',
        footer='Solid: realised Bear contribution and Sharpe ratio of each blend. Dashed: the '
               'same blends with the overlay\'s convexity\npremium set to zero, from '
               'qis.regimes.compute_overlay_blend_frontier; the horizontal gap is '
               'x sigma_a CP_a / sigma_p.')
    table_out = pd.concat(rows, ignore_index=True)
    summary = {overlay: float(table.loc[overlay, 'convexity_premium'])
               for overlay in params['overlays']}
    return fig, table_out, all(checks), summary


def fx_hedging_results(params: dict) -> dict:
    """Compute the teaching hedge comparisons and verify forward wealth independently.

    Synthetic assets come from the frozen universe. CHF per USD is a stated power of the
    synthetic Treasury price, not an observed currency or a fitted currency model. All actual
    hedge decisions, NAVs and performance statistics use the public qis implementations.
    """
    cfg = params['fx_hedging']
    prices = _universe(params)
    cross = (prices[cfg['fx_proxy']] / prices[cfg['fx_proxy']].iloc[0]) ** cfg['fx_power']
    fx = qis.FxRatesData(
        fx_spots=pd.DataFrame({'USD': 1.0, 'CHF': 1.0 / cross}),
        domestic_rates=pd.DataFrame({'USD': cfg['usd_rate'], 'CHF': cfg['chf_rate']},
                                    index=prices.index),
    )
    forward = fx.get_forward_rate_for_local_ccy(
        local_ccy='USD', reference_ccy='CHF', freq='ME', is_log_returns=False)
    sample = qis.TimePeriod(cfg['report_start'], params['end'])
    metrics = qis.compute_multi_asset_fx_hedging(
        asset_prices=prices[cfg['assets']], fx_rates_data=fx, time_period=sample,
        local_ccys='USD', reference_ccy='CHF', freq='ME', span=cfg['span'],
        risk_aversion_lambda=cfg['risk_aversion'], min_max_hedge=(0.0, 1.0),
    )
    names = ['Unhedged', '50% hedge', '100% hedge', 'Beta hedge', 'Carry hedge', 'Optimal']
    report_names = ['h=0.0', 'h=0.5', 'h=1.0', 'Beta-Hedged', 'Carry-Hedged', 'Optimal-Hedged']
    checks = {'hedge_rules': True, 'lagged_forward_payoff': True,
              'performance_reference': True}
    panels, performance, single_hedges = {}, [], None
    for asset in cfg['assets']:
        arguments = dict(asset_price_local_ccy=prices[asset],
                         local_to_reference_fx_rate=cross,
                         forward_rate_for_local_ccy=forward, freq='ME')
        optimal, carry, beta = qis.compute_fx_optimal_hedge(
            **arguments, span=cfg['span'], risk_aversion_lambda=cfg['risk_aversion'],
            min_max_hedge=(0.0, 1.0))
        reported, loading = qis.compute_fx_vol_beta(
            asset_price_local_ccy=prices[asset], local_to_reference_fx_rate=cross,
            freq='ME', span=cfg['span'])
        _, fx_return = qis.compute_local_and_fx_return(
            prices[asset], cross, freq='ME', is_log_returns=True)
        reference_vol = fx_return.ewm(span=cfg['span']).std() * np.sqrt(12)
        np.testing.assert_allclose(reported, reference_vol, atol=1e-12, rtol=0)
        # Reconstruct the hedge decision scale independently of the reported volatility.
        mean = fx_return.ewm(span=cfg['span'], adjust=False, ignore_na=True).mean()
        squared = (fx_return - mean) ** 2
        seeded = pd.Series(np.r_[0.08**2 / 12, squared.to_numpy()])
        variance = seeded.ewm(span=cfg['span'], adjust=False, ignore_na=True).mean()
        vol = pd.Series(np.sqrt(12 * variance.to_numpy()[1:]), index=fx_return.index)
        vol = vol.where(fx_return.notna().cummax())
        aligned = pd.concat([vol.rename('vol'), loading.rename('beta'),
                             forward.rename('forward')], axis=1, sort=True).ffill().asfreq('ME')
        maturity = pd.date_range(aligned.index[0], periods=len(aligned) + 1, freq='ME')
        tau = pd.Series(np.diff(maturity.values) / np.timedelta64(1, 'D') / 365.0,
                        index=aligned.index)
        annual_cost = (1.0 - 1.0 / (1.0 + aligned['forward'])) / tau
        tilt = annual_cost / (2.0 * cfg['risk_aversion'] * aligned['vol'] ** 2)
        # Closed-form objective checks, independent of the hedge constructor's cost helper.
        expected = [1.0 + aligned['beta'] - tilt, 1.0 - tilt, 1.0 + aligned['beta']]
        for actual, reference in zip((optimal, carry, beta), expected):
            checks['hedge_rules'] &= bool(np.allclose(
                actual, reference.clip(0.0, 1.0), atol=1e-12, equal_nan=True))
        hedge_rules = [0.0, 0.5, 1.0, beta, carry, optimal]
        navs = {}
        monthly = pd.concat([prices[asset].rename('asset'), cross.rename('spot')],
                            axis=1).resample('ME').last()
        for name, hedge in zip(names, hedge_rules):
            nav, returns = qis.compute_performance_of_local_ccy_asset_in_reference_ccy(
                **arguments, hedge_ratio=hedge, is_log_returns=False)
            h = (pd.Series(hedge, index=monthly.index) if isinstance(hedge, float)
                 else hedge.reindex(monthly.index).ffill()).shift(1)
            contracted = forward.reindex(monthly.index).ffill().shift(1)
            # Independent terminal-wealth identity: P_t/P_(t-1) * S_t/S_(t-1)
            # plus the short forward's h * (F_(t-1)/S_(t-1) - S_t/S_(t-1)).
            gross_spot = monthly['spot'] / monthly['spot'].shift(1)
            gross = (monthly['asset'] / monthly['asset'].shift(1) * gross_spot
                     + h * (1.0 / (1.0 + contracted) - gross_spot))
            gross.iloc[0] = 1.0
            reference_nav = np.cumprod(gross.fillna(1.0).to_numpy())
            checks['lagged_forward_payoff'] &= bool(
                np.allclose(returns, gross - 1.0, atol=1e-12, equal_nan=True)
                and np.allclose(nav, reference_nav, rtol=1e-11, atol=1e-12))
            navs[name] = sample.locate(nav)
        panel = pd.DataFrame(navs)
        panel = panel / panel.iloc[0]
        panels[asset] = panel
        years = (panel.index[-1] - panel.index[0]).days / 365.25
        pa = panel.iloc[-1].to_numpy() ** (1.0 / years) - 1.0
        log_vol = np.std(np.diff(np.log(panel.to_numpy()), axis=0), axis=0, ddof=1)
        log_vol *= np.sqrt(12.0)
        for key, reference in [('pas', pa), ('vols', log_vol), ('sharpes', pa / log_vol)]:
            checks['performance_reference'] &= bool(np.allclose(
                metrics[key].loc[asset, report_names], reference, rtol=1e-10, atol=1e-12))
        for name, report_name in zip(names, report_names):
            performance.append({'asset': asset, 'strategy': name,
                                'pa_return': float(metrics['pas'].loc[asset, report_name]),
                                'log_vol': float(metrics['vols'].loc[asset, report_name]),
                                'sharpe_pa_rf0': float(metrics['sharpes'].loc[asset, report_name])})
        if asset == cfg['single_asset']:
            single_hedges = sample.locate(pd.concat(
                [optimal.rename('Optimal'), beta.rename('Beta hedge'),
                 carry.rename('Carry hedge')], axis=1))
    return {'navs': panels[cfg['single_asset']], 'all_navs': panels,
            'hedges': single_hedges, 'performance': pd.DataFrame(performance),
            'checks': checks, 'fx_data': fx, 'prices': prices[cfg['assets']]}


def fx_hedge_strategies(params: dict):
    """Single-asset optimal/beta/carry hedge decisions and the six realised NAV paths."""
    result = fx_hedging_results(params)
    cfg = params['fx_hedging']
    fig, axes = _new_figure(nrows=2)
    qis.plot_time_series(
        result['hedges'], ax=axes[0], colors=list(SERIES), linestyles=['-', '--', ':'],
        linewidth=1.8, legend_stats=qis.LegendStats.NONE, var_format='{:.0%}',
        x_date_freq='3YE', date_format='%Y', ylabel='Opening principal hedged',
        legend_loc='upper right')
    qis.plot_time_series(
        result['navs'], ax=axes[1],
        colors=[MUTED, '#984ea3', '#a6761d', SERIES[1], SERIES[2], SERIES[0]],
        linestyles=['--', ':', '-.', '--', ':', '-'], linewidth=1.8,
        legend_stats=qis.LegendStats.NONE, var_format='{:.1f}',
        x_date_freq='3YE', date_format='%Y', ylabel='CHF NAV, initially 1',
        legend_loc='upper left', ncols=3)
    axes[0].set_ylim(-0.03, 1.03)
    handbook_exhibit(
        fig, title='Optimal, beta and carry currency hedges',
        subtitle=f'Synthetic {cfg["single_asset"]} in USD, viewed in CHF | '
                 '31 Dec 2010-31 Dec 2025 | monthly decisions',
        footer='36-month EWMA log-return estimates; hedge ratios clipped to [0, 1].\n'
               'Simple-payoff NAVs use the previous month-end hedge; no additional trading costs.',
        size=(10.0, 9.0))
    for ax in axes:
        ax.tick_params(axis='x', labelrotation=0)
        ax.get_legend().get_frame().set_facecolor('white')
        ax.get_legend().get_frame().set_alpha(0.95)
    table = pd.concat([result['hedges'].add_prefix('hedge_'),
                       result['navs'].add_prefix('nav_')], axis=1)
    table.index.name = 'date'
    summary = result['performance'].loc[
        result['performance']['asset'].eq(cfg['single_asset'])]
    summary = summary.set_index('strategy').drop(columns='asset').to_dict(orient='index')
    summary['last_hedges'] = result['hedges'].iloc[-1].to_dict()
    return fig, table, all(result['checks'].values()), summary


def fx_hedge_performance(params: dict):
    """Multi-asset performance tables for fixed, beta, carry and optimal currency hedges."""
    from matplotlib.colors import LinearSegmentedColormap

    result = fx_hedging_results(params)
    table = result['performance']
    strategies = result['navs'].columns
    fig, axes = _new_figure(nrows=3)
    cmap = LinearSegmentedColormap.from_list('fx_preview', ['#f3f7fb', '#bad1ed'])
    for ax, column, label, fmt in zip(
            axes, ['pa_return', 'log_vol', 'sharpe_pa_rf0'],
            ['Geometric return p.a.', 'Annualised monthly log-return volatility',
             'Compounded-return Sharpe (rf = 0)'], ['{:.1%}', '{:.1%}', '{:.2f}']):
        values = table.pivot(index='asset', columns='strategy', values=column)
        values = values.reindex(index=params['fx_hedging']['assets'], columns=strategies)
        qis.plot_heatmap(values, ax=ax, cmap=cmap, var_format=fmt, fontsize=11,
                         top_x_label=False, labelpad=4)
        ax.text(0.0, 1.06, label, transform=ax.transAxes, fontsize=12, weight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(axis='x', rotation=0)
    handbook_exhibit(
        fig, title='Currency hedging across four synthetic assets',
        subtitle='USD assets viewed in CHF | 31 Dec 2010-31 Dec 2025 | six strategies',
        footer='The FX cross and 3.5% USD / 3.0% CHF annual rates are synthetic.\n'
               'Sharpe = geometric p.a. return / annualised monthly log volatility; '
               'no cash deduction.',
        size=(10.0, 10.0))
    for ax in axes:
        ax.grid(False)
    summary = table.set_index(['asset', 'strategy']).to_dict(orient='index')
    summary = {f'{asset}|{strategy}': values for (asset, strategy), values in summary.items()}
    return fig, table, all(result['checks'].values()), summary


def _percent():
    """Percent tick formatter."""
    from matplotlib.ticker import PercentFormatter
    return PercentFormatter(xmax=1.0, decimals=0)


FIGURES = {
    'handbook_ewm_kernels.png': ('ewm_kernels', ewm_kernels),
    'handbook_pca_eigenvalues.png': ('pca_eigenvalues', pca_eigenvalues),
    'handbook_smoothed_acf.png': ('smoothed_acf', smoothed_acf),
    'handbook_sharpe_wedge.png': ('sharpe_wedge', sharpe_wedge),
    'handbook_drawdown.png': ('drawdown_path', drawdown_path),
    'handbook_regime_sharpe.png': ('regime_sharpe', regime_sharpe),
    'handbook_bootstrap_frequencies.png': ('bootstrap_frequencies', bootstrap_frequencies),
    'handbook_fee_navs.png': ('fee_navs', fee_navs),
    'handbook_benchmark_regression.png': ('benchmark_regression', benchmark_regression),
    'handbook_holdings_alpha_beta.png': ('holdings_alpha_beta', holdings_alpha_beta),
    'handbook_risk_contributions.png': ('risk_contributions', risk_contributions),
    'handbook_vol_targeting.png': ('vol_targeting', vol_targeting),
    'handbook_convexity_premium.png': ('convexity_premium', convexity_premium),
    'handbook_smart_diversification.png': ('smart_diversification', smart_diversification),
    'handbook_fx_hedge_strategies.png': ('fx_hedge_strategies', fx_hedge_strategies),
    'handbook_fx_hedge_performance.png': ('fx_hedge_performance', fx_hedge_performance),
}


def produce(spec: dict) -> dict:
    """Return all handbook figures, their supporting tables and independent checks."""
    params = spec['parameters']
    figures, tables, checks, summary = {}, {}, {}, {}
    for filename, (name, builder) in FIGURES.items():
        figure, table, check, details = builder(params)
        figures[filename] = figure
        tables[name] = table
        checks[name] = bool(check)
        summary[name] = details
    return {'figures': figures, 'tables': tables, 'checks': checks,
            'parameters': params, 'summary': summary}
