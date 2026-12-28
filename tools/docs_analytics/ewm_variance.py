"""Numerical tables for docs/ewm_variance_convention.md, separate from the PNG registry.

Each producer returns table rows and the quantitative statements that accompany them.
Run the ewm_variance cases of documentation_analytics_test.py to check the published text.
"""

import numpy as np
import pandas as pd

import qis
from qis.datasets.synthetic import generate_synthetic_universe

SPAN = 52
DECAY = (SPAN - 1) / (SPAN + 1)
Exhibit = tuple[list[list[str]], list[str]]


def long_run() -> Exhibit:
    """Stationary variance and square-root levels relative to the adjusted estimator."""
    rows, statements = [], []
    for span in (12, 36, 52, 260):
        k = (span - 1) ** 2 / (span * (span + 1))
        rows.append([str(span), f'{k:.3f}', f'−{1 - np.sqrt(k):.1%}', '1', '1'])
        if span != 260:
            statements.append(f'{1 / k:.3f} and {1 / np.sqrt(k) - 1:.1%} at span {span}')
    return rows, statements


def _second_moment(values: np.ndarray) -> np.ndarray:
    """Historical zero-seeded covariance, including its reset policy on missing rows."""
    return qis.compute_ewm_covar_tensor(
        a=values, span=SPAN, nan_backfill=qis.NanBackfill.ZERO_FILL,
        mean_adj_type=qis.MeanAdjType.NONE,
    )


def _forecast(values: np.ndarray) -> np.ndarray:
    """Undo contemporaneous centring to recover the prior-mean errors used in 6.5.0."""
    centred = qis.compute_rolling_mean_adj(
        data=values, span=SPAN, init_type=qis.InitType.ZERO,
        mean_adj_type=qis.MeanAdjType.EWMA,
    )
    return _second_moment((centred / DECAY) * np.sqrt(SPAN / (SPAN + 1)))


def start() -> Exhibit:
    """Compare six early estimates on the original 50 batches of 40 return paths."""
    rng = np.random.default_rng(12)
    sigma = 0.02
    counts = np.array([4, 13, 26, 52, 104, 208])
    levels = np.zeros((len(counts), 3))
    for _ in range(50):
        values = rng.normal(0.0, sigma, (400, 40))
        centred = qis.compute_rolling_mean_adj(data=values, span=SPAN, init_type=qis.InitType.X0)
        old = _second_moment(centred[1:])[counts - 2]
        forecast = _forecast(values)[counts - 1]
        adjusted = qis.compute_ewm_covar_tensor(
            a=values, span=SPAN, mean_adj_type=qis.MeanAdjType.EWMA,
        )[counts - 1]
        variances = np.diagonal(adjusted, axis1=1, axis2=2)
        oracle = pd.DataFrame(values).ewm(span=SPAN).var().to_numpy()[counts - 1]
        np.testing.assert_allclose(variances, oracle, atol=1e-16, rtol=1e-12)
        for j, matrices in enumerate((old, forecast, adjusted)):
            levels[:, j] += np.trace(matrices, axis1=1, axis2=2) / (2000 * sigma**2)
    rows = [[str(k), *(f'{x:.3f}' for x in row)] for k, row in zip(counts, levels)]
    expected = (1 - DECAY**counts) * (1 - (1 - DECAY) * DECAY**(counts - 1) / 2)
    statements = [f'{v:.2f} after {n} returns' for n, v in zip(counts[1:4], expected[1:4])]
    return rows, statements


def late_starter() -> Exhibit:
    """Compare the same available assets on the historical and current quarterly grids."""
    prices = generate_synthetic_universe().prices
    returns = qis.to_returns(prices=prices, is_log_returns=True, drop_first=True, freq='W-WED')
    current = qis.estimate_rolling_ewma_covar(
        prices=prices, returns_freq='W-WED', rebalancing_freq='QE', span=SPAN, demean=True,
    )
    historical = 52 * _forecast(returns.to_numpy(dtype=float))
    late = returns.notna().idxmax().idxmax()
    first = returns[late].first_valid_index()
    dates = [d for d in current if d >= first]
    j = returns.columns.get_loc(late)
    rows = []
    for date in (dates[0], dates[1], dates[3], dates[7], dates[-1]):
        old = historical[returns.index.get_loc(date)]
        new = current[date].to_numpy()
        held = np.isfinite(np.diag(old)) & np.isfinite(np.diag(new))
        n = returns.loc[:date, late].count()
        marginal = [f'{np.sqrt(a[j, j]):.2%}' for a in (old, new)]
        # For equal weights the portfolio variance is the mean of all matrix entries.
        portfolio = [f'{np.sqrt(a[np.ix_(held, held)].mean()):.2%}' for a in (old, new)]
        rows.append([str(date.date()), str(n), *marginal, *portfolio])
    full_vol = returns[late].std() * np.sqrt(52)
    return rows, [f'`{late}` starts on {first.date()}', f'full-sample volatility is {full_vol:.1%}']


def _regression_batch(draws: np.ndarray, span: int, p: int, n: int) -> np.ndarray:
    """Use one set of slopes for both residual sums, allowing a new weighted intercept."""
    x = draws[:, :n * p].reshape(-1, n, p)
    y = 0.2 + x @ np.full(p, 0.4) + draws[:, n * p:]
    data = np.concatenate((x, y[..., None]), axis=2)
    decay = (span - 1) / (span + 1)
    w = decay ** np.arange(n - 1, -1, -1)
    w /= w.sum()
    # Pandas adjust=True over time for all simulations in this batch.
    panel = data.transpose(1, 0, 2).reshape(n, -1)
    centred = panel - pd.DataFrame(panel).ewm(span=span).mean().to_numpy()
    centred = centred.reshape(n, -1, p + 1).transpose(1, 0, 2)
    f, z = centred[:, :, :p], centred[:, :, p:]
    fw = f.swapaxes(1, 2) * w
    beta = np.linalg.solve(fw @ f, fw @ z)
    mean_square = (z - f @ beta).squeeze(-1) ** 2 @ w
    residual = y - (x @ beta).squeeze(-1)
    residual -= (residual @ w)[:, None]
    design = np.concatenate((np.ones_like(y[..., None]), x), axis=2)
    xw = design.swapaxes(1, 2) * w
    hat = np.linalg.solve(xw @ design, xw @ xw.swapaxes(1, 2))
    h = np.trace(hat, axis1=1, axis2=2)
    return np.column_stack((mean_square, (residual**2 @ w) / (1 - h)))


def regression() -> Exhibit:
    """Simulate unit residual variance with 8,000 paths per design and fixed RNG order."""
    rng = np.random.default_rng(77)
    rows = []
    for span, p, n in ((36, 2, 360), (36, 4, 360), (12, 2, 160), (12, 4, 160),
                       (36, 3, 24), (12, 3, 12)):
        batches = [_regression_batch(rng.standard_normal((200, n * (p + 1))), span, p, n)
                   for _ in range(40)]
        values = np.vstack(batches).mean(axis=0)
        rows.append([str(span), str(p), str(n), *(f'{v:.3f}' for v in values)])
    return rows, []


TABLE_PRODUCERS = {f.__name__: f for f in (long_run, start, late_starter, regression)}


def gaussian_volatility(span: int) -> float:
    """Mean Gaussian volatility from the Laplace transform of a quadratic form.

    For unit variance the form has matrix (diag(p) - pp') / (1 - p'p).
    Apply the determinant lemma and integrate (1 - L(1/u**2)) / sqrt(pi)
    over positive u with the change of variable u = x / (1 - x).
    """
    decay = (span - 1) / (span + 1)
    p = decay ** np.arange(20 * span)
    p /= p.sum()
    nodes, weights = np.polynomial.legendre.leggauss(64)
    x = (nodes + 1) / 2
    scale = 2 * ((1 - x) / x) ** 2 / (1 - p @ p)
    terms = scale[:, None] * p
    log_det = np.log1p(terms).sum(axis=1) + np.log((p / (1 + terms)).sum(axis=1))
    return float(weights @ (-np.expm1(-log_det / 2) / (1 - x) ** 2) / (2 * np.sqrt(np.pi)))


def indefinite_count() -> int:
    """Count negative eigenvalues of pairwise pandas covariances on ragged panels."""
    rng = np.random.default_rng(12)
    root = np.linalg.cholesky(0.6 + 0.4 * np.eye(8))
    count = 0
    for trial in range(1000):
        panel = rng.standard_normal((400, 8)) @ root.T
        panel[:-26, -1] = np.nan
        panel[:-52, -2] = np.nan
        # Last 26 rows for pairs involving the newest series, last 52 for the
        # next series and the entire history for all remaining pairs.
        pairwise = np.empty((8, 8))
        for size, n in ((8, 26), (7, 52), (6, 400)):
            weights = DECAY ** np.arange(n - 1, -1, -1)
            pairwise[:size, :size] = np.cov(panel[-n:, :size].T, aweights=weights)
        if trial == 0:
            pandas_cov = pd.DataFrame(panel).ewm(span=SPAN).cov().iloc[-8:]
            np.testing.assert_allclose(pairwise, pandas_cov, atol=1e-12, rtol=0)
        count += int(np.linalg.eigvalsh(pairwise)[0] < -1e-12)
    return count


def limitations() -> list[str]:
    """Quantify departures from the complete, independent Gaussian benchmark."""
    span = 12
    product = 0.3 * (span - 1) / (span + 1)
    level = 1 - 2 * product / ((span - 1) * (1 - product))
    return [
        f'{indefinite_count()} of 1,000 panels',
        f'{level:.2f} of unconditional variance',
        *(f'{gaussian_volatility(n):.3f} at span {n}' for n in (12, 36, 52)),
        *(f'{np.sqrt(2 / (n - 1)):.0%} at span {n}' for n in (36, 12)),
    ]
