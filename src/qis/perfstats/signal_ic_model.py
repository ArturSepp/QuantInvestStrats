"""Gaussian moments of a portfolio with positions proportional to formation signals.

For one holding period the signal portfolio return is sum_i w_i s_i r_i. Cross-covariance
rows are signals and columns are subsequent returns. The equal-correlation model uses standardised
signals and returns; the general model retains the units of its inputs. The serial model
is for one asset with an AR(1) signal. All Sharpe ratios use additive signal portfolio returns.

The general moments specialise Firoozye, Tan and Zohren (2023), *Canonical portfolios*,
doi:10.1016/j.jbankfin.2023.106952. The timing and selection legs, breadth and serial model
follow *From Signal IC to Portfolio Sharpe Ratio* (December 2026), Propositions 1–5.
"""
from dataclasses import dataclass
from math import asin, copysign, expm1, inf, log, nan, pi, sqrt

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalPortfolioMoments:
    """Population mean and variance of the single-period signal portfolio return."""

    mean: float
    variance: float

    def sharpe(self, periods_per_year: float = 1., *, variance_ratio: float = 1.) -> float:
        """Scale the arithmetic Sharpe to the specified horizon.

        Args:
            periods_per_year: Periods in the reporting horizon; one returns the per-period ratio.
            variance_ratio: Variance of their sum divided by periods times one-period variance.
                A ratio of one assumes serially uncorrelated signal portfolio returns. For the
                AR(1) model pass the ratio from compute_signal_variance_ratio at the same horizon.

        Returns:
            Mean divided by standard deviation, times sqrt(periods_per_year / variance_ratio).
            A signal portfolio return with zero variance has an undefined Sharpe (NaN).
        """
        if not np.isfinite(periods_per_year) or periods_per_year <= 0:
            raise ValueError('periods_per_year must be finite and positive')
        if not np.isfinite(variance_ratio) or variance_ratio <= 0:
            raise ValueError('variance_ratio must be finite and positive')
        if self.variance == 0:
            return nan
        return self.mean / sqrt(self.variance) * sqrt(periods_per_year / variance_ratio)


@dataclass(frozen=True)
class SignalPortfolioModel:
    """Equal-weight Gaussian portfolio and its common and cross-sectional legs.

    Attributes:
        portfolio: The full signal portfolio return, including any static position.
        timing: Product of average signal and average return, including their means.
        selection: Cross-sectional covariance of signal and return with divisor N.
        active: Portfolio after subtracting the fixed mean-signal position.
        effective_breadth: N / (1 + (N-1) rho_s rho_r), NaN if undefined.
        timing_correlation: Correlation of the common signal and return modes.
        selection_correlation: Correlation of the signal and return contrasts. This is the
            population parameter of the dated Pearson IC under this model. Absent and
            zero-variance modes have undefined correlations (NaN).
    """

    portfolio: SignalPortfolioMoments
    timing: SignalPortfolioMoments
    selection: SignalPortfolioMoments
    active: SignalPortfolioMoments
    effective_breadth: float
    timing_correlation: float
    selection_correlation: float


def _integer(value: int, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _correlations(*values: float) -> None:
    if not all(-1. <= value <= 1. for value in values):
        raise ValueError('correlations must be finite and in [-1, 1]')


def _mode_correlation(cov: float, var_s: float, var_r: float) -> float:
    bound = sqrt(var_s) * sqrt(var_r)
    if abs(cov) > bound * (1 + 8 * np.finfo(float).eps):
        raise ValueError('signal and return correlations give an inadmissible covariance block')
    return float(np.clip(cov / bound, -1., 1.)) if bound else nan


def _common_eigenvalue(others: int, rho: float) -> float:
    """Evaluate 1 + (N-1)rho at and near the admissible lower boundary."""
    if others and rho < 0:
        lower = -1. / others
        if rho < lower:
            raise ValueError('pairwise correlation below the equal-correlation lower bound')
        return others * (rho - lower)
    return 1. + others * rho


def compute_signal_effective_breadth(n_assets: int, mean_correlation_product: float) -> float:
    """Effective breadth of a standardised, equal-weight signal portfolio.

    Args:
        n_assets: Asset count. A single asset has breadth one.
        mean_correlation_product: Average of Corr(s_i,s_j) * Corr(r_i,r_j) across distinct
            asset pairs. Under equal correlations this is rho_s * rho_r.

    Returns:
        N / (1 + (N-1) * mean_correlation_product), or NaN at a zero denominator.
        The Sharpe also depends on own and cross-asset predictability.
    """
    _integer(n_assets, 'n_assets', 1)
    _correlations(mean_correlation_product)
    denominator = _common_eigenvalue(int(n_assets) - 1, mean_correlation_product)
    return n_assets / denominator if denominator > 0. else nan


def compute_signal_portfolio(
        n_assets: int, rho_s: float, rho_r: float, ic: float, cross_ic: float = 0., *,
        signal_mean: float = 0., return_mean: float = 0.,
) -> SignalPortfolioModel:
    """Compute the equal-correlation Gaussian portfolio in constant space.

    Args:
        n_assets: Number of assets. With one asset the selection leg is identically zero.
        rho_s: Pairwise signal correlation on distinct assets.
        rho_r: Pairwise return correlation on distinct assets.
        ic: Correlation of an asset's signal with its own next-period return.
        cross_ic: Correlation of a signal with another asset's next-period return.
        signal_mean: Common mean of signals with unit variance.
        return_mean: Common mean of returns with unit variance.

    Returns:
        Signal portfolio return moments, leg correlations and effective breadth. Each moments
        object has a sharpe() method. The timing and selection means and variances add.

    Raises:
        ValueError: For nonfinite means or an inadmissible joint correlation model.
    """
    _integer(n_assets, 'n_assets', 1)
    _correlations(rho_s, rho_r, ic, cross_ic)
    if not np.isfinite([signal_mean, return_mean]).all():
        raise ValueError('signal_mean and return_mean must be finite')
    others = int(n_assets) - 1
    # Variances/covariance of the averages; the contrast modes have multiplicity N-1.
    vs = _common_eigenvalue(others, rho_s) / n_assets
    vr = _common_eigenvalue(others, rho_r) / n_assets
    cov = (ic + others * cross_ic) / n_assets
    if vs == 0. or vr == 0.:
        rounding = np.finfo(float).eps * (abs(ic) + abs(others * cross_ic)) / n_assets
        if abs(cov) <= rounding:
            cov = 0.
    timing_corr = _mode_correlation(cov, vs, vr)
    spread = ic - cross_ic
    selection_corr = _mode_correlation(spread, 1. - rho_s, 1. - rho_r) if others else nan
    fraction = others / n_assets
    selection = SignalPortfolioMoments(fraction * spread, fraction / n_assets * (
        (1. - rho_s) * (1. - rho_r) + spread**2))
    timing_var = vs * vr + cov**2
    active = SignalPortfolioMoments(ic, timing_var + selection.variance + return_mean**2 * vs)
    linear_var = signal_mean**2 * vr + return_mean**2 * vs + 2 * signal_mean * return_mean * cov
    static_mean = signal_mean * return_mean
    timing = SignalPortfolioMoments(cov + static_mean, timing_var + max(0., linear_var))
    total = SignalPortfolioMoments(ic + static_mean, timing.variance + selection.variance)
    breadth = compute_signal_effective_breadth(n_assets, rho_s * rho_r)
    return SignalPortfolioModel(total, timing, selection, active, breadth,
                                timing_corr, selection_corr)


def compute_signal_sharpe_limit(rho_s: float, rho_r: float, ic: float, cross_ic: float = 0., *,
                                periods_per_year: float = 1.) -> float:
    """Large-universe Sharpe of the centred, equal-correlation signal portfolio.

    Args:
        rho_s: Fixed pairwise signal correlation, nonnegative in the large-universe limit.
        rho_r: Fixed pairwise return correlation, nonnegative in the large-universe limit.
        ic: Own-asset population IC.
        cross_ic: Cross-asset population IC.
        periods_per_year: Annualisation factor for serially uncorrelated signal portfolio returns.

    Returns:
        Annualised limiting Sharpe. With zero variance floor the limit is zero for zero IC
        and signed infinity otherwise.
    """
    _correlations(rho_s, rho_r, ic, cross_ic)
    if min(rho_s, rho_r) < 0.:
        raise ValueError('large-universe pairwise correlations must be nonnegative')
    _mode_correlation(cross_ic, rho_s, rho_r)
    _mode_correlation(ic - cross_ic, 1. - rho_s, 1. - rho_r)
    floor = rho_s * rho_r + cross_ic**2
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError('periods_per_year must be finite and positive')
    if floor == 0.:
        return copysign(inf, ic) if ic else 0.
    return sqrt(periods_per_year) * ic / sqrt(floor)


def compute_gaussian_signal_moments(
        weights: np.ndarray | pd.Series, signal_cov: np.ndarray | pd.DataFrame,
        return_cov: np.ndarray | pd.DataFrame, signal_return_cov: np.ndarray | pd.DataFrame, *,
        signal_mean: np.ndarray | pd.Series | None = None,
        return_mean: np.ndarray | pd.Series | None = None,
) -> SignalPortfolioMoments:
    """Compute Gaussian moments for arbitrary weights, means and joint covariance blocks.

    Args:
        weights: Asset weights in the signal portfolio return sum_i w_i s_i r_i, used as supplied.
        signal_cov: Covariance of the signals.
        return_cov: Covariance of the next-period returns.
        signal_return_cov: Cov(s_i, r_j) with signals on rows. This block may be asymmetric.
        signal_mean: Per-asset population signal means, default zero.
        return_mean: Per-asset population return means, default zero.

    Returns:
        Population moments of the signal portfolio return. Use .sharpe() for the predicted Sharpe.

    Raises:
        ValueError: For invalid shapes, nonfinite inputs or invalid covariance blocks.
            Use positional arrays or labelled pandas objects throughout. Every labelled axis
            must match the unique weight index in the same order.
    """
    labelled = isinstance(weights, pd.Series)
    if labelled and not weights.index.is_unique:
        raise ValueError('weight labels must be unique')
    n = len(weights)
    if n == 0:
        raise ValueError('weights must be nonempty')

    def array(value, name, matrix=False):
        shape = (n, n) if matrix else (n,)
        if labelled:
            expected = pd.DataFrame if matrix else pd.Series
            if (not isinstance(value, expected) or not value.index.equals(weights.index)
                    or (matrix and not value.columns.equals(weights.index))):
                raise ValueError(f'{name} labels must match weights')
        elif isinstance(value, (pd.Series, pd.DataFrame)):
            raise ValueError(f'{name} has labels but weights are positional')
        if np.iscomplexobj(value):
            raise ValueError(f'{name} must be real')
        result = np.asarray(value, dtype=float)
        if result.shape != shape or not np.isfinite(result).all():
            raise ValueError(f'{name} must have shape {shape} and finite values')
        return result

    w = array(weights, 'weights')
    cs = array(signal_cov, 'signal_cov', matrix=True)
    cr = array(return_cov, 'return_cov', matrix=True)
    cross = array(signal_return_cov, 'signal_return_cov', matrix=True)
    ms = np.zeros(n) if signal_mean is None else array(signal_mean, 'signal_mean')
    mr = np.zeros(n) if return_mean is None else array(return_mean, 'return_mean')
    if not (np.allclose(cs, cs.T, rtol=1e-12, atol=0.) and
            np.allclose(cr, cr.T, rtol=1e-12, atol=0.)):
        raise ValueError('signal_cov and return_cov must be symmetric')
    joint = np.block([[cs, cross], [cross.T, cr]])
    diagonal = joint.diagonal()
    if (diagonal < 0.).any() or joint[diagonal == 0.].any():
        raise ValueError('variances must be nonnegative and zero-variance rows must be zero')
    scales = np.sqrt(np.where(diagonal > 0., diagonal, 1.))
    corr = joint / scales[:, None] / scales[None, :]
    if np.linalg.eigvalsh(corr)[0] < -64 * n * np.finfo(float).eps:
        raise ValueError('joint covariance must be positive semidefinite')

    # Isserlis pairs Cov(s_i,r_j) with Cov(s_j,r_i), including for short positions.
    product_cov = cs * cr + cross * cross.T
    linear_weights = np.concatenate((w * mr, w * ms))
    variance = w @ product_cov @ w + linear_weights @ joint @ linear_weights
    return SignalPortfolioMoments(float(w @ (cross.diagonal() + ms * mr)), max(0., float(variance)))


def compute_expected_dated_rank_ic(n_assets: int, selection_correlation: float) -> float:
    """Expected dated Spearman IC of the continuous equal-correlation Gaussian model.

    Args:
        n_assets: Number of matched assets on the formation date, at least two.
        selection_correlation: Population correlation of the contrast modes.

    Returns:
        Finite-sample Gaussian rank expectation (Xu et al., 2013, Lemma 2).
    """
    _integer(n_assets, 'n_assets', 2)
    _correlations(selection_correlation)
    k = selection_correlation
    return 6. / (pi * (n_assets + 1)) * (asin(k) + (n_assets - 2) * asin(k / 2))


def compute_signal_pnl_autocorrelation(ic: float, phi: float, theta: float, lag: int) -> float:
    """Autocorrelation of the single-asset signal portfolio return s_t x_(t+1) at a nonnegative lag.

    Args:
        ic: Correlation of the signal with the next return.
        phi: AR(1) signal coefficient, 0 <= phi < 1.
        theta: Contemporaneous correlation of the signal innovation and return surprise.
        lag: Number of periods between signal portfolio returns. Lag zero returns one.

    Returns:
        Signal portfolio return autocorrelation in the Gaussian innovation model.
    """
    _integer(lag, 'lag', 0)
    _correlations(ic, theta)
    if not 0 <= phi < 1:
        raise ValueError('phi must lie in [0, 1)')
    if lag == 0:
        return 1.
    innovation = sqrt((1. - phi) * (1. + phi) * (1. - ic) * (1. + ic))
    first = 2 * ic * phi * (ic * phi + theta * innovation) / (1. + ic**2)
    return first * phi**(2 * (int(lag) - 1))


def compute_signal_variance_ratio(ic: float, phi: float, theta: float,
                                  horizon: int | None = None) -> float:
    """Variance of H summed signal portfolio returns divided by H times the one-period variance.

    Args:
        ic: Correlation of the signal with the next return.
        phi: AR(1) signal coefficient, 0 <= phi < 1.
        theta: Contemporaneous signal-innovation and return-surprise correlation.
        horizon: Positive number of periods H. None returns the long-run variance ratio.

    Returns:
        One plus twice the sum of autocorrelations, with weights 1-k/H at finite H.
    """
    first = compute_signal_pnl_autocorrelation(ic, phi, theta, 1)
    decay_gap = (1. - phi) * (1. + phi)
    if horizon is None:
        return 1. + 2 * first / decay_gap
    _integer(horizon, 'horizon', 1)
    h = int(horizon)
    if h == 1 or first == 0.:
        return 1.
    if h * decay_gap < .001:
        # The closed form subtracts two nearly equal terms here. Expand its finite
        # geometric sum in 1-phi^2. The omitted relative term is below (H*gap)^4/360.
        a, b, c = ((h - k) * decay_gap for k in (2, 3, 4))
        lag_sum = (h - 1) / 2 * (1 - a / 3 * (1 - b / 4 * (1 - c / 5)))
    else:
        lag_sum = (1 + expm1(2 * h * log(phi)) / (h * decay_gap)) / decay_gap
    return 1. + 2 * first * lag_sum
