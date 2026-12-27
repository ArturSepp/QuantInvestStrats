"""Full-sample and point-in-time attribution for layered portfolio models.

The methodology starts from benchmark, risk-layer, signal-layer and fully integrated model NAVs.
An optional net full-model NAV may be supplied to measure realised trading
cost drag. All NAVs are trimmed to the range between the latest first valid observation and the
earliest last valid observation, then converted at ``freq`` to log returns,
``r[t] = log(NAV[t] / NAV[t-1])``. Filling follows the native sampler: an input whose inferred
frequency exactly matches ``freq`` keeps missing NAV levels, while actual resampling forward-fills
missing levels before and after reindexing. An isolated interior gap on a matching grid leaves
both adjacent returns undefined; any date with a non-finite return in any layer is removed from
every layer. Log returns are required because their additive
identity lets the component bridge reconstruct the full model in every observation and over time.

For each observed or derived layer L, the module estimates the descriptive full-sample regression
``r_L[t] = alpha_L + beta_L * r_B[t] + epsilon_L[t]``, where B is the supplied benchmark. The point
estimates are OLS. Alpha inference uses a Bartlett-kernel HAC covariance with ``hac_lags`` Bartlett
lags (default three), the statsmodels small-sample correction, a normal reference distribution and
a two-sided interval at ``confidence_level`` (default 0.95).
Alpha and its confidence bounds are annualised linearly by the factor implied by ``freq``; beta,
R² and the periodic HAC standard error are not annualised. The generic regression and HAC
calculation lives in ``qis.utils.regression``; this module only assigns ``PerfStat`` labels.
The result records the return frequency, HAC lag count and confidence level used in estimation.

The gross full-model return is separated into four exact periodic components: systematic return is
``beta_F * r_B``; risk-layer alpha is ``r_R - beta_R * r_B``; signal-layer alpha is
``r_S - beta_S * r_B``; and integration alpha is the residual required to reconcile these three
terms to ``r_F``. Thus integration measures what the constrained full model adds beyond simply
combining the risk- and signal-layer effects. If a net NAV is supplied, trading-cost drag is the
exact log-return difference ``r_F_net - r_F`` and extends the same identity to net performance.
All generated component returns are checked for finiteness before the result is returned.

The full-sample estimator is an ex-post explanatory analysis, not an input to a portfolio
backtest. Its coefficients must not be interpreted as implementable forecasts. The rolling
estimator instead uses QIS EWMA betas, applies each estimate only after ``beta_lag`` periods, and
supports expanding annualised alpha, same-span EWMA current estimates, and an unannualised
cumulative-alpha view after a warm-up.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

import qis.perfstats.returns as ret
import qis.utils.regression as ols
from qis.models.linear.ewm import (
    InitType,
    MeanAdjType,
    NanBackfill,
    compute_ewm,
    compute_ewm_beta_alpha_forecast,
    compute_ewm_sharpe,
    compute_ewm_vol,
    compute_rolling_mean_adj,
)
from qis.perfstats.config import PerfStat
from qis.utils.annualisation import get_annualization_factor


ALPHA_HAC_LAGS: int = 3
ALPHA_CONFIDENCE_LEVEL: float = 0.95
ALPHA_HAC_SE_COLUMN: str = 'Alpha HAC SE'
ALPHA_AN_CI_LOW_COLUMN: str = 'An Alpha CI Low'
ALPHA_AN_CI_HIGH_COLUMN: str = 'An Alpha CI High'


@dataclass(frozen=True)
class ModelLayerAlphaBetaAttribution:
    """Full-sample alpha/beta decomposition of model-layer NAVs.

    Attributes:
        periodic_returns: Common-sample log returns for the supplied gross and optional net NAVs.
        regression_table: Full-sample OLS statistics for each layer, integration, and optional net
            model, including annualised Bartlett HAC alpha confidence bounds.
        component_returns: Exact periodic log-return decomposition in this order: Benchmark Return,
            Risk Layer Return, Signal Layer Return, Systematic Return, Risk Layer Alpha, Signal
            Layer Alpha, Integration Alpha, Full Model Return, then Trading Cost Drag and Full
            Model Net Return when a net NAV is supplied.
        annualised_components: Annualised mean log-return contributions.
        freq: Regression and return frequency.
        hac_lags: Bartlett-kernel lag count used for alpha inference.
        confidence_level: Two-sided confidence level used for alpha intervals.
    """

    periodic_returns: pd.DataFrame
    regression_table: pd.DataFrame
    component_returns: pd.DataFrame
    annualised_components: pd.Series
    freq: str
    hac_lags: int
    confidence_level: float


@dataclass(frozen=True)
class ModelLayerEwmaAlphaAttribution:
    """Point-in-time model-layer attribution under lagged EWMA betas.

    Attributes:
        periodic_returns: Common-sample model-layer log returns.
        estimated_betas: EWMA betas after observing each return, preserving leading NaNs.
        applied_betas: Betas available before each return: the estimate ``beta_lag`` periods
            earlier, or ``beta_init_value`` while that estimate is missing.
        component_returns: Exact realised systematic and alpha return components.
        cumulative_alpha: Cumulative realised log-return alpha components from inception.
        expanding_annualised_alpha: Annualised expanding means of realised alpha components.
        freq: Return frequency used by the estimator.
        beta_span: EWMA beta span in return periods.
        beta_lag: Number of periods between beta estimation and application.
        beta_init_value: One-observation beta prior. It fills the applied betas before the
            first lagged estimate and enters the EWMA moments as a pseudo-observation that is
            their whole state on its date, so every later estimate retains it with weight
            ``lambda^k``.
        mean_adj_type: Point-in-time mean adjustment used in beta estimation.
        nav_start_date: Actual common NAV baseline, before the first realised return.

    The ``ewma_annualised_components`` and ``ewma_annualised_alpha`` properties apply the same
    span as the beta estimator to the exact realised, lagged-beta component returns. Their
    ``current_*`` counterparts return the final point-in-time row.
    """

    periodic_returns: pd.DataFrame
    estimated_betas: pd.DataFrame
    applied_betas: pd.DataFrame
    component_returns: pd.DataFrame
    cumulative_alpha: pd.DataFrame
    expanding_annualised_alpha: pd.DataFrame
    freq: str
    beta_span: int
    beta_lag: int
    beta_init_value: float
    mean_adj_type: MeanAdjType
    nav_start_date: Optional[pd.Timestamp] = None

    @property
    def ewma_annualised_components(self) -> pd.DataFrame:
        """Return same-span EWMA annualised estimates of every realised component."""
        return compute_ewm(
            data=self.component_returns,
            span=self.beta_span,
            init_type=InitType.X0,
        ).multiply(get_annualization_factor(freq=self.freq))

    @property
    def ewma_annualised_alpha(self) -> pd.DataFrame:
        """Return same-span EWMA annualised estimates of the additive alpha components."""
        alpha_columns = [
            'Total Model Alpha',
            'Risk Layer Alpha',
            'Signal Layer Alpha',
            'Integration Alpha',
        ]
        if 'Net Total Model Alpha' in self.component_returns:
            alpha_columns.extend(['Trading Cost Drag', 'Net Total Model Alpha'])
        return self.ewma_annualised_components[alpha_columns]

    @property
    def current_ewma_annualised_components(self) -> pd.Series:
        """Return the latest same-span EWMA annualised component estimates."""
        return self.ewma_annualised_components.iloc[-1].copy()

    @property
    def current_ewma_annualised_alpha(self) -> pd.Series:
        """Return the latest same-span EWMA annualised additive alpha estimates."""
        return self.ewma_annualised_alpha.iloc[-1].copy()


@dataclass(frozen=True)
class ModelLayerEwmaRegressionAttribution:
    """Current exponentially weighted model-layer regression attribution.

    Unlike :class:`ModelLayerEwmaAlphaAttribution`, this is a descriptive endpoint regression,
    not a sequence of lagged out-of-sample beta estimates. One common set of geometric weights is
    used to estimate risk-, signal-, integration- and full-model alpha and beta. Bartlett HAC
    inference is based on the corresponding weighted regression scores, so each displayed alpha
    is the midpoint of its own confidence interval. The three component-alpha covariances are
    estimated jointly.

    Attributes:
        periodic_returns: Common-sample periodic model-layer log returns.
        weights: Geometric regression weights, with the latest observation assigned weight one.
        regression_table: EWMA-WLS alpha, beta, fit and HAC inference by model layer.
        component_returns: Exact constant-beta log-return decomposition over the common sample.
        annualised_components: Geometrically weighted annualised component means.
        annualised_alpha_covariance: Joint covariance of annualised risk, signal and integration
            alpha, including their cross-equation covariances.
        parameter_covariance: Joint periodic alpha/beta covariance for the observed layers.
        freq: Return and regression frequency.
        span: EWMA span in return periods.
        ewm_lambda: Geometric decay implied by ``span``.
        nobs: Number of observations retained by the weighted regression.
        effective_nobs: Kish effective sample size of the geometric weights.
        hac_lags: Bartlett-kernel lag count used for inference.
        confidence_level: Two-sided normal-reference confidence level.
    """

    periodic_returns: pd.DataFrame
    weights: pd.Series
    regression_table: pd.DataFrame
    component_returns: pd.DataFrame
    annualised_components: pd.Series
    annualised_alpha_covariance: pd.DataFrame
    parameter_covariance: pd.DataFrame
    freq: str
    span: int
    ewm_lambda: float
    nobs: int
    effective_nobs: float
    hac_lags: int
    confidence_level: float


@dataclass(frozen=True)
class ModelLayerCumulativeAlphaAttribution:
    """Post-warm-up cumulative realised alpha under point-in-time EWMA betas.

    Attributes:
        alpha_returns: Lagged-beta alpha returns after the warm-up base date.
        cumulative_alpha: Unannualised cumulative alpha with a zero row at the base date.
        base_date: Date on which the cumulative paths are rebased to zero.
        first_alpha_date: First return date accrued after the warm-up.
        warmup_periods: Minimum number of estimator returns through the base date.
        freq: Return frequency inherited from the underlying attribution.
        beta_span: EWMA beta span in return periods.
        beta_lag: Number of periods between beta estimation and application.
        beta_init_value: One-observation beta prior of the underlying estimator.
        mean_adj_type: Point-in-time mean adjustment used by the underlying estimator.
    """

    alpha_returns: pd.DataFrame
    cumulative_alpha: pd.DataFrame
    base_date: pd.Timestamp
    first_alpha_date: pd.Timestamp
    warmup_periods: int
    freq: str
    beta_span: int
    beta_lag: int
    beta_init_value: float
    mean_adj_type: MeanAdjType

    def get_cumulative_alpha(self, is_net: bool = True) -> pd.DataFrame:
        """Return additive display paths, omitting identically zero realised costs.

        Args:
            is_net: Prefer net total alpha when a net NAV was supplied.

        Returns:
            Total, risk, signal, integration and optional nonzero cost paths.
            Complete gross/net audit data remain in cumulative_alpha.
        """
        total = (
            'Net Total Model Alpha'
            if is_net and 'Net Total Model Alpha' in self.cumulative_alpha
            else 'Total Model Alpha'
        )
        columns = [total, 'Risk Layer Alpha', 'Signal Layer Alpha', 'Integration Alpha']
        if total == 'Net Total Model Alpha':
            costs = self.alpha_returns['Trading Cost Drag'].to_numpy(dtype=float)
            if not np.isfinite(costs).all():
                raise ValueError('trading-cost contributions must be finite')
            if (costs != 0.0).any():
                columns.append('Trading Cost Drag')
        return self.cumulative_alpha.loc[:, columns].copy()


def compute_model_layer_alpha_beta_attribution(
        benchmark_nav: pd.Series,
        risk_layer_nav: pd.Series,
        signal_layer_nav: pd.Series,
        full_model_nav: pd.Series,
        freq: str = 'QE',
        full_model_net_nav: Optional[pd.Series] = None,
        hac_lags: int = ALPHA_HAC_LAGS,
        confidence_level: float = ALPHA_CONFIDENCE_LEVEL,
) -> ModelLayerAlphaBetaAttribution:
    """Compute a full-sample OLS decomposition of model-layer log returns.

    Each observed layer is regressed on the benchmark. The full-model log return is then
    decomposed into its systematic return, risk-layer alpha, signal-layer alpha and integration
    alpha. The integration term captures the non-additivity of the risk and signal layers relative
    to the fully constrained model. The four gross contributions reconstruct the full-model log
    return in every observation. When ``full_model_net_nav`` is supplied, trading-cost drag is the
    exact log-return difference between the net and gross full models and extends the bridge to the
    net return.

    Alpha p-values and confidence intervals use Bartlett-kernel heteroskedasticity and
    autocorrelation-consistent standard errors with ``hac_lags`` Bartlett lags (default three).
    Confidence bounds use ``confidence_level`` and are annualised linearly using the factor implied
    by ``freq``.

    Args:
        benchmark_nav: Benchmark NAV or price index.
        risk_layer_nav: NAV produced using the risk layer without alpha signals.
        signal_layer_nav: NAV of the portfolio built from the signals alone.
        full_model_nav: NAV of the fully integrated model.
        freq: Regression and return frequency. Defaults to quarter-end.
        full_model_net_nav: Optional NAV of the same fully integrated model after trading costs.
        hac_lags: Bartlett-kernel lag count for alpha HAC covariance. Defaults to three periods.
        confidence_level: Two-sided alpha confidence-interval level. Defaults to 0.95.

    Returns:
        Alpha/beta regression statistics and exact log-return components.

    Raises:
        TypeError: If the inputs do not have a DatetimeIndex.
        ValueError: If HAC settings are invalid, any NAV is entirely missing, the NAVs have no
            common valid range, the common sample is too short, or the benchmark has no variation.
        RuntimeError: If any component return is non-finite.
    """
    if hac_lags < 0:
        raise ValueError(f'hac_lags must be non-negative, got {hac_lags}')
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f'confidence_level must be between zero and one, got {confidence_level}'
        )
    nav_series = {
        'Benchmark': benchmark_nav,
        'Risk Layer': risk_layer_nav,
        'Signal Layer': signal_layer_nav,
        'Full Model': full_model_nav,
    }
    if full_model_net_nav is not None:
        nav_series['Full Model Net'] = full_model_net_nav
    navs = pd.concat(
        nav_series,
        axis=1,
        sort=True,
    ).sort_index()
    if not isinstance(navs.index, pd.DatetimeIndex):
        raise TypeError('model-layer NAVs must have a DatetimeIndex')
    first_valid_dates = [nav.first_valid_index() for _, nav in navs.items()]
    last_valid_dates = [nav.last_valid_index() for _, nav in navs.items()]
    if any(date is None for date in first_valid_dates + last_valid_dates):
        raise ValueError('model-layer NAV inputs contain an all-missing series')
    first_valid, last_valid = max(first_valid_dates), min(last_valid_dates)
    if first_valid >= last_valid:
        raise ValueError(
            f'model-layer NAVs have no common valid sample: {first_valid=}, {last_valid=}'
        )
    navs = navs.loc[first_valid:last_valid]

    periodic_returns = ret.to_returns(
        prices=navs,
        freq=freq,
        is_log_returns=True,
    )
    periodic_returns = periodic_returns.replace([np.inf, -np.inf], np.nan).dropna(how='any')
    if len(periodic_returns.index) < 3:
        raise ValueError('model-layer attribution requires at least three common returns')
    if np.isclose(periodic_returns['Benchmark'].var(ddof=0), 0.0):
        raise ValueError('model-layer attribution requires varying benchmark returns')

    layer_returns = periodic_returns.copy()
    layer_returns.insert(
        3,
        'Integration',
        (
            periodic_returns['Full Model']
            - periodic_returns['Risk Layer']
            - periodic_returns['Signal Layer']
        ),
    )

    alpha_column = PerfStat.ALPHA.to_str()
    annualised_alpha_column = PerfStat.ALPHA_AN.to_str()
    beta_column = PerfStat.BETA.to_str()
    r2_column = PerfStat.R2.to_str()
    pvalue_column = PerfStat.ALPHA_PVALUE.to_str()
    annualisation = get_annualization_factor(freq=freq)
    regression_rows = {
        'Benchmark': {
            alpha_column: 0.0,
            annualised_alpha_column: 0.0,
            beta_column: 1.0,
            r2_column: 1.0,
            pvalue_column: 1.0,
            ALPHA_HAC_SE_COLUMN: 0.0,
            ALPHA_AN_CI_LOW_COLUMN: 0.0,
            ALPHA_AN_CI_HIGH_COLUMN: 0.0,
        }
    }
    benchmark_returns = layer_returns['Benchmark']
    regression_layers = ['Risk Layer', 'Signal Layer', 'Integration', 'Full Model']
    if full_model_net_nav is not None:
        regression_layers.append('Full Model Net')
    for layer in regression_layers:
        try:
            regression_result = ols.estimate_ols_alpha_beta_hac(
                x=benchmark_returns,
                y=layer_returns[layer],
                hac_lags=hac_lags,
                confidence_level=confidence_level,
            )
        except Exception as exception:
            raise ValueError(f'OLS failed for {layer}') from exception
        regression_rows[layer] = {
            alpha_column: regression_result.alpha,
            annualised_alpha_column: annualisation * regression_result.alpha,
            beta_column: regression_result.beta,
            r2_column: regression_result.r_squared,
            pvalue_column: regression_result.alpha_pvalue,
            ALPHA_HAC_SE_COLUMN: regression_result.alpha_hac_se,
            ALPHA_AN_CI_LOW_COLUMN: (
                annualisation * regression_result.alpha_confidence_interval[0]
            ),
            ALPHA_AN_CI_HIGH_COLUMN: (
                annualisation * regression_result.alpha_confidence_interval[1]
            ),
        }
    regression_table = pd.DataFrame.from_dict(regression_rows, orient='index')

    betas = regression_table[beta_column]
    component_returns = pd.DataFrame({
        'Benchmark Return': benchmark_returns,
        'Risk Layer Return': layer_returns['Risk Layer'],
        'Signal Layer Return': layer_returns['Signal Layer'],
        'Systematic Return': betas['Full Model'] * benchmark_returns,
        'Risk Layer Alpha': (
            layer_returns['Risk Layer'] - betas['Risk Layer'] * benchmark_returns
        ),
        'Signal Layer Alpha': (
            layer_returns['Signal Layer'] - betas['Signal Layer'] * benchmark_returns
        ),
    })
    initial_bridge_columns = [
        'Systematic Return',
        'Risk Layer Alpha',
        'Signal Layer Alpha',
    ]
    component_returns['Integration Alpha'] = (
        layer_returns['Full Model']
        - component_returns[initial_bridge_columns].sum(axis=1)
    )
    component_returns['Full Model Return'] = layer_returns['Full Model']

    if full_model_net_nav is not None:
        component_returns['Trading Cost Drag'] = (
            layer_returns['Full Model Net'] - layer_returns['Full Model']
        )
        component_returns['Full Model Net Return'] = layer_returns['Full Model Net']
    if not np.isfinite(component_returns.to_numpy(dtype=float)).all():
        raise RuntimeError('model-layer components contain non-finite values')
    annualised_components = annualisation * component_returns.mean(axis=0)
    return ModelLayerAlphaBetaAttribution(
        periodic_returns=periodic_returns,
        regression_table=regression_table,
        component_returns=component_returns,
        annualised_components=annualised_components,
        freq=freq,
        hac_lags=hac_lags,
        confidence_level=confidence_level,
    )


def _validate_positive_integer(value: int, name: str) -> None:
    """Validate an integer estimator setting that must be strictly positive."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')


def _to_common_model_layer_returns(
        benchmark_nav: pd.Series,
        risk_layer_nav: pd.Series,
        signal_layer_nav: pd.Series,
        full_model_nav: pd.Series,
        freq: str,
        full_model_net_nav: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Convert gross and optional net model-layer NAVs to common-sample log returns."""
    nav_series = {
        'Benchmark': benchmark_nav,
        'Risk Layer': risk_layer_nav,
        'Signal Layer': signal_layer_nav,
        'Full Model': full_model_nav,
    }
    if full_model_net_nav is not None:
        nav_series['Full Model Net'] = full_model_net_nav
    navs = pd.concat(
        nav_series,
        axis=1,
        sort=True,
    ).sort_index()
    if not isinstance(navs.index, pd.DatetimeIndex):
        raise TypeError('model-layer NAVs must have a DatetimeIndex')
    first_valid_dates = [series.first_valid_index() for _, series in navs.items()]
    last_valid_dates = [series.last_valid_index() for _, series in navs.items()]
    if any(date is None for date in first_valid_dates + last_valid_dates):
        raise ValueError('model-layer NAV inputs contain an all-missing series')
    first_valid = max(first_valid_dates)
    last_valid = min(last_valid_dates)
    if first_valid >= last_valid:
        raise ValueError(
            'model-layer NAVs have no common valid sample: '
            f'{first_valid=}, {last_valid=}'
        )
    periodic_returns = ret.to_returns(
        prices=navs.loc[first_valid:last_valid],
        freq=freq,
        is_log_returns=True,
    )
    periodic_returns = periodic_returns.replace([np.inf, -np.inf], np.nan).dropna(how='any')
    if len(periodic_returns.index) < 3:
        raise ValueError('rolling model-layer attribution requires at least three returns')
    if np.isclose(periodic_returns['Benchmark'].var(ddof=0), 0.0):
        raise ValueError('rolling model-layer attribution requires varying benchmark returns')
    initial_values = navs.loc[first_valid].to_numpy(dtype=float)
    periodic_returns.attrs['nav_start_date'] = (
        first_valid if np.isfinite(initial_values).all() and (initial_values > 0.0).all()
        else None
    )
    return periodic_returns


def _validate_estimated_betas(estimated_betas: pd.DataFrame) -> None:
    """Allow only leading NaNs before each beta series becomes finite."""
    for column in estimated_betas.columns:
        values = estimated_betas[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            raise RuntimeError(f'EWMA beta estimates contain no finite value for {column}')
        first_finite = int(np.flatnonzero(finite)[0])
        if not np.isnan(values[:first_finite]).all() or not finite[first_finite:].all():
            raise RuntimeError(
                f'EWMA beta estimates contain non-leading non-finite values for {column}'
            )


def compute_model_layer_ewma_regression_attribution(
        benchmark_nav: pd.Series,
        risk_layer_nav: pd.Series,
        signal_layer_nav: pd.Series,
        full_model_nav: pd.Series,
        freq: str = 'ME',
        full_model_net_nav: Optional[pd.Series] = None,
        span: int = 36,
        hac_lags: int = ALPHA_HAC_LAGS,
        confidence_level: float = ALPHA_CONFIDENCE_LEVEL,
) -> ModelLayerEwmaRegressionAttribution:
    """Estimate a current model-layer decomposition by EWMA-WLS with joint HAC inference.

    This endpoint estimator assigns geometrically decaying weights to the common log-return
    sample, with decay ``1 - 2 / (span + 1)`` and latest weight one. Risk-layer, signal-layer,
    integration and full-model returns, and the net full-model return when
    ``full_model_net_nav`` is supplied, are fitted jointly to the benchmark in one EWMA-WLS
    system with a joint HAC covariance, where integration is
    first constructed exactly as full minus risk minus signal. Including that constructed response
    directly is algebraically equivalent to a coefficient contrast while avoiding cancellation in
    its weighted-score HAC covariance. This is a descriptive current estimate; use
    :func:`compute_model_layer_ewma_alpha_attribution` for lagged, no-look-ahead residual paths.

    Args:
        benchmark_nav: Benchmark NAV or price index.
        risk_layer_nav: NAV produced using the risk layer without alpha signals.
        signal_layer_nav: NAV of the portfolio built from the signals alone.
        full_model_nav: NAV of the fully integrated gross model.
        freq: Regression and return frequency. Defaults to month-end.
        full_model_net_nav: Optional fully integrated model NAV after trading costs.
        span: Geometric EWMA regression span in return periods. Defaults to 36.
        hac_lags: Bartlett-kernel lag count for weighted-score HAC covariance. Defaults to three.
        confidence_level: Two-sided normal-reference alpha interval level. Defaults to 0.95.

    Returns:
        Current EWMA alpha/beta estimates, joint inference and exact return components.

    Raises:
        TypeError: If NAV inputs do not have a DatetimeIndex.
        ValueError: If settings, NAV coverage or weighted regression inputs are invalid.
        RuntimeError: If a generated component or inference output is non-finite.
    """
    _validate_positive_integer(value=span, name='span')
    periodic_returns = _to_common_model_layer_returns(
        benchmark_nav=benchmark_nav,
        risk_layer_nav=risk_layer_nav,
        signal_layer_nav=signal_layer_nav,
        full_model_nav=full_model_nav,
        full_model_net_nav=full_model_net_nav,
        freq=freq,
    )
    direct_layers = ['Risk Layer', 'Signal Layer', 'Full Model']
    if full_model_net_nav is not None:
        direct_layers.append('Full Model Net')
    integration_returns = (
        periodic_returns['Full Model']
        - periodic_returns['Risk Layer']
        - periodic_returns['Signal Layer']
    )
    regression_layers = ['Risk Layer', 'Signal Layer', 'Integration', 'Full Model']
    if full_model_net_nav is not None:
        regression_layers.append('Full Model Net')
    regression_returns = periodic_returns[direct_layers].copy()
    regression_returns.insert(2, 'Integration', integration_returns)
    try:
        regression = ols.estimate_ewma_alpha_beta_hac(
            x=periodic_returns['Benchmark'],
            y=regression_returns[regression_layers],
            span=span,
            hac_lags=hac_lags,
            confidence_level=confidence_level,
        )
    except Exception as exception:
        raise ValueError('EWMA model-layer regression failed') from exception

    alpha_column = PerfStat.ALPHA.to_str()
    annualised_alpha_column = PerfStat.ALPHA_AN.to_str()
    beta_column = PerfStat.BETA.to_str()
    r2_column = PerfStat.R2.to_str()
    pvalue_column = PerfStat.ALPHA_PVALUE.to_str()
    annualisation = get_annualization_factor(freq=freq)
    regression_rows: dict[str, dict[str, float]] = {
        'Benchmark': {
            alpha_column: 0.0,
            annualised_alpha_column: 0.0,
            beta_column: 1.0,
            r2_column: 1.0,
            pvalue_column: 1.0,
            ALPHA_HAC_SE_COLUMN: 0.0,
            ALPHA_AN_CI_LOW_COLUMN: 0.0,
            ALPHA_AN_CI_HIGH_COLUMN: 0.0,
        }
    }
    for layer in regression_layers:
        regression_rows[layer] = {
            alpha_column: float(regression.alpha[layer]),
            annualised_alpha_column: annualisation * float(regression.alpha[layer]),
            beta_column: float(regression.beta[layer]),
            r2_column: float(regression.r_squared[layer]),
            pvalue_column: float(regression.alpha_pvalue[layer]),
            ALPHA_HAC_SE_COLUMN: float(regression.alpha_hac_se[layer]),
            ALPHA_AN_CI_LOW_COLUMN: (
                annualisation
                * float(regression.alpha_confidence_interval.loc[layer, 'Lower'])
            ),
            ALPHA_AN_CI_HIGH_COLUMN: (
                annualisation
                * float(regression.alpha_confidence_interval.loc[layer, 'Upper'])
            ),
        }

    component_layers = ['Risk Layer', 'Signal Layer', 'Integration']
    component_parameter_index = pd.MultiIndex.from_tuples(
        [(layer, 'Intercept') for layer in component_layers],
        names=['equation', 'parameter'],
    )
    component_alpha_covariance = regression.parameter_covariance.loc[
        component_parameter_index,
        component_parameter_index,
    ].to_numpy(dtype=float)
    row_order = ['Benchmark', 'Risk Layer', 'Signal Layer', 'Integration', 'Full Model']
    if full_model_net_nav is not None:
        row_order.append('Full Model Net')
    regression_table = pd.DataFrame.from_dict(regression_rows, orient='index').loc[row_order]

    benchmark_returns = periodic_returns['Benchmark']
    systematic_returns = float(regression.beta['Full Model']) * benchmark_returns
    risk_alpha = (
        periodic_returns['Risk Layer']
        - float(regression.beta['Risk Layer']) * benchmark_returns
    )
    signal_alpha = (
        periodic_returns['Signal Layer']
        - float(regression.beta['Signal Layer']) * benchmark_returns
    )
    total_alpha = periodic_returns['Full Model'] - systematic_returns
    integration_alpha_returns = total_alpha - risk_alpha - signal_alpha
    component_returns = pd.DataFrame({
        'Benchmark Return': benchmark_returns,
        'Risk Layer Return': periodic_returns['Risk Layer'],
        'Signal Layer Return': periodic_returns['Signal Layer'],
        'Systematic Return': systematic_returns,
        'Total Model Alpha': total_alpha,
        'Risk Layer Alpha': risk_alpha,
        'Signal Layer Alpha': signal_alpha,
        'Integration Alpha': integration_alpha_returns,
        'Full Model Return': periodic_returns['Full Model'],
    })
    if full_model_net_nav is not None:
        component_returns['Trading Cost Drag'] = (
            periodic_returns['Full Model Net'] - periodic_returns['Full Model']
        )
        component_returns['Full Model Net Return'] = periodic_returns['Full Model Net']
    if not np.isfinite(component_returns.to_numpy(dtype=float)).all():
        raise RuntimeError('EWMA model-layer components contain non-finite values')
    weighted_means = component_returns.multiply(regression.weights, axis=0).sum(axis=0)
    weighted_means = weighted_means.divide(float(regression.weights.sum()))
    annualised_components = annualisation * weighted_means
    annualised_alpha_covariance = pd.DataFrame(
        annualisation ** 2 * component_alpha_covariance,
        index=['Risk Layer', 'Signal Layer', 'Integration'],
        columns=['Risk Layer', 'Signal Layer', 'Integration'],
    )
    if not np.isfinite(regression_table.to_numpy(dtype=float)).all():
        raise RuntimeError('EWMA model-layer inference contains non-finite values')
    direct_parameter_index = pd.MultiIndex.from_product(
        [direct_layers, ['Intercept', 'Beta']],
        names=['equation', 'parameter'],
    )
    direct_parameter_covariance = regression.parameter_covariance.loc[
        direct_parameter_index,
        direct_parameter_index,
    ]
    return ModelLayerEwmaRegressionAttribution(
        periodic_returns=periodic_returns,
        weights=regression.weights.copy(),
        regression_table=regression_table,
        component_returns=component_returns,
        annualised_components=annualised_components,
        annualised_alpha_covariance=annualised_alpha_covariance,
        parameter_covariance=direct_parameter_covariance.copy(),
        freq=freq,
        span=int(span),
        ewm_lambda=float(regression.ewm_lambda),
        nobs=int(regression.nobs),
        effective_nobs=float(regression.effective_nobs),
        hac_lags=int(regression.hac_lags),
        confidence_level=float(regression.confidence_level),
    )


def compute_model_layer_ewma_stage_sharpes(
        attribution: ModelLayerEwmaRegressionAttribution,
        span: Optional[int] = None,
        norm_type: int = 2,
) -> pd.DataFrame:
    """Compute EWMA Sharpe paths after adding model-layer components sequentially.

    The default ``norm_type=2`` divides the EWMA mean log return by volatility around that EWMA
    mean. Contributions shown in a bridge are arithmetic differences between adjacent stage
    Sharpes and are therefore order-dependent; they are not standalone component Sharpe ratios.

    Args:
        attribution: Current EWMA-regression attribution and its exact component returns.
        span: Optional Sharpe EWMA span. The regression span is used when omitted.
        norm_type: QIS EWMA Sharpe normalisation. Values one and two are supported; defaults to two.

    Returns:
        Point-in-time EWMA Sharpe paths for benchmark, systematic, risk, signal and full stages.

    Raises:
        ValueError: If ``span`` is invalid or ``norm_type`` is not one or two.
    """
    sharpe_span = attribution.span if span is None else span
    _validate_positive_integer(value=sharpe_span, name='span')
    if norm_type not in (1, 2):
        raise ValueError(f'norm_type must be one or two, got {norm_type}')
    components = attribution.component_returns
    stage_returns = pd.DataFrame({
        'Benchmark': components['Benchmark Return'],
        'Systematic': components['Systematic Return'],
        'Risk Layer': components['Systematic Return'] + components['Risk Layer Alpha'],
        'Signal Layer': (
            components['Systematic Return']
            + components['Risk Layer Alpha']
            + components['Signal Layer Alpha']
        ),
        'Full Model Gross': components['Full Model Return'],
    })
    if 'Full Model Net Return' in components.columns:
        stage_returns['Full Model Net'] = components['Full Model Net Return']
    return compute_ewm_sharpe(
        returns=stage_returns,
        span=int(sharpe_span),
        norm_type=norm_type,
    )


def compute_model_layer_rolling_ewma_regression_alpha(
        attribution: ModelLayerEwmaRegressionAttribution,
) -> pd.DataFrame:
    """Compute expanding-prefix EWMA-WLS annualised alpha paths.

    Each row refits the same geometric weighted regression used by
    :func:`compute_model_layer_ewma_regression_attribution` on data available through that row.
    This is a descriptive contemporaneous path, not the lagged-beta realised attribution in
    :func:`compute_model_layer_ewma_alpha_attribution`. The final row therefore reproduces the
    current attribution's annualised alpha estimates exactly.

    Args:
        attribution: Current EWMA-regression attribution whose return sample and settings define
            every expanding-prefix fit.

    Returns:
        Annualised EWMA-WLS alpha paths for the full model, risk layer, signal layer and
        integration, plus the optional net full model. Dates before a nonsingular joint fit can
        be estimated are omitted.

    Raises:
        TypeError: If ``attribution`` is not a model-layer EWMA regression result.
        RuntimeError: If estimation fails after the first valid prefix, no prefix is estimable,
            the path is non-finite, or its endpoint does not match the current attribution.
    """
    if not isinstance(attribution, ModelLayerEwmaRegressionAttribution):
        raise TypeError(
            'attribution must be ModelLayerEwmaRegressionAttribution, got '
            f'{type(attribution)!r}'
        )
    periodic_returns = attribution.periodic_returns
    regression_returns = pd.DataFrame({
        'Risk Layer': periodic_returns['Risk Layer'],
        'Signal Layer': periodic_returns['Signal Layer'],
        'Integration': (
            periodic_returns['Full Model']
            - periodic_returns['Risk Layer']
            - periodic_returns['Signal Layer']
        ),
        'Full Model': periodic_returns['Full Model'],
    })
    if 'Full Model Net' in periodic_returns.columns:
        regression_returns['Full Model Net'] = periodic_returns['Full Model Net']

    annualisation = get_annualization_factor(freq=attribution.freq)
    output_names = {
        'Full Model': 'Total Model Alpha',
        'Risk Layer': 'Risk Layer Alpha',
        'Signal Layer': 'Signal Layer Alpha',
        'Integration': 'Integration Alpha',
        'Full Model Net': 'Total Model Net Alpha',
    }
    source_order = ['Full Model', 'Risk Layer', 'Signal Layer', 'Integration']
    if 'Full Model Net' in regression_returns.columns:
        source_order.append('Full Model Net')
    rows: list[pd.Series] = []
    first_valid_fit_found = False
    for end in range(3, len(periodic_returns.index) + 1):
        try:
            regression = ols.estimate_ewma_alpha_beta_hac(
                x=periodic_returns['Benchmark'].iloc[:end],
                y=regression_returns.iloc[:end],
                span=attribution.span,
                hac_lags=attribution.hac_lags,
                confidence_level=attribution.confidence_level,
            )
        except ValueError as exception:
            if first_valid_fit_found:
                raise RuntimeError(
                    f'EWMA-WLS rolling alpha failed at {periodic_returns.index[end - 1]!s}'
                ) from exception
            continue
        first_valid_fit_found = True
        row = annualisation * regression.alpha.loc[source_order]
        row.index = [output_names[name] for name in source_order]
        row.name = periodic_returns.index[end - 1]
        rows.append(row)
    if not rows:
        raise RuntimeError('EWMA-WLS rolling alpha has no estimable prefix')
    alpha_path = pd.DataFrame(rows)
    if not np.isfinite(alpha_path.to_numpy(dtype=float)).all():
        raise RuntimeError('EWMA-WLS rolling alpha contains non-finite values')

    annualised_alpha_column = PerfStat.ALPHA_AN.to_str()
    expected_endpoint = attribution.regression_table.loc[
        source_order,
        annualised_alpha_column,
    ].to_numpy(dtype=float)
    if not np.allclose(
            alpha_path.iloc[-1].to_numpy(dtype=float),
            expected_endpoint,
            atol=1.0e-12,
            rtol=0.0,
    ):
        raise RuntimeError('EWMA-WLS rolling alpha endpoint does not match current attribution')
    return alpha_path


def _compute_model_layer_sharpe_contributions(
        annualised_components: pd.Series,
        periodic_returns: pd.DataFrame,
        freq: str,
        span: Optional[int],
) -> pd.Series:
    """Divide an additive return bridge by full-sample or current EWMA risk."""
    values = annualised_components
    required_components = [
        'Benchmark Return',
        'Systematic Return',
        'Risk Layer Alpha',
        'Signal Layer Alpha',
        'Integration Alpha',
        'Full Model Return',
    ]
    missing = [name for name in required_components if name not in values.index]
    if missing:
        raise ValueError(f'annualised components are missing {missing!r}')

    has_net = 'Full Model Net Return' in values.index
    endpoint_layer = 'Full Model Net' if has_net else 'Full Model'
    endpoint_return = 'Full Model Net Return' if has_net else 'Full Model Return'
    required_returns = ['Benchmark', endpoint_layer]
    missing_returns = [
        name for name in required_returns if name not in periodic_returns.columns
    ]
    if missing_returns:
        raise ValueError(f'periodic returns are missing {missing_returns!r}')
    if span is None:
        volatility = periodic_returns[required_returns].std(ddof=1).multiply(
            np.sqrt(get_annualization_factor(freq=freq))
        )
        volatility_description = 'full-sample'
    else:
        # Keep the historical Sharpe scale of contemporaneous deviations.
        centred = compute_rolling_mean_adj(
            data=periodic_returns[required_returns],
            span=span,
            mean_adj_type=MeanAdjType.EWMA,
            init_type=InitType.ZERO,
            nan_backfill=NanBackfill.ZERO_FILL,
        )
        volatility = compute_ewm_vol(
            data=centred,
            span=span,
            mean_adj_type=MeanAdjType.NONE,
            init_type=InitType.ZERO,
            annualize=True,
            annualization_factor=get_annualization_factor(freq=freq),
            nan_backfill=NanBackfill.ZERO_FILL,
        ).iloc[-1]
        volatility_description = 'current EWMA'
    benchmark_volatility = float(volatility['Benchmark'])
    model_volatility = float(volatility[endpoint_layer])
    if not np.isfinite([benchmark_volatility, model_volatility]).all() or (
            benchmark_volatility <= 0.0 or model_volatility <= 0.0
    ):
        raise ValueError(
            f'{volatility_description} benchmark and endpoint-model volatilities must be '
            'finite and positive'
        )

    contributions = pd.Series({
        'Benchmark': float(values['Benchmark Return']) / benchmark_volatility,
        'Systematic': float(values['Systematic Return']) / model_volatility,
        'Risk Layer': float(values['Risk Layer Alpha']) / model_volatility,
        'Signal Layer': float(values['Signal Layer Alpha']) / model_volatility,
        'Integration': float(values['Integration Alpha']) / model_volatility,
    }, dtype=float)
    if has_net:
        if 'Trading Cost Drag' not in values.index:
            raise ValueError('annualised components are missing Trading Cost Drag')
        contributions['Trading Cost Drag'] = (
            float(values['Trading Cost Drag']) / model_volatility
        )
    contributions['Full Model Net' if has_net else 'Full Model Gross'] = (
        float(values[endpoint_return]) / model_volatility
    )
    model_components = ['Systematic', 'Risk Layer', 'Signal Layer', 'Integration']
    if has_net:
        model_components.append('Trading Cost Drag')
    if not np.isclose(
            contributions.loc[model_components].sum(),
            contributions.iloc[-1],
            atol=1.0e-12,
            rtol=0.0,
    ):
        raise RuntimeError('Sharpe contributions do not reconstruct the full model')
    if not np.isfinite(contributions.to_numpy(dtype=float)).all():
        raise RuntimeError('Sharpe contributions contain non-finite values')
    return contributions


def compute_model_layer_in_sample_sharpe_contributions(
        attribution: ModelLayerAlphaBetaAttribution,
) -> pd.Series:
    """Compute additive full-sample return contributions over full-sample volatility.

    The numerators are the exact full-sample annualised log-return components in
    ``attribution``. The benchmark reference uses benchmark volatility, while every model
    component uses one common gross- or net-model full-sample annualised log-return volatility.
    Volatility is the sample standard deviation (``ddof=1``) multiplied by the square root of the
    annualisation factor implied by ``attribution.freq``. Contributions remain signed and additive.

    Args:
        attribution: Full-sample model-layer alpha/beta attribution computed by QIS.

    Returns:
        Benchmark reference, additive model contributions and the full-model endpoint ratio.

    Raises:
        TypeError: If ``attribution`` is not a full-sample model-layer attribution.
        ValueError: If required return inputs or full-sample volatilities are invalid.
        RuntimeError: If the additive contributions do not reconstruct the endpoint ratio.
    """
    if not isinstance(attribution, ModelLayerAlphaBetaAttribution):
        raise TypeError(
            'attribution must be ModelLayerAlphaBetaAttribution, got '
            f'{type(attribution)!r}'
        )
    return _compute_model_layer_sharpe_contributions(
        annualised_components=attribution.annualised_components,
        periodic_returns=attribution.periodic_returns,
        freq=attribution.freq,
        span=None,
    )


def compute_model_layer_ewma_sharpe_contributions(
        attribution: ModelLayerEwmaRegressionAttribution,
) -> pd.Series:
    """Compute additive current EWMA return-to-volatility contributions.

    The benchmark reference divides its annualised EWMA log return by benchmark EWMA volatility.
    Every model contribution divides the corresponding return-bridge numerator by one common
    endpoint-model EWMA volatility, so systematic, risk, signal, integration and optional cost
    contributions add exactly to the endpoint model's log-return Sharpe ratio. This common-risk
    bridge is distinct from the order-dependent stage Sharpes returned by
    :func:`compute_model_layer_ewma_stage_sharpes`.
    Both denominators retain the zero-seeded EW mean of squared deviations from each
    contemporaneous EW mean, square-rooted and annualised. Standalone EWMA volatility
    instead centres the whole history at the reporting date.

    Args:
        attribution: Current EWMA regression attribution containing return contributions and the
            common periodic return sample.

    Returns:
        Current benchmark reference, additive model contributions and full-model endpoint ratio.

    Raises:
        TypeError: If ``attribution`` is not a model-layer EWMA regression result.
        ValueError: If required returns or annualised components are missing or volatility is not
            finite and positive.
        RuntimeError: If the common-denominator model contributions do not reconstruct the total.
    """
    if not isinstance(attribution, ModelLayerEwmaRegressionAttribution):
        raise TypeError(
            'attribution must be ModelLayerEwmaRegressionAttribution, got '
            f'{type(attribution)!r}'
        )
    return _compute_model_layer_sharpe_contributions(
        annualised_components=attribution.annualised_components,
        periodic_returns=attribution.periodic_returns,
        freq=attribution.freq,
        span=attribution.span,
    )


def compute_model_layer_ewma_alpha_attribution(
        benchmark_nav: pd.Series,
        risk_layer_nav: pd.Series,
        signal_layer_nav: pd.Series,
        full_model_nav: pd.Series,
        freq: str = 'ME',
        beta_span: int = 36,
        beta_lag: int = 1,
        beta_init_value: float = 1.0,
        mean_adj_type: MeanAdjType = MeanAdjType.EWMA,
        *,
        full_model_net_nav: Optional[pd.Series] = None,
) -> ModelLayerEwmaAlphaAttribution:
    """Estimate model-layer alpha using point-in-time, lagged EWMA betas.

    QIS estimates each layer beta after observing return ``t`` and applies it only from
    ``t + beta_lag`` onward. ``beta_init_value`` is a one-observation prior, not only a
    placeholder: ``compute_ewm_beta_alpha_forecast`` replaces the first informative observation
    of each layer (the first jointly finite pair with a non-zero centred benchmark return ``x``)
    by the pseudo-observation ``(x, beta_init_value * x)``, which also seeds both EWMA moments.
    The first finite estimate therefore equals the prior, and every later estimate keeps the
    pseudo-observation in both moments with weight ``lambda^k`` after ``k`` further periods. An
    ordinary observation enters with weight ``1 - lambda``, so the prior weighs as much as
    ``(beta_span + 1) / 2`` ordinary observations of its date, 18.5 at the default span of 36.
    The applied betas also use the prior while no lagged estimate exists. With the default EWMA mean
    adjustment and ``InitType.X0``, the first centred observation is zero, so the first estimated
    beta remains NaN for audit while applied betas remain finite. Alpha is the realised
    step-ahead beta-adjusted log return; the contemporaneous EWMA alpha returned by the lower-level
    estimator is deliberately not used.

    Args:
        benchmark_nav: Benchmark NAV or price index.
        risk_layer_nav: NAV produced using the risk layer without alpha signals.
        signal_layer_nav: NAV of the portfolio built from the signals alone.
        full_model_nav: NAV of the fully integrated model.
        freq: Return frequency. Defaults to month-end.
        beta_span: EWMA beta span in return periods. Defaults to 36.
        beta_lag: Periods between beta estimation and application. Defaults to one.
        beta_init_value: Finite one-observation beta prior, used as the applied beta before
            the first lagged estimate and retained in later estimates with weight ``lambda^k``
            after ``k`` periods.
            Defaults to one.
        mean_adj_type: Point-in-time beta mean adjustment. Defaults to EWMA. ``INSAMPLE`` is
            rejected because it is forward-looking.
        full_model_net_nav: Optional same-weights NAV after trading costs. Adds exact log-return
            cost drag and net total alpha on the unchanged gross-model beta basis.

    Returns:
        Rolling betas, exact realised alpha components and expanding alpha estimates.

    Raises:
        TypeError: If NAV inputs do not have a DatetimeIndex or ``mean_adj_type`` is not an enum.
        ValueError: If estimator settings or the common return sample are invalid.
        RuntimeError: If beta estimates contain non-leading missing values or outputs are not
            finite.
    """
    _validate_positive_integer(value=beta_span, name='beta_span')
    _validate_positive_integer(value=beta_lag, name='beta_lag')
    if not np.isfinite(beta_init_value):
        raise ValueError(f'beta_init_value must be finite, got {beta_init_value!r}')
    if not isinstance(mean_adj_type, MeanAdjType):
        raise TypeError(f'mean_adj_type must be MeanAdjType, got {mean_adj_type!r}')
    if mean_adj_type is MeanAdjType.INSAMPLE:
        raise ValueError('MeanAdjType.INSAMPLE is forward-looking and not allowed here')
    periodic_returns = _to_common_model_layer_returns(
        benchmark_nav=benchmark_nav,
        risk_layer_nav=risk_layer_nav,
        signal_layer_nav=signal_layer_nav,
        full_model_nav=full_model_nav,
        freq=freq,
        full_model_net_nav=full_model_net_nav,
    )
    layer_columns = ['Risk Layer', 'Signal Layer', 'Full Model']
    estimated_betas, *_ = compute_ewm_beta_alpha_forecast(
        x_data=periodic_returns['Benchmark'],
        y_data=periodic_returns[layer_columns],
        span=beta_span,
        mean_adj_type=mean_adj_type,
        init_type=InitType.X0,
        beta_init_value=beta_init_value,
    )
    _validate_estimated_betas(estimated_betas=estimated_betas)
    applied_betas = estimated_betas.shift(beta_lag).fillna(float(beta_init_value))

    benchmark_returns = periodic_returns['Benchmark']
    systematic_returns = applied_betas['Full Model'] * benchmark_returns
    risk_alpha = (
        periodic_returns['Risk Layer']
        - applied_betas['Risk Layer'] * benchmark_returns
    )
    signal_alpha = (
        periodic_returns['Signal Layer']
        - applied_betas['Signal Layer'] * benchmark_returns
    )
    total_alpha = periodic_returns['Full Model'] - systematic_returns
    integration_alpha = total_alpha - risk_alpha - signal_alpha
    component_returns = pd.DataFrame({
        'Benchmark Return': benchmark_returns,
        'Risk Layer Return': periodic_returns['Risk Layer'],
        'Signal Layer Return': periodic_returns['Signal Layer'],
        'Systematic Return': systematic_returns,
        'Total Model Alpha': total_alpha,
        'Risk Layer Alpha': risk_alpha,
        'Signal Layer Alpha': signal_alpha,
        'Integration Alpha': integration_alpha,
        'Full Model Return': periodic_returns['Full Model'],
    })
    if full_model_net_nav is not None:
        component_returns['Trading Cost Drag'] = (
            periodic_returns['Full Model Net'] - periodic_returns['Full Model']
        )
        component_returns['Net Total Model Alpha'] = (
            total_alpha + component_returns['Trading Cost Drag']
        )
        component_returns['Full Model Net Return'] = periodic_returns['Full Model Net']
    if not np.isfinite(component_returns.to_numpy(dtype=float)).all():
        raise RuntimeError('rolling model-layer components contain non-finite values')
    alpha_columns = [
        'Total Model Alpha',
        'Risk Layer Alpha',
        'Signal Layer Alpha',
        'Integration Alpha',
    ]
    if full_model_net_nav is not None:
        alpha_columns.extend(['Trading Cost Drag', 'Net Total Model Alpha'])
    cumulative_alpha = component_returns[alpha_columns].cumsum()
    expanding_annualised_alpha = (
        component_returns[alpha_columns]
        .expanding(min_periods=1)
        .mean()
        .multiply(get_annualization_factor(freq=freq))
    )
    return ModelLayerEwmaAlphaAttribution(
        periodic_returns=periodic_returns,
        estimated_betas=estimated_betas,
        applied_betas=applied_betas,
        component_returns=component_returns,
        cumulative_alpha=cumulative_alpha,
        expanding_annualised_alpha=expanding_annualised_alpha,
        freq=freq,
        beta_span=int(beta_span),
        beta_lag=int(beta_lag),
        beta_init_value=float(beta_init_value),
        mean_adj_type=mean_adj_type,
        nav_start_date=periodic_returns.attrs.get('nav_start_date'),
    )


def compute_model_layer_cumulative_alpha_after_warmup(
        attribution: ModelLayerEwmaAlphaAttribution,
        base_date: pd.Timestamp | str,
        warmup_periods: int = 12,
) -> ModelLayerCumulativeAlphaAttribution:
    """Rebase cumulative lagged-beta alpha after a point-in-time warm-up.

    The base date is the final estimator-only observation. Cumulative alpha is zero on that date,
    and the first accrued residual uses the beta available on the base date. With a one-period
    beta lag this is the base-date estimate, or the explicit prior if that estimate is unavailable.

    Args:
        attribution: Point-in-time EWMA-beta attribution containing realised alpha residuals.
        base_date: Date on which cumulative alpha is rebased to zero.
        warmup_periods: Minimum estimator observations through ``base_date``. Defaults to 12.
            Zero allows an exact reporting base, including the validated initial NAV date.
            The applied beta is the prior until a lagged estimate is available; the prior also
            remains in later estimates with EWMA weight.

    Returns:
        Post-warm-up alpha returns and their unannualised cumulative sums.

    Raises:
        ValueError: If settings, dates or available warm-up observations are invalid.
        RuntimeError: If the first post-warm-up return does not use the base-date beta.
    """
    if (isinstance(warmup_periods, (bool, np.bool_))
            or not isinstance(warmup_periods, (int, np.integer)) or warmup_periods < 0):
        raise ValueError('warmup_periods must be a nonnegative integer')
    requested_base_date = pd.Timestamp(base_date)
    index = attribution.component_returns.index
    if not index.is_unique:
        raise ValueError('rolling attribution index must be unique')
    if not index.is_monotonic_increasing:
        raise ValueError('rolling attribution index must be monotonic increasing')
    is_initial_base = (
        attribution.nav_start_date is not None
        and requested_base_date == attribution.nav_start_date
        and requested_base_date < index[0]
    )
    if requested_base_date not in index and not is_initial_base:
        raise ValueError(
            f'cumulative alpha base date {requested_base_date:%Y-%m-%d} is not in the '
            'periodic return index'
        )
    base_position = -1 if is_initial_base else int(index.get_loc(requested_base_date))
    observed_warmup_periods = base_position + 1
    if observed_warmup_periods < warmup_periods:
        raise ValueError(
            f'cumulative alpha requires at least {warmup_periods} warm-up returns through '
            f'{requested_base_date:%Y-%m-%d}, found {observed_warmup_periods}'
        )
    first_alpha_position = base_position + 1
    if first_alpha_position >= len(index):
        raise ValueError('cumulative alpha base date leaves no subsequent attribution return')
    first_alpha_date = index[first_alpha_position]
    alpha_columns = [
        'Total Model Alpha',
        'Risk Layer Alpha',
        'Signal Layer Alpha',
        'Integration Alpha',
    ]
    if 'Net Total Model Alpha' in attribution.component_returns:
        alpha_columns.extend(['Trading Cost Drag', 'Net Total Model Alpha'])
    alpha_returns = attribution.component_returns.loc[first_alpha_date:, alpha_columns].copy()
    baseline = pd.DataFrame(
        0.0,
        index=pd.DatetimeIndex([requested_base_date]),
        columns=alpha_columns,
    )
    cumulative_alpha = pd.concat([baseline, alpha_returns.cumsum()])
    if attribution.beta_lag == 1:
        expected_first_beta = (
            pd.Series(attribution.beta_init_value, index=attribution.applied_betas.columns)
            if is_initial_base else attribution.estimated_betas.loc[
                requested_base_date
            ].fillna(attribution.beta_init_value)
        )
        if not np.allclose(
                attribution.applied_betas.loc[first_alpha_date],
                expected_first_beta,
                atol=1.0e-12,
                rtol=0.0,
        ):
            raise RuntimeError('first post-warm-up return does not use the base-date beta')
    return ModelLayerCumulativeAlphaAttribution(
        alpha_returns=alpha_returns,
        cumulative_alpha=cumulative_alpha,
        base_date=requested_base_date,
        first_alpha_date=first_alpha_date,
        warmup_periods=int(warmup_periods),
        freq=attribution.freq,
        beta_span=attribution.beta_span,
        beta_lag=attribution.beta_lag,
        beta_init_value=attribution.beta_init_value,
        mean_adj_type=attribution.mean_adj_type,
    )
