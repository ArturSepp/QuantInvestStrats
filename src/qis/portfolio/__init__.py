
from qis.portfolio.risk.risk_model import RiskModel, WEIGHT_TOL
from qis.portfolio.risk.covariance_forecast import (
    CovarianceForecastComparison, compare_covariance_forecasts, forecast_portfolio_variances,
)
from qis.portfolio.risk.gaussian_var import (
    GaussianVarSpec, GaussianMonteCarlo, compute_gaussian_portfolio_risk,
)

from qis.portfolio.risk.ex_post_tracking_error import (
    compute_ewma_realised_tracking_error,
    compute_info_ratio_table,
    compute_te_ir_errors,
)

from qis.portfolio.risk.factor_model import (LinearModel,
                                             compute_benchmarks_beta_attribution_from_prices,
                                             compute_benchmarks_beta_attribution_from_returns)

from qis.portfolio.risk.ewm_factor_model import (EwmLinearModel,
                                                 compute_portfolio_ewm_benchmark_betas,
                                                 compute_portfolio_benchmark_ewm_beta_alpha_attribution,
                                                 estimate_ewm_factor_model)

from qis.portfolio.portfolio_data import (PortfolioData,
                                          PortfolioInput,
                                          AttributionMetric,
                                          SnapshotPeriod)

from qis.portfolio.signal_data import StrategySignalData

from qis.portfolio.multi_portfolio_data import MultiPortfolioData

from qis.portfolio.reports.sharpe_difference import (
    compute_sharpe_difference_table, plot_sharpe_difference_table,
)

from qis.portfolio.attribution import (
    ModelLayerAlphaBetaAttribution,
    ModelLayerCumulativeAlphaAttribution,
    ModelLayerEwmaAlphaAttribution,
    ModelLayerEwmaRegressionAttribution,
    compute_model_layer_alpha_beta_attribution,
    compute_model_layer_cumulative_alpha_after_warmup,
    compute_model_layer_ewma_alpha_attribution,
    compute_model_layer_ewma_regression_attribution,
    compute_model_layer_ewma_sharpe_contributions,
    compute_model_layer_ewma_stage_sharpes,
    compute_model_layer_in_sample_sharpe_contributions,
    compute_model_layer_rolling_ewma_regression_alpha,
    ModelFeatureAlphaBetaAttribution,
    ModelLayerNavs,
    compute_model_feature_alpha_beta_attribution,
    PortfolioBreadthResult,
    compute_portfolio_breadth,
    ScoreTiltAttribution,
    compute_score_tilt_attribution,
)

from qis.portfolio.risk.ewm_covar_risk import (limit_weights_to_max_var_limit,
                                               compute_portfolio_var_np,
                                               compute_portfolio_vol,
                                               compute_portfolio_correlated_var_by_groups,
                                               compute_portfolio_independent_var_by_ac)

from qis.portfolio.risk.contributions import (
    compute_benchmark_portfolio_risk_contributions,
    compute_group_portfolio_risk_contribution_ratios,
    compute_portfolio_risk_contribution_ratios,
    compute_portfolio_risk_contributions,
)

from qis.portfolio.backtester import (backtest_model_portfolio, backtest_rebalanced_portfolio)

from qis.portfolio.reports.config import (FactsheetConfig,
                                          FACTSHEET_CONFIG_DAILY_DATA_LONG_PERIOD,
                                          FACTSHEET_CONFIG_DAILY_DATA_SHORT_PERIOD,
                                          FACTSHEET_CONFIG_MONTHLY_DATA_LONG_PERIOD,
                                          FACTSHEET_CONFIG_MONTHLY_DATA_SHORT_PERIOD,
                                          FACTSHEET_CONFIG_QUARTERLY_DATA_LONG_PERIOD,
                                          fetch_factsheet_config_kwargs,
                                          fetch_default_perf_params,
                                          fetch_default_report_kwargs,
                                          ReportingFrequency)

from qis.portfolio.reports.brinson_attribution import (compute_brinson_attribution_table,
                                                       plot_brinson_totals_table,
                                                       plot_brinson_attribution_table)

from qis.portfolio.reports.multi_assets_factsheet import (
    MultiAssetsReport, generate_multi_asset_factsheet)

from qis.portfolio.reports.strategy_factsheet import generate_strategy_factsheet
from qis.portfolio.reports.alpha_coverage import HoldingsAlphaCoverage

from qis.portfolio.reports.strategy_benchmark_factsheet import (
    generate_strategy_benchmark_factsheet_plt, generate_strategy_benchmark_active_perf_plt)

from qis.portfolio.reports.strategy_benchmark_tre_factsheet import (
    weights_tracking_error_report_by_ac_subac, plot_exposures_strategy_vs_benchmark_stack)

from qis.portfolio.reports.multi_strategy_factsheet import generate_multi_portfolio_factsheet

from qis.portfolio.reports.factsheet_facade import factsheet

from qis.portfolio.reports.strategy_signal_factsheet import (generate_weight_change_report,
                                                             generate_current_signal_report,
                                                             generate_strategy_signal_factsheet_by_instrument)

from qis.portfolio.smart_diversification import (SmartDiversificationReport,
                                                 create_overlay_portfolio_curve,
                                                 plot_overlay_allocation_frontier)


# disable requirements for pybloqs
# from qis.portfolio.reports.multi_strategy_factseet_pybloqs import (
#     generate_multi_portfolio_factsheet_with_pybloqs)

from qis.portfolio.risk.stress_testing import (
    FactorScenarioProjection,
    ConditionalScenarioBand,
    FactorSensitivityResult,
    price_target_log_shock,
    return_log_shock,
    duration_log_shock,
    conditional_factor_shock,
    conditional_factor_covariance,
    project_factor_scenarios,
    compute_conditional_scenario_band,
    compute_factor_sensitivity,
)

from qis.portfolio.stress import (
    FactorGroupSpec, HoldingPayoff, InstrumentLeg, InstrumentPortfolio, InstrumentType,
    KinkPolicy, PayoffContext, PortfolioHolding, PortfolioStressResult,
    PortfolioValuationResult, ResponseBasis, ScenarioMode, ShockConvention, StressScenarios,
    StressTestConfig, Underlying, run_portfolio_stress_test,
    StressReportArtifacts, StressReportConfig, generate_portfolio_stress_report,
    FactorExposureSpec, FactorExposureResult, compute_factor_exposure,
    FactorExposureReportConfig, iter_factor_exposure_pages, generate_factor_exposure_report,
    PortfolioAccounting, PositionRole, ReportingBasis, ResponseProvenance,
    HistorySource, ReturnBasis, HistoricalScenarioSelection, AccountAssetClass,
)

from qis.portfolio.attribution.group_exposures import compute_lookthrough_exposures
from qis.portfolio.reports.lookthrough_exposures import generate_lookthrough_exposures_factsheet

from qis.portfolio.fx_accounting import FxAccountSpec, FxAccountData, backtest_fx_account

from qis.portfolio.risk.factors_data import FactorsData
