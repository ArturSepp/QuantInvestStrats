"""
Ex-post tracking error from NAVs and return differences.

``compute_ewma_realised_tracking_error`` estimates a conditional EWMA series for
point-in-time monitoring. ``compute_te_ir_errors`` and ``compute_info_ratio_table``
estimate unconditional whole-sample tracking error and information-ratio scalars.
Ex-ante tracking error from weights and covariance lives in ``risk_model.py``;
nothing here takes weights.
"""
from numbers import Real
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from qis.models.linear.ewm import compute_ewm_vol
from qis.perfstats.returns import to_returns
from qis.utils.annualisation import (get_annualization_factor,
                                    infer_annualisation_factor_from_df)


def compute_ewma_realised_tracking_error(
        portfolio_nav: pd.Series,
        benchmark_nav: pd.Series,
        ewma_span: int = 36,
        freq: str = 'ME',
        is_log_returns: bool = False,
) -> pd.Series:
    """Compute annualised EWMA realised (ex-post) tracking error from NAVs.

    Both NAVs are resampled to ``freq`` before their period returns are differenced.
    The EWMA variance recursion and its initialisation come from ``compute_ewm_vol``.
    For pandas frequency aliases, annualisation uses the native periods-per-year factor
    for ``freq``, rather than inferring it from the surviving sample. QIS-only schedules
    retain index-based inference. The first ``ewma_span`` estimates are
    masked while the EWMA state warms up. For unconditional whole-sample TE and IR scalars,
    use ``compute_te_ir_errors`` or ``compute_info_ratio_table``.

    Args:
        portfolio_nav: Portfolio NAV time series.
        benchmark_nav: Benchmark NAV time series.
        ewma_span: EWMA span in periods of ``freq``.
        freq: Resampling frequency; pandas aliases also determine annualisation.
            None keeps the input grid. None and QIS-only schedules such as ``D_8H``
            retain annualisation inferred from the surviving return index.
        is_log_returns: If True, use log returns; otherwise use simple returns.

    Returns:
        Annualised realised tracking error named ``'Tracking error'``, indexed by the
        resampled period and NaN during the EWMA warm-up.

    Note:
        The join is ``pd.concat([...], axis=1, sort=True).dropna(how='all').ffill()``.
        A benchmark NAV starting before the portfolio NAV should be clipped by the caller,
        for example with ``TimePeriod.locate``, so the two series share the intended sample.
    """
    navs = pd.concat(
        [portfolio_nav.rename('portfolio'), benchmark_nav.rename('benchmark')],
        axis=1,
        sort=True,
    ).dropna(how='all').ffill()
    returns = to_returns(
        prices=navs,
        freq=freq,
        is_log_returns=is_log_returns,
        drop_first=True,
    )
    return_diff = (returns['portfolio'] - returns['benchmark']).dropna()
    # A short B grid can look calendar-daily, and too few monthly/quarterly returns fall
    # back to 252. Keep explicit pandas-grid risk units stable as observations arrive.
    annualization_factor = None
    if freq is not None:
        try:
            offset = pd.tseries.frequencies.to_offset(freq)
        except ValueError:
            # QIS resampling also accepts bespoke schedules that pandas cannot parse.
            # Keep their existing inference rather than the factor helper's unknown-grid 1.0.
            pass
        else:
            # The helper recognizes C but not 1C. Use pandas' canonical spelling to keep
            # these equivalent aliases on the same annualisation path.
            annualization_factor = get_annualization_factor(offset.freqstr)
    tracking_error = compute_ewm_vol(
        data=return_diff,
        span=ewma_span,
        annualize=True,
        annualization_factor=annualization_factor,
        warmup_period=ewma_span,
    )
    return tracking_error.rename('Tracking error')


def compute_te_ir_errors(
        return_diffs: pd.DataFrame,
        annualization_factor: Optional[float] = None,
) -> Tuple[pd.Series, pd.Series]:
    """Compute whole-sample tracking error and information ratio from return differentials.

    Use ``compute_ewma_realised_tracking_error`` for point-in-time monitoring.

    Args:
        return_diffs: Real-numeric DataFrame of strategy minus benchmark returns per period.
            Nullable real-numeric columns are supported. Missing values are omitted separately
            for each column.
        annualization_factor: Periods per year. An explicit value skips index inference.
            None infers the frequency from the original index, warning and using 252 if
            the frequency cannot be inferred.

    Returns:
        Tracking error and information ratio indexed by strategy. Both use the sample
        standard deviation (ddof=1) and scale by the square root of periods per year.
        Zero spread gives TE zero and IR NaN. Undersized samples give NaNs.

    Raises:
        ValueError: If the supplied annualization factor is not a finite positive number.
    """
    if annualization_factor is None:
        annualization_factor = infer_annualisation_factor_from_df(return_diffs)
    elif (isinstance(annualization_factor, bool)
          or not isinstance(annualization_factor, Real)
          or not np.isfinite(float(annualization_factor))
          or annualization_factor <= 0):
        raise ValueError("annualization_factor must be a finite positive number")
    return _compute_te_ir_errors(return_diffs, float(annualization_factor))


def _compute_te_ir_errors(
    return_diffs: pd.DataFrame, annualisation_factor: float,
) -> Tuple[pd.Series, pd.Series]:
    """Compute whole-sample TE and IR with an explicit number of periods per year."""
    vol_dt = np.sqrt(annualisation_factor)
    values = return_diffs.to_numpy()
    # Nullable columns expose pd.NA in object arrays, which NumPy's NaN mask cannot evaluate.
    # Normalize real-numeric panels only; retain ordinary array precision and do not turn
    # infinities into missing observations or parse nonnumeric inputs as returns.
    if values.dtype == object and all(
            pd.api.types.is_any_real_numeric_dtype(dtype) for dtype in return_diffs.dtypes):
        values = return_diffs.to_numpy(dtype=float, na_value=np.nan)
    avg = np.nanmean(values, axis=0)
    vol = np.nanstd(values, axis=0, ddof=1)
    # NumPy 2.x: explicit out= buffer so masked positions (vol==0) are deterministic nan.
    ir = vol_dt * np.divide(
        avg, vol,
        out=np.full_like(avg, np.nan, dtype=float),
        where=np.greater(vol, 0.0),
    )
    te = pd.Series(vol_dt * vol, index=return_diffs.columns, name='TE')
    ir = pd.Series(ir, index=return_diffs.columns, name='IR')
    return te, ir


def compute_info_ratio_table(
        return_diffs_dict: Dict[str, pd.DataFrame],
        annualization_factor: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute whole-sample TE and IR tables across return-differential panels.

    Use ``compute_ewma_realised_tracking_error`` instead when point-in-time monitoring or a
    conditional tracking-error series is required.

    Args:
        return_diffs_dict: Mapping of asset class label to return-diffs DataFrame.
        annualization_factor: Periods per year for every panel. None preserves separate
            index inference and its fallback warning for each panel.

    Returns:
        Tuple of (te_table, ir_table) DataFrames, columns = asset classes,
        rows = strategies.

    Raises:
        ValueError: If the supplied annualization factor is not a finite positive number.
    """
    te_ac_datas = []
    ir_ac_datas = []
    for ac, data in return_diffs_dict.items():
        te, ir = compute_te_ir_errors(
            return_diffs=data, annualization_factor=annualization_factor)
        te_ac_datas.append(te.rename(ac))
        ir_ac_datas.append(ir.rename(ac))
    te_table = pd.concat(te_ac_datas, axis=1, sort=False)
    ir_table = pd.concat(ir_ac_datas, axis=1, sort=False)
    return te_table, ir_table
