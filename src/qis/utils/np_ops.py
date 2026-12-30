"""
numpy helpers for panels that carry nans: nan-safe reductions, finite mapping and broadcasting.

``np_nanmean``, ``np_nanstd``, ``np_nanvar`` and ``np_nansum`` are numba kernels over a 2-d
array. The first three return nan on an all-nan slice rather than raising a RuntimeWarning;
``np_nansum`` returns 0.0 there, as numpy does. The ``ddof=1`` correction is applied explicitly,
since numba does not accept ddof - and it is on by default in ``np_nanstd`` but not in
``np_nanvar``, so the two disagree unless ddof is passed.

``to_finite_np``, ``to_finite_reciprocal`` and ``to_finite_ratio`` map +-inf and nan onto a fill
value or a clip range before dividing, since pandas treats +-inf differently from nan.
``set_nans_for_warmup_period`` blanks the first ``warmup_period`` finite observations of a
column, counted from its first finite value, and blanks the column entirely when fewer remain.

Frame-level equivalents that keep the index and columns are in ``df_ops.py``.
"""
import numpy as np
import pandas as pd
from enum import Enum
from typing import Union, Optional, Tuple, Callable
from numba import njit

from qis.utils._pandas_compat import float_working_panel


@njit
def np_apply_along_axis(func, axis: int, a: np.ndarray) -> np.ndarray:
    """
    numba function to apply func for 2-d array
    https://github.com/numba/numba/issues/1269
    """
    assert a.ndim == 2
    assert axis in [0, 1]

    if axis == 0:
        result = np.zeros((1, a.shape[1]))
        for i in range(a.shape[1]):
            result[0, i] = func(a[:, i])
    else:  # axis=1 with keep dims
        result = np.zeros((a.shape[0], 1))
        for i in range(a.shape[0]):
            result[i] = func(a[i, :])
    return result


@njit
def _nan_apply_along_axis_2d(func, axis: int, a: np.ndarray) -> np.ndarray:
    """
    Like np_apply_along_axis, but returns NaN for all-NaN slices instead of
    calling `func` on them. Avoids 'Degrees of freedom <= 0' and 'Mean of
    empty slice' RuntimeWarnings from np.nanvar/np.nanstd/np.nanmean.
    """
    assert a.ndim == 2
    assert axis in [0, 1]

    if axis == 0:
        result = np.zeros((1, a.shape[1]))
        for i in range(a.shape[1]):
            col = a[:, i]
            if np.all(np.isnan(col)):
                result[0, i] = np.nan
            else:
                result[0, i] = func(col)
    else:  # axis=1 with keep dims
        result = np.zeros((a.shape[0], 1))
        for i in range(a.shape[0]):
            row = a[i, :]
            if np.all(np.isnan(row)):
                result[i] = np.nan
            else:
                result[i] = func(row)
    return result


@njit
def np_min(a: np.ndarray, axis: int = 1) -> np.ndarray:
    """
    min of 2-d array along axis
    """
    return np_apply_along_axis(func=np.min, axis=axis, a=a)


@njit
def np_nanmean(a: np.ndarray, axis: int = 1) -> np.ndarray:
    """
    nanmean of 2-d array along axis
    """
    return _nan_apply_along_axis_2d(func=np.nanmean, axis=axis, a=a)


@njit
def np_nansum(a: np.ndarray, axis: int = 1, keep_dim: bool = True) -> np.ndarray:
    """
    nansum of 2-d array along axis
    """
    result = np_apply_along_axis(func=np.nansum, axis=axis, a=a)
    if not keep_dim:
        result = result.reshape(1, -1)
        result = result
    return result


@njit
def np_nanstd(a: np.ndarray, axis: int = 1, ddof: int = 1) -> np.ndarray:
    """
    nan std of 2-d array along axis
    """
    avg_std = _nan_apply_along_axis_2d(func=np.nanstd, axis=axis, a=a)
    if ddof == 1:  # numbda does not recognise ddof as param to nanstd
        n = np_apply_along_axis(func=np.count_nonzero, axis=axis, a=~np.isnan(a))
        avg_std = np.where(n > 1, avg_std*np.sqrt(n / (n - 1.0)), np.nan)
    return avg_std


@njit
def np_nanvar(a: np.ndarray, axis: int = 1, ddof: int = 0) -> np.ndarray:
    """
    nan std of 2-d array along axis
    """
    avg_var = _nan_apply_along_axis_2d(func=np.nanvar, axis=axis, a=a)
    if ddof == 1:  # numbda does not recognise ddof as param to nanstd
        n = np_apply_along_axis(func=np.count_nonzero, axis=axis, a=~np.isnan(a))
        avg_var = np.where(n > 1, avg_var*n / (n - 1.0), np.nan)
    return avg_var


@njit
def np_cumsum(a: np.ndarray, axis: int = 1) -> np.ndarray:
    """
    cannot do  return np_apply_along_axis(func=np.cumsum, axis=axis, a=a)
    because the axes is not reduced
    """
    result = np.zeros_like(a)
    if axis == 0:
        result[0] = a[0]
        for k in range(1, a.shape[0]):
            result[k] = result[k-1]+a[k]
    elif axis == 1:
        result[:, 0] = a[:, 0]
        for k in range(1, a.shape[1]):
            result[:, k] = result[:, k - 1] + a[:, k]
    return result


@njit
def repeat_by_columns(a: np.ndarray, n: int) -> np.ndarray:
    return a.repeat(n).reshape((-1, n))


@njit
def repeat_by_rows(a: np.ndarray, n: int) -> np.ndarray:
    return a.repeat(n).reshape((-1, n)).T


@njit
def a_rank(a: np.ndarray, axis: int = 1) -> np.ndarray:
    order = a.argsort(axis=axis)  # get indices that sort array
    rank = order.argsort(axis=axis)
    return rank


@njit
def nan_func_to_data(a: np.ndarray,
                     func: Callable[[np.ndarray], np.ndarray] = np.nanmean,
                     axis: int = 0
                     ) -> np.ndarray:
    """
    apply nan sensitive function to data
    for pandas:  a.dim=2, a.shape = (nrows, ncols)
    row or columns wise operation equivalent to
    out = np.where(ind_all_nans, nans, np.nanmean(a=a, axis=axis))
    avoiding RuntimeWarning: Mean of empty slice
    """

    # simple case: a is one dimensional, axis do not matter then
    if a.ndim == 1:
        if axis == 0:
            if not np.all(np.isnan(a)):
                out = func(a)
            else:
                out = np.nan
        else:  # for 1-d array, we assume that func[a_n] = a_n
            raise ValueError(f"axis=1 not defined for 1-d array")

    else:
        nrows = a.shape[0]
        ncols = a.shape[1]

        if axis == 0:
            out = np.full(ncols, np.nan, dtype=np.double)
        else:
            out = np.full(nrows, np.nan, dtype=np.double)

        if axis == 0:  # column wise
            for col_idx in np.arange(ncols):
                col_a = a[:, col_idx]
                if not np.all(np.isnan(col_a)):
                    out[col_idx] = func(col_a)

        else:  # row wise
            for row_idx in np.arange(nrows):
                row_a = a[row_idx]
                if not np.all(np.isnan(row_a)):
                    out[row_idx] = func(row_a)

    return out


@njit
def to_finite(a: np.ndarray, fill_value: float = 0.0) -> np.ndarray:
    return np.where(np.isfinite(a), a, fill_value)


def to_finite_np(data: Union[pd.Series, pd.DataFrame, np.ndarray],
                 fill_value: float = 0.0,
                 a_min: Optional[float] = None,
                 a_max: Optional[float] = None,
                 is_min_max_clip_fill: bool = True  # will be filled at min or max
                 ) -> np.ndarray:
    """Replace nonfinite values with the requested fill before applying optional bounds.

    Dense DataFrames can mix pandas nullable Float32 and Float64 columns with NumPy float16,
    float32 or float64 columns. Conversion uses the panel's common floating dtype before
    applying the fill and bounds.
    """
    if isinstance(data, pd.DataFrame):
        data_np = float_working_panel(data).to_numpy()
    elif isinstance(data, pd.Series):
        data_np = data.to_numpy()
    elif isinstance(data, np.ndarray):
        data_np = data.copy()
    else:
        raise TypeError(f"unsuported {type(data)}")

    # The Python path needs no JIT for this expression. Other dtypes, scalars and array
    # subclasses can have different NumPy/Numba promotion or dispatch behavior, so keep
    # those inputs on the native compiled path, including its existing diagnostics.
    if (type(data_np) is np.ndarray and data_np.dtype == np.float64
            and data_np.ndim in (1, 2) and type(fill_value) is float):
        data_np = np.where(np.isfinite(data_np), data_np, fill_value)
    else:
        data_np = to_finite(data_np, fill_value)

    if a_min is not None or a_max is not None:
        if is_min_max_clip_fill:
            data_np = np.clip(a=data_np, a_min=a_min, a_max=a_max)
        else:
            if a_max is not None:
                data_np = np.where(np.greater(data_np, a_max), np.nan, data_np)
            if a_min is not None:
                data_np = np.where(np.less(data_np, a_min), np.nan, data_np)

    return data_np


def to_finite_reciprocal(data: Union[pd.Series, pd.DataFrame, np.ndarray],
                         fill_value: float = 0.0,
                         is_gt_zero: bool = True,
                         a_min: float = None,
                         a_max: float = None
                         ) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
    """
    finite repciprocal with inf fills
    """
    x_min, x_max = None, None
    if a_min is not None:
        x_max = 1.0 / a_min
    if a_max is not None:
        x_min = 1.0 / a_max

    x = to_finite_np(data, fill_value=fill_value, a_min=x_min, a_max=x_max)
    cond = None
    if is_gt_zero:
        cond = np.greater(x, 0.0)
    # NumPy 2.x: `where=` without `out=` leaves masked entries uninitialized.
    # Provide an explicit nan-filled `out` buffer so masked positions are well-defined.
    rec_buf = np.full_like(x, np.nan, dtype=float)
    np.reciprocal(x, out=rec_buf, where=cond)
    rec_x = np.where(cond, rec_buf, np.nan)
    rec_x = to_finite(rec_x, fill_value)

    if isinstance(data, pd.DataFrame):
        rec_x = pd.DataFrame(rec_x, columns=data.columns, index=data.index)
    elif isinstance(data, pd.Series):
        rec_x = pd.Series(rec_x, name=data.name, index=data.index)

    return rec_x


def to_finite_ratio(x: Union[pd.Series, pd.DataFrame, np.ndarray],
                    y: Union[pd.Series, pd.DataFrame, np.ndarray],
                    fill_value: float = np.nan
                    ) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
    """
    finite ratio x / y
    """
    x_np = to_finite_np(x, fill_value=fill_value)
    y_np = to_finite_np(y, fill_value=fill_value)
    # NumPy 2.x requires explicit `out=` to avoid uninitialized memory where the mask is False.
    x_y = np.divide(
        x_np, y_np,
        out=np.full_like(x_np, np.nan, dtype=float),
        where=~np.isclose(y_np, 0.0),
    )

    if isinstance(x, pd.DataFrame):
        x_y = pd.DataFrame(x_y, columns=x.columns, index=x.index)
    elif isinstance(x, pd.Series):
        x_y = pd.Series(x_y, name=x.name, index=x.index)

    return x_y


@njit
def _covar_to_corr_array(
        values: np.ndarray,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize a square covariance array and return correlation, volatility, validity."""
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("covariance matrix must be square")

    n = values.shape[0]
    scale = 0.0
    for row in range(n):
        for column in range(n):
            value = values[row, column]
            if np.isfinite(value):
                scale = max(scale, abs(value))
    tolerance = 100.0 * np.finfo(np.float64).eps * scale

    vols = np.full(n, np.nan)
    valid_variances = np.zeros(n, dtype=np.bool_)
    for idx in range(n):
        variance = values[idx, idx]
        if np.isfinite(variance):
            if variance < -tolerance:
                raise ValueError("covariance diagonal contains materially negative values")
            if variance > tolerance:
                vols[idx] = np.sqrt(variance)
                valid_variances[idx] = True

    corr = np.full_like(values, np.nan)
    for row in range(n):
        if valid_variances[row]:
            for column in range(n):
                if valid_variances[column] and np.isfinite(values[row, column]):
                    corr[row, column] = values[row, column] / (vols[row] * vols[column])
            corr[row, row] = 1.0
    return corr, vols, valid_variances


def covar_to_corr(covar: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame]:
    """
    convert a covariance matrix to the corresponding correlation matrix.

    Computes ``D^-1 Σ D^-1`` with ``D = diag(sqrt(diag(Σ)))``, so the diagonal becomes one and the
    off-diagonal entries become correlations. A zero, non-finite, or round-off-negative variance
    has no defined correlation, so its row and column are returned as missing without emitting a
    floating-point warning.

    Args:
        covar: Square covariance matrix as an array or labelled DataFrame.

    Returns:
        The correlation matrix in the same container type as the input.

    Raises:
        ValueError: If the input is not square or contains a materially negative variance.
    """
    if isinstance(covar, pd.DataFrame):
        values = covar.to_numpy(dtype=float, na_value=np.nan)
    else:
        values = np.asarray(covar, dtype=float)
    corr, _, _ = _covar_to_corr_array(values)

    if isinstance(covar, pd.DataFrame):
        return pd.DataFrame(corr, index=covar.index, columns=covar.columns)
    return corr


def np_get_sorted_idx(a: np.ndarray) -> np.ndarray:
    """
    return indexes of sorted array
    """
    sorted_idx = a.argsort().argsort()  # need to apply double argsort
    return sorted_idx


def np_array_to_df_columns(a: np.ndarray, ncols: int) -> np.ndarray:
    """
    broadcast a 1-d array down the columns of a frame-shaped array.

    For applying a per-date vector across every asset: the array of length ``len(df.index)`` is
    tiled into shape ``(len(a), ncols)``, so it can multiply or divide a panel elementwise without
    relying on pandas alignment.

    Args:
        a: values, one per row of the target frame
        ncols: number of columns to broadcast across

    Returns:
        an array of shape ``(len(a), ncols)`` with ``a`` repeated in every column
    """
    return np.tile(a, (ncols, 1)).T


def np_array_to_df_index(a: np.ndarray, n_index: int) -> np.ndarray:
    """
    in case operation of np array is needed to apply to pandas row wise,
    the numpy array is broadcast to pandas index
    the lenth = pandas.index
    """
    return np.tile(a, (n_index, 1))


def np_array_to_n_column_array(a: np.ndarray, ncols: int) -> np.ndarray:
    """
    for numpy broadcast of t-dim array to t-n dim array
    """
    return np.tile(a, (1, ncols))


def np_array_to_t_rows_array(a, t_rows: int) -> np.ndarray:
    """
    for numpy broadcast of t-dim array to t-n dim array
    """
    return np.tile(a, (t_rows, 1))


def np_array_to_matrix(a: np.ndarray, ncols: int) -> np.ndarray:
    """
    convert series too pandas dimension
    """
    matrix = np.broadcast_to(a, (ncols, len(a))).T
    return matrix


class RollFillType(Enum):
    NAN = 1  # empty is filled by nan
    ROLLOVER = 2  # corresponds to np.roll
    LAST_FILL = 3 # replace last left or right values


def np_shift(a: np.ndarray,
             shift: int,
             roll_fill_type: RollFillType = RollFillType.NAN
             ) -> np.ndarray:
    """
    shift numpy array
    """
    if a.ndim > 1:
        raise TypeError('only 1-d arrays are supported')
    n = a.shape[0]

    # Use np.empty (not np.empty_like) to avoid inheriting read-only flags
    # from arrays that came out of pandas under pandas 3.0 CoW.
    result = np.empty(a.shape, dtype=a.dtype)

    if shift > 0:
        result[shift:] = a[:-shift]

        if roll_fill_type == RollFillType.NAN:
            result[:shift] = np.nan
        elif roll_fill_type == RollFillType.ROLLOVER:
            result[:shift] = a[n-shift:]
        elif roll_fill_type == RollFillType.LAST_FILL:
            result[:shift] = a[0]

    elif shift < 0:
        result[:shift] = a[-shift:]

        if roll_fill_type == RollFillType.NAN:
            result[shift:] = np.nan
        elif roll_fill_type == RollFillType.ROLLOVER:
            result[shift:] = a[:-shift]
        elif roll_fill_type == RollFillType.LAST_FILL:
            result[shift:] = a[-1]

    else:
        result[:] = a

    return result


@njit
def compute_expanding_power(n: int, power_lambda: float, reverse_columns: bool = False) -> np.ndarray:
    """
    compute expanding power = [1, lambda, lambda^2, ...]
    """
    a = np.log(power_lambda) * np.ones(n)
    a[0] = 0.0
    b = np.exp(np.cumsum(a))
    if reverse_columns:
        b = b[::-1]
    return b


def running_mean(x: np.ndarray, n: int, fill_value: float = np.nan) -> np.ndarray:
    x = to_finite_np(data=x, fill_value=fill_value)
    # Use pandas built-in .mean() (faster than .apply(lambda) and avoids
    # 'Mean of empty slice' warnings from all-NaN prefix windows).
    rolling_s = pd.Series(x).rolling(n, min_periods=1).mean()
    rolling_s = rolling_s.ffill()  # when x has sequence of nans longer than n
    return rolling_s.to_numpy()


def compute_paired_signs(x: np.ndarray,
                         y: np.ndarray,
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    compute signs equality of x and y excluding 0.0
    """
    joint_cond = np.logical_not(np.logical_and(np.isclose(x, 0.0), np.isclose(y, 0.0)))
    # NumPy 2.x: supply explicit `out=` buffers so masked positions are deterministic (False).
    sx, sy = np.sign(x), np.sign(y)
    trend_cond = np.equal(sx, sy, out=np.zeros_like(joint_cond), where=joint_cond)
    rev_cond = np.not_equal(sx, sy, out=np.zeros_like(joint_cond), where=joint_cond)
    return joint_cond, trend_cond, rev_cond


@njit
def tensor_mean(a: np.ndarray) -> np.ndarray:
    """
    tensor mean in 1st direction
    typical application tensor of model params in t to compute the time average as (n1,n2)
    """
    nt = a.shape[0]
    n1 = a.shape[1]
    n2 = a.shape[2]
    output = np.zeros((n1, n2))
    for n1_ in range(n1):
        for n2_ in range(n2):
            output[n1_, n2_] = np.nanmean(a[:, n1_, n2_])
    return output


def find_nearest(a: np.ndarray,
                 value: float,
                 is_sorted: bool = True,
                 is_equal_or_largest: bool = False
                 ) -> float:
    """
    find closes element
    https://stackoverflow.com/questions/2566412/find-nearest-value-in-numpy-array
    """
    if is_sorted:
        idx = np.searchsorted(a, value, side="left")
        if is_equal_or_largest:  # return the equal or largest element
            return a[idx]
        else:
            if idx > 0 and (idx == len(a) or np.abs(value - a[idx - 1]) < np.abs(value - a[idx])):
                return a[idx - 1]
            else:
                return a[idx]
    else:
        a = np.asarray(a)
        idx = (np.abs(a - value)).argmin()
    return a[idx]


def compute_histogram_data(a: np.ndarray,
                           x_grid: np.ndarray,
                           name: str = 'Histogram'
                           ) -> pd.Series:
    """Return full-sample shares for bins defined by the supplied grid edges.

    The first edge has value zero. Each subsequent edge labels the bin to its left.
    Bins include their left edge and exclude their right edge, except that the last bin
    includes both edges. Out-of-range observations remain in the denominator.
    """
    if len(x_grid) < 2:
        raise ValueError("x_grid must contain at least two bin edges")
    hist_data, bin_edges = np.histogram(a=a, bins=x_grid)
    hist_data = np.append(0.0, hist_data)  # nothing is before the first grid point
    hist_data = hist_data / len(a)
    hist_data = pd.Series(hist_data, index=bin_edges, name=name)
    return hist_data


def np_nonan_weighted_avg(a: np.ndarray, weights: np.ndarray) -> float:
    """
    compute weighted average of a using weights by masking nans in a
    """
    a = np.where(np.isfinite(a), a, np.nan)
    if np.all(np.isnan(a)):
        va = np.nan
    elif np.all(np.isclose(weights, 0.0)):
        va = 0.0
    else:
        ma = np.ma.MaskedArray(a, mask=np.isnan(a))
        va = np.ma.average(ma, weights=weights)
    return va


def set_nans_for_warmup_period(a: Union[np.ndarray, pd.DataFrame],
                               warmup_period: Union[int, np.ndarray]
                               ) -> Union[np.ndarray, pd.DataFrame]:
    """
    set nans for array a as warmup_period
    warmup_period starts from the first nonnan in a
    """
    if not (isinstance(warmup_period, int) or isinstance(warmup_period, np.ndarray)):
        raise ValueError(f"type={type(warmup_period)}")
    if isinstance(a, pd.DataFrame):
        a0 = a
        # pandas 3.0 + CoW: .to_numpy() returns a non-writable view. Force a writable copy.
        a = a.to_numpy().copy()
    else:
        a0 = None
        a = np.asarray(a)
        if not a.flags.writeable:
            a = a.copy()
    if a.ndim == 2:
        if isinstance(warmup_period, int):
            warmup_period = np.full(a.shape[1], warmup_period)
        if np.any(warmup_period > 0):
            for idx, period in enumerate(warmup_period):
                nan_indicators = np.argwhere(np.isfinite(a[:, idx]))
                if nan_indicators.size > period:
                    a[:nan_indicators[period][0], idx] = np.nan
                else:
                    a[:, idx] = np.nan
    else:
        nan_indicators = np.argwhere(np.isfinite(a))
        if nan_indicators.size > warmup_period:
            a[:nan_indicators[warmup_period][0]] = np.nan
        else:
            a[:] = np.nan
    if a0 is not None:
        a = pd.DataFrame(a, index=a0.index, columns=a0.columns)

    return a
