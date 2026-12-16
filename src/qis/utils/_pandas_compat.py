"""Private adapters preserving QIS contracts across pandas releases."""

import warnings
from typing import Optional

import numpy as np
import pandas as pd


def float_working_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Represent dense nullable floats with NumPy NaNs for numerical kernels.

    Preserve labels and common floating precision. Native panels and panels outside
    the supported floating dtypes pass through unchanged.
    """
    nullable_floats = (pd.Float32Dtype, pd.Float64Dtype)
    floating_dtypes = (np.dtype('float16'), np.dtype('float32'), np.dtype('float64'),
                       pd.Float32Dtype(), pd.Float64Dtype())
    dtypes = panel.dtypes
    if any(isinstance(dtype, nullable_floats) for dtype in dtypes) and all(
            dtype in floating_dtypes for dtype in dtypes):
        numpy_dtypes = [getattr(dtype, 'numpy_dtype', dtype) for dtype in dtypes]
        values = panel.to_numpy(dtype=np.result_type(*numpy_dtypes), na_value=np.nan)
        return pd.DataFrame(values, index=panel.index, columns=panel.columns, copy=False)
    return panel


def infer_freq(index) -> Optional[str]:
    """Infer a frequency string without changing pandas' global inference option.

    Pandas 3.1 can return a DateOffset instead of a string. Only its warning about
    that transition is filtered; other inference warnings and errors still propagate.

    Args:
        index: Datetime-like observations accepted by pandas.infer_freq.

    Returns:
        Inferred pandas frequency string, or None for an irregular grid.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore',
            message=(r'A future version of pandas will return a BaseOffset object '
                     r'instead of a string from infer_freq\.'),
            category=getattr(pd.errors, 'Pandas4Warning', FutureWarning),
        )
        inferred = pd.infer_freq(index)
    return inferred.freqstr if isinstance(inferred, pd.offsets.BaseOffset) else inferred
