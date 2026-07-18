"""Numerically stable operations used by HMM algorithms."""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def logsumexp(values: FloatArray, axis: int | None = None) -> FloatArray:
    """Compute the logarithm of summed exponentials without overflow."""
    array = np.asarray(values, dtype=np.float64)
    maximum = np.max(array, axis=axis, keepdims=True)
    safe_maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    total = np.sum(np.exp(array - safe_maximum), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        result = np.log(total) + safe_maximum
    result = np.where(np.isposinf(maximum), np.inf, result)
    result = np.where(np.isneginf(maximum), -np.inf, result)
    result = np.where(np.isnan(maximum), np.nan, result)
    if axis is None:
        return np.asarray(result.squeeze(), dtype=np.float64)
    return np.asarray(np.squeeze(result, axis=axis), dtype=np.float64)
