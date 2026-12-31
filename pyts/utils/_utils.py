"""Code for utility tools."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any, cast

import numpy as np
import numpy.typing as npt
from numba import njit
from numpy.lib.stride_tricks import as_strided
from sklearn.utils import check_array, check_X_y


def _word_vectorizer_params() -> dict[str, Any]:
    """Keyword arguments for the vectorizers that count the words of pyts.

    Words are separated by single spaces and use any alphabet, but
    scikit-learn's defaults lowercase the text (merging symbols that only
    differ by case, such as ``'a'`` and ``'A'``) and only keep tokens of at
    least two word characters (dropping one-symbol words and symbols such as
    ``'+'`` or ``'-'``). Every whitespace-separated word is kept as is instead.
    """
    return {'lowercase': False, 'token_pattern': r'\S+'}


def _check_bools(**params: Any) -> None:
    """Check that each parameter is a bool.

    Any value is truthy or falsy, so a value such as the string ``'False'``
    would otherwise be silently used as ``True``. As in scikit-learn, only
    ``bool`` and ``numpy.bool_`` are accepted (not ``0`` or ``1``).
    """
    for name, value in params.items():
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"'{name}' must be a bool (got {value!r}).")


def _check_writeable_array(array: Any, **kwargs: Any) -> Any:
    """Validate an array with ``check_array`` and make sure it is writeable.

    The compiled (numba) functions only accept writeable arrays, whereas
    ``DataFrame.to_numpy()`` (pandas 3), ``numpy.load(..., mmap_mode='r')`` and
    joblib (for the arrays given to its workers) may return read-only arrays.
    These arrays are copied, the other ones are not.
    """
    # pyrefly's scikit-learn stubs predate ``force_writeable`` (scikit-learn 1.6).
    return check_array(array, force_writeable=True, **kwargs)  # pyrefly: ignore[unexpected-keyword]


def _check_writeable_X_y(X: Any, y: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Validate X and y with ``check_X_y`` and make sure they are writeable.

    See ``_check_writeable_array``.
    """
    return check_X_y(X, y, force_writeable=True, **kwargs)  # pyrefly: ignore[unexpected-keyword]


def _as_writeable(array: Any) -> Any:
    """Return the array itself if it is writeable, and a writeable copy otherwise.

    This is for the fitted attributes given to the compiled (numba) functions.
    They are read-only after ``joblib.load(..., mmap_mode='r')``, and joblib gives
    the ones above 1 MiB to its workers as read-only memory maps.
    """
    return np.require(array, requirements='W')


def _ceil_size(value: float) -> int:
    """Round up a size computed as a fraction of another size.

    Products such as ``0.07 * 100`` are not exact in floating point (they give
    ``7.000000000000001``), so rounding them up directly would give one more
    than the documented ``ceil(fraction * size)``. The product is rounded to 9
    decimals before being rounded up.
    """
    return int(np.ceil(np.round(value, 9)))


def _ceil_sizes(values: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """Array version of ``_ceil_size``."""
    return np.ceil(np.round(values, 9)).astype('int64')


def _integer_linspace(start: Any, stop: Any, num: int) -> npt.NDArray[np.int64]:
    """Return ``num`` evenly spaced numbers from start to stop, rounded down.

    ``np.linspace(start, stop, num).astype('int64')`` is not exact: a value that
    should be an integer may be slightly lower in floating point (such as
    ``29.999999999999996``) and is then rounded down to the previous integer.
    ``start`` and ``stop`` must be integers or arrays of integers with
    ``start <= stop``. For arrays, the numbers are along the last axis.
    """
    start = np.expand_dims(np.asarray(start, dtype=np.int64), -1)
    stop = np.expand_dims(np.asarray(stop, dtype=np.int64), -1)
    steps = np.arange(num, dtype=np.int64)
    return start + (stop - start) * steps // max(num - 1, 1)


def _quantile_edges(X: npt.NDArray[np.float64], n_bins: int) -> npt.NDArray[np.float64]:
    """Return the quantiles that split each row of X into bins.

    The quantiles are computed with linear interpolation, as in
    ``np.percentile``, but their positions are computed with integers: a quantile
    that is a value of X is exactly this value. With a rounding error, this value
    would be on the wrong side of the edge.
    """
    X_sorted = np.sort(X, axis=1)
    last = X.shape[1] - 1
    idx, remainder = np.divmod(np.arange(1, n_bins) * last, n_bins)
    lower = X_sorted[:, idx]
    # At exact ranks avoid subtracting a distant neighbor with zero weight.
    upper = X_sorted[:, idx + (remainder != 0)]
    weight = remainder / n_bins
    with np.errstate(over='ignore'):
        edges = lower + (upper - lower) * weight
    # Opposite signs can give an infinite span even for finite observations.
    i, j = np.nonzero(np.isinf(edges))
    edges[i, j] = lower[i, j] * (1 - weight[j]) + upper[i, j] * weight[j]
    # With right-closed bins an interpolated edge must exclude the upper value.
    rounded_up = (edges >= upper) & (lower < upper)
    edges[rounded_up] = np.nextafter(upper[rounded_up], lower[rounded_up])
    return edges


def segmentation(
    ts_size: int,
    window_size: int,
    overlapping: bool = False,
    n_segments: int | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Compute the indices for Piecewise Agrgegate Approximation.

    Parameters
    ----------
    ts_size : int
        The size of the time series.

    window_size : int
        The size of the window.

    overlapping : bool (default = False)
        If True, overlapping windows may be used. If False, non-overlapping
        are used.

    n_segments : int or None (default = None)
        The number of windows. If None, the number is automatically
        computed using ``window_size``.

    Returns
    -------
    start : array
        The lower bound for each window.

    end : array
        The upper bound for each window.

    size : int
        The size of ``start``.

    Examples
    --------
    >>> from pyts.utils import segmentation
    >>> start, end, size = segmentation(ts_size=12, window_size=3)
    >>> print(start)
    [0 3 6 9]
    >>> print(end)
    [ 3  6  9 12]
    >>> size
    4

    """
    _check_bools(overlapping=overlapping)
    if not isinstance(ts_size, (int, np.integer)):
        raise TypeError("'ts_size' must be an integer.")
    if not ts_size >= 2:
        raise ValueError(
            f"'ts_size' must be an integer greater than or equal to 2 (got {ts_size})."
        )
    if not isinstance(window_size, (int, np.integer)):
        raise TypeError("'window_size' must be an integer.")
    if not window_size >= 1:
        raise ValueError(
            "'window_size' must be an integer greater than or "
            f"equal to 1 (got {window_size})."
        )
    if not window_size <= ts_size:
        raise ValueError(
            "'window_size' must be lower than or equal to "
            f"'ts_size' ({window_size} > {ts_size})."
        )
    if not (n_segments is None or isinstance(n_segments, (int, np.integer))):
        raise TypeError("'n_segments' must be None or an integer.")
    if isinstance(n_segments, (int, np.integer)):
        # A single segment (the whole series) is valid: it is what PAA,
        # GramianAngularField and the bag-of-words estimators need for an
        # output or word size of 1.
        if not n_segments >= 1:
            raise ValueError(
                "If 'n_segments' is an integer, it must be greater than or "
                f"equal to 1 (got {n_segments})."
            )
        if not n_segments <= ts_size:
            raise ValueError(
                "If 'n_segments' is an integer, it must be lower than or "
                f"equal to 'ts_size' ({n_segments} > {ts_size})."
            )

    if n_segments is None:
        quotient, remainder = divmod(ts_size, window_size)
        n_segments = quotient if remainder == 0 else quotient + 1

    if not overlapping:
        bounds = _integer_linspace(0, ts_size, n_segments + 1)
        start = bounds[:-1]
        end = bounds[1:]
        size = start.size
        return start, end, size
    else:
        n_overlapping = (n_segments * window_size) - ts_size
        # The overlaps are negative if the windows are too short to cover the
        # whole time series.
        overlaps = np.sign(n_overlapping) * _integer_linspace(
            0, abs(n_overlapping), n_segments
        )
        bounds = np.arange(0, (n_segments + 1) * window_size, window_size)
        start = bounds[:-1] - overlaps
        end = bounds[1:] - overlaps
        size = start.size
        return start, end, size


# Deliberately left without an explicit signature (unlike the other
# ``@njit`` functions in this package): the public ``windowed_view`` calls
# ``check_array(X, dtype=None)``, so it preserves whatever numeric dtype
# the caller passes (its own doctest exercises it with an integer array),
# and numpy's default integer width itself varies by platform. An eager
# signature would either narrow this to a single dtype (breaking that
# documented flexibility) or require guessing every dtype ever passed;
# lazy compilation is the correct choice here.
@njit()
def _windowed_view(
    X: npt.NDArray[Any],
    n_samples: int,
    n_timestamps: int,
    window_size: int,
    window_step: int,
) -> npt.NDArray[Any]:
    overlap = window_size - window_step
    shape_new = (
        n_samples,
        (n_timestamps - overlap) // window_step,
        window_size // 1,
    )
    s0, s1 = X.strides
    strides_new = (s0, window_step * s1, s1)
    return as_strided(X, shape=shape_new, strides=strides_new)


def windowed_view(
    X: npt.ArrayLike, window_size: int, window_step: int = 1
) -> npt.NDArray[Any]:
    """Return a windowed view of a 2D array.

    Parameters
    ----------
    X : array-like, shape = (n_samples, n_timestamps)
        Input data.

    window_size : int
        The size of the window. It must be between 1 and ``n_timestamps``.

    window_step : int (default = 1)
        The step of the sliding window

    Returns
    -------
    X_new : array, shape = (n_samples, n_windows, window_size)
        Windowed view of the input data. ``n_windows`` is computed as
        ``(n_timestamps - window_size + window_step) // window_step``.

    Examples
    --------
    >>> import numpy as np
    >>> from pyts.utils import windowed_view
    >>> windowed_view(np.arange(6).reshape(1, -1), window_size=2)
    array([[[0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5]]])

    """
    X = cast(npt.NDArray[Any], check_array(X, dtype=None))
    n_samples, n_timestamps = X.shape

    if not isinstance(window_size, (int, np.integer)):
        raise TypeError("'window_size' must be an integer.")
    if not 1 <= window_size <= n_timestamps:
        raise ValueError("'window_size' must be an integer between 1 and n_timestamps.")
    if not isinstance(window_step, (int, np.integer)):
        raise TypeError("'window_step' must be an integer.")
    if not 1 <= window_step <= n_timestamps:
        raise ValueError("'window_step' must be an integer between 1 and n_timestamps.")

    return _windowed_view(X, n_samples, n_timestamps, window_size, window_step)
