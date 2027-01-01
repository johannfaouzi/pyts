"""Code for Piecewise Aggregate Approximation."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
from numba import njit, prange
from sklearn.base import BaseEstimator

from pyts._base import UnivariateTransformerMixin
from pyts.utils import segmentation
from pyts.utils._utils import _ceil_size, _check_bools, _check_writeable_array


@njit(
    [
        "float64[:,:](float64[:,:], int64, int64, int64[:], int64[:], int64)",
        # The direct unit tests for this private helper pass plain integer
        # arrays for X (unlike its real caller, which always passes
        # float64 after ``check_array``), so both are compiled eagerly.
        "float64[:,:](int64[:,:], int64, int64, int64[:], int64[:], int64)",
    ]
)
def _paa(
    X: npt.NDArray[np.float64],
    n_samples: int,
    n_timestamps: int,
    start: npt.NDArray[np.int64],
    end: npt.NDArray[np.int64],
    n_timestamps_new: int,
) -> npt.NDArray[np.float64]:
    X_paa = np.empty((n_samples, n_timestamps_new))
    for i in prange(n_samples):
        for j in prange(n_timestamps_new):
            window = X[i, start[j] : end[j]]
            value = np.mean(window)
            if not np.isfinite(value):
                # The sum can overflow even though the window mean is finite.
                scale = np.max(np.abs(window))
                value = scale * np.mean(window / scale)
            X_paa[i, j] = value
    return X_paa


class PiecewiseAggregateApproximation(BaseEstimator, UnivariateTransformerMixin):
    """Piecewise Aggregate Approximation.

    Parameters
    ----------
    window_size : int, float or None (default = 1)
        Length of the sliding window. If float, it represents
        a percentage of the size of each time series and must be
        between 0 and 1.

    output_size : int, float or None (default = None)
        Size of the returned time series. If float, it represents
        a percentage of the size of each time series and must be
        between 0. and 1. Ignored if ``window_size`` is not None.
        It can't be None if ``window_size`` is None. If you want to use
        ``output_size`` over ``window_size``, you must set
        ``window_size=None``.

    overlapping : bool (default = True)
        When ``window_size=None``, ``output_size`` is used to derive the window
        size; the window size is fixed if ``overlapping=True`` and may vary
        if ``overlapping=False``. Ignored if ``window_size`` is specified.

    References
    ----------
    .. [1] E. Keogh, K. Chakrabarti, M. Pazzani, and S. Mehrotra,
           "Dimensionality reduction for fast similarity search in large
           time series databases". Knowledge and information Systems,
           3(3), 263-286 (2001).

    Examples
    --------
    >>> from pyts.approximation import PiecewiseAggregateApproximation
    >>> X = [[0, 4, 2, 1, 7, 6, 3, 5],
    ...      [2, 5, 4, 5, 3, 4, 2, 3]]
    >>> transformer = PiecewiseAggregateApproximation(window_size=2)
    >>> transformer.transform(X)
    array([[2. , 1.5, 6.5, 4. ],
           [3.5, 4.5, 3.5, 2.5]])

    """

    def __init__(
        self,
        window_size: int | float | None = 1,
        output_size: int | float | None = None,
        overlapping: bool = True,
    ) -> None:
        self.window_size = window_size
        self.output_size = output_size
        self.overlapping = overlapping

    def fit(
        self, X: npt.ArrayLike | None = None, y: npt.ArrayLike | None = None
    ) -> Self:
        """Pass.

        Parameters
        ----------
        X
            Ignored
        y
            Ignored

        Returns
        -------
        self
            object

        """
        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Reduce the dimensionality of each time series.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)

        Returns
        -------
        X_new : array, shape = (n_samples, n_timestamps_new)

        """
        _check_bools(overlapping=self.overlapping)
        X = cast(npt.NDArray[Any], _check_writeable_array(X))
        n_samples, n_timestamps = X.shape

        window_size, output_size = self._check_params(n_timestamps)
        if window_size == 1:
            return X
        else:
            X = X.astype(np.float64, copy=False)
            start, end, n_timestamps_new = segmentation(
                n_timestamps, window_size, self.overlapping, output_size
            )
            X_paa = _paa(X, n_samples, n_timestamps, start, end, n_timestamps_new)
            return X_paa

    def _check_params(self, n_timestamps: int) -> tuple[int, int | None]:
        if self.window_size is None and self.output_size is None:
            raise TypeError("'window_size' and 'output_size' cannot be both None.")
        if self.window_size is not None:
            if not isinstance(self.window_size, (int, np.integer, float, np.floating)):
                raise TypeError(
                    "If specified, 'window_size' must be an integer or a float."
                )
            if isinstance(self.window_size, (int, np.integer)):
                if not 1 <= self.window_size <= n_timestamps:
                    raise ValueError(
                        "If 'window_size' is an integer, it must be greater "
                        "than or equal to 1 and lower than or equal to "
                        f"n_timestamps (got {self.window_size})."
                    )
                window_size = self.window_size
            else:
                if not 0 < self.window_size <= 1:
                    raise ValueError(
                        "If 'window_size' is a float, it must be greater "
                        "than 0 and lower than or equal to 1 "
                        f"(got {self.window_size})."
                    )
                window_size = _ceil_size(self.window_size * n_timestamps)
            output_size = None
        else:
            if not isinstance(self.output_size, (int, np.integer, float, np.floating)):
                raise TypeError(
                    "If specified, 'output_size' must be an integer or a float."
                )
            if isinstance(self.output_size, (int, np.integer)):
                if not 1 <= self.output_size <= n_timestamps:
                    raise ValueError(
                        "If 'output_size' is an integer, it must be greater "
                        "than or equal to 1 and lower than or equal to "
                        f"n_timestamps (got {self.output_size})."
                    )
                output_size = self.output_size
            else:
                if not 0 < self.output_size <= 1.0:
                    raise ValueError(
                        "If 'output_size' is a float, it must be greater "
                        "than 0 and lower than or equal to 1 "
                        f"(got {self.output_size})."
                    )
                output_size = _ceil_size(self.output_size * n_timestamps)
            window_size, remainder = divmod(n_timestamps, output_size)
            if remainder != 0:
                window_size += 1
        return window_size, output_size
