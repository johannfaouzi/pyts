"""Code for Recurrence Plot."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
from numba import njit, prange
from numpy.lib.stride_tricks import as_strided
from sklearn.base import BaseEstimator

from pyts._base import UnivariateTransformerMixin
from pyts.utils._utils import _ceil_size, _check_bools, _check_writeable_array


def _trajectories(
    X: npt.NDArray[np.float64 | np.int64], dimension: int, time_delay: int
) -> npt.NDArray[np.float64 | np.int64]:
    n_samples, n_timestamps = X.shape
    shape_new = (
        n_samples,
        n_timestamps - (dimension - 1) * time_delay,
        dimension,
    )
    s0, s1 = X.strides
    strides_new = (s0, s1, time_delay * s1)
    return as_strided(X, shape=shape_new, strides=strides_new)


@njit(["float64(float64, float64)", "float64(int64, int64)"], inline="always")
def _absolute_difference(a: int | float, b: int | float) -> float:
    """Use exact uint64 subtraction; any absolute int64 difference fits."""
    if isinstance(a, float):
        return abs(a - b)
    return float(np.uint64(max(a, b)) - np.uint64(min(a, b)))


# ``check_array(X)`` (in ``transform``) does not force float64, and this
# file's own unit tests call ``transform`` directly on an int64 array, so
# both dtypes are compiled eagerly.
_RECURRENCE_PLOT_DIM1_SIGNATURES = [
    "float64[:,:,:](float64[:,:], int64, int64)",
    "float64[:,:,:](int64[:,:], int64, int64)",
]


@njit(_RECURRENCE_PLOT_DIM1_SIGNATURES)
def _recurrence_plot_dim1(
    X: npt.NDArray[np.float64], n_samples: int, n_timestamps: int
) -> npt.NDArray[np.float64]:
    """Pairwise absolute differences for ``dimension=1``.

    Writes directly into the ``(n_samples, n_timestamps, n_timestamps)``
    output, unlike ``np.abs(X[:, :, None] - X[:, None, :])`` which
    materializes the broadcast subtraction result before ``np.abs`` makes
    a second same-size copy.
    """
    X_dist = np.empty((n_samples, n_timestamps, n_timestamps))
    for i in prange(n_samples):
        for j in prange(n_timestamps):
            for k in range(n_timestamps):
                X_dist[i, j, k] = _absolute_difference(X[i, j], X[i, k])
    return X_dist


# ``X_traj`` comes from ``_trajectories``, a strided (non-contiguous) view
# built with ``as_strided``, so the layout must stay generic (no ``::1``).
# Same dtype rationale as ``_RECURRENCE_PLOT_DIM1_SIGNATURES`` above.
_RECURRENCE_PLOT_DIMN_SIGNATURES = [
    "float64[:,:,:](float64[:,:,:], int64, int64, int64)",
    "float64[:,:,:](int64[:,:,:], int64, int64, int64)",
]


@njit(_RECURRENCE_PLOT_DIMN_SIGNATURES)
def _recurrence_plot_dimn(
    X_traj: npt.NDArray[np.float64],
    n_samples: int,
    n_trajectories: int,
    dimension: int,
) -> npt.NDArray[np.float64]:
    """Pairwise Euclidean distances between trajectories for ``dimension>1``.

    The original implementation computed
    ``X_traj[:, None, :, :] - X_traj[:, :, None, :]``, a
    ``(n_samples, n_trajectories, n_trajectories, dimension)`` intermediate
    that is ``dimension`` times larger than the
    ``(n_samples, n_trajectories, n_trajectories)`` array it immediately
    reduces to. Accumulating the squared difference over ``dimension``
    directly in the inner loop needs only a scalar accumulator instead.
    """
    X_dist = np.empty((n_samples, n_trajectories, n_trajectories))
    for i in prange(n_samples):
        for j in prange(n_trajectories):
            X_dist[i, j, j] = 0.0
            for k in range(j + 1, n_trajectories):
                total = 0.0
                for d in range(dimension):
                    diff = _absolute_difference(X_traj[i, j, d], X_traj[i, k, d])
                    total += diff * diff
                if total < np.finfo(np.float64).tiny or np.isinf(total):
                    # Squaring can underflow or overflow even for a
                    # representable norm. Only rescale exceptional pairs.
                    distance = 0.0
                    for d in range(dimension):
                        diff = _absolute_difference(X_traj[i, j, d], X_traj[i, k, d])
                        distance = np.hypot(distance, diff)
                else:
                    distance = np.sqrt(total)
                X_dist[i, j, k] = distance
                X_dist[i, k, j] = distance
    return X_dist


def _check_embedding_params(
    dimension: int | float, time_delay: int | float, n_timestamps: int
) -> tuple[int, int]:
    if not isinstance(dimension, (int, np.integer, float, np.floating)):
        raise TypeError("'dimension' must be an integer or a float.")
    if isinstance(dimension, (int, np.integer)):
        if not 1 <= dimension <= n_timestamps:
            raise ValueError(
                "If 'dimension' is an integer, it must be greater "
                "than or equal to 1 and lower than or equal to "
                f"n_timestamps (got {dimension})."
            )
    else:
        if not 0 < dimension <= 1.0:
            raise ValueError(
                "If 'dimension' is a float, it must be greater "
                "than 0 and lower than or equal to 1 "
                f"(got {dimension})."
            )
        dimension = _ceil_size(dimension * n_timestamps)

    if not isinstance(time_delay, (int, np.integer, float, np.floating)):
        raise TypeError("'time_delay' must be an integer or a float.")
    if isinstance(time_delay, (int, np.integer)):
        if not 1 <= time_delay <= n_timestamps:
            raise ValueError(
                "If 'time_delay' is an integer, it must be greater "
                "than or equal to 1 and lower than or equal to "
                f"n_timestamps (got {time_delay})."
            )
    else:
        if not 0 < time_delay <= 1.0:
            raise ValueError(
                "If 'time_delay' is a float, it must be greater "
                "than 0 and lower than or equal to 1 "
                f"(got {time_delay})."
            )
        time_delay = _ceil_size(time_delay * n_timestamps)

    if n_timestamps - (dimension - 1) * time_delay < 1:
        raise ValueError(
            "The number of trajectories must be positive. "
            "Consider trying with smaller values for "
            "'dimension' and 'time_delay'."
        )

    return dimension, time_delay


class RecurrencePlot(BaseEstimator, UnivariateTransformerMixin):
    r"""Recurrence Plot.

    A recurrence plot is an image representing the distances between
    trajectories extracted from the original time series.

    Parameters
    ----------
    dimension : int or float (default = 1)
        Dimension of the trajectory. If float, it represents a
        percentage of the size of each time series and must be greater
        than 0 and lower than or equal to 1.

    time_delay : int or float (default = 1)
        Time gap between two back-to-back points of the trajectory. If
        float, it represents a percentage of the size of each time
        series and must be greater than 0 and lower than or equal to 1.

    threshold : float, 'point', 'distance' or None (default = None)
        Threshold for the minimum distance. If a float or an integer, it
        must be greater than 0. If None, the recurrence plots
        are not binarized. If 'point', the threshold is computed such as
        `percentage` percents of the points are smaller than the threshold.
        If 'distance', the threshold is computed as the `percentage` of the
        maximum distance.

    percentage : int or float (default = 10)
        Percentage of black points if ``threshold='point'`` or percentage of
        maximum distance for threshold if ``threshold='distance'``.
        Ignored if ``threshold`` is a float or None.

    flatten : bool (default = False)
        If True, images are flattened to be one-dimensional.

    Notes
    -----
    Given a time series :math:`(x_1, \ldots, x_n)`, the extracted
    trajectories are

    .. math::

        \vec{x}_i = (x_i, x_{i + \tau}, \ldots, x_{i + (m - 1)\tau}), \quad
        \forall i \in \{1, \ldots, n - (m - 1)\tau \}

    where :math:`m` is the ``dimension`` of the trajectories and :math:`\tau`
    is the ``time_delay``. The recurrence plot, denoted :math:`R`, is the
    pairwise distance between the trajectories

    .. math::

        R_{i, j} = \Theta(\varepsilon - \| \vec{x}_i - \vec{x}_j \|), \quad
        \forall i,j \in \{1, \ldots, n - (m - 1)\tau \}

    where :math:`\Theta` is the Heaviside function and :math:`\varepsilon`
    is the ``threshold``.

    References
    ----------
    .. [1] J.-P Eckmann, S. Oliffson Kamphorst and D Ruelle, "Recurrence
           Plots of Dynamical Systems". Europhysics Letters (1987).

    Examples
    --------
    >>> from pyts.datasets import load_gunpoint
    >>> from pyts.image import RecurrencePlot
    >>> X, _, _, _ = load_gunpoint(return_X_y=True)
    >>> transformer = RecurrencePlot()
    >>> X_new = transformer.transform(X)
    >>> X_new.shape
    (50, 150, 150)

    """

    def __init__(
        self,
        dimension: int | float = 1,
        time_delay: int | float = 1,
        threshold: float | str | None = None,
        percentage: int | float = 10,
        flatten: bool = False,
    ) -> None:
        self.dimension = dimension
        self.time_delay = time_delay
        self.threshold = threshold
        self.percentage = percentage
        self.flatten = flatten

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
        self : object

        """
        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Transform each time series into a recurrence plot.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)

        Returns
        -------
        X_new : array, shape = (n_samples, image_size, image_size)
            Recurrence plots. ``image_size`` is the number of
            trajectories and is equal to
            ``n_timestamps - (dimension - 1) * time_delay``.
            If ``flatten=True``, the shape is
            `(n_samples, image_size * image_size)`.

        """
        _check_bools(flatten=self.flatten)
        X = cast(npt.NDArray[Any], _check_writeable_array(X))
        if X.dtype.kind == 'f' and np.can_cast(X.dtype, np.float64, casting='safe'):
            X = X.astype(np.float64, copy=False)
        elif np.can_cast(X.dtype, np.int64, casting='safe'):
            # Smaller integers are exactly representable in float64; floating
            # arithmetic avoids overflow when squaring their differences.
            if X.dtype.itemsize < np.dtype(np.int64).itemsize:
                X = X.astype(np.float64, copy=False)
            else:
                X = X.astype(np.int64, copy=False)
        else:
            # Remaining numeric dtypes (e.g. uint64, whose range exceeds
            # int64, or extended-precision floats) have no compiled kernel
            # and are not safely castable to either supported dtype, so fall
            # back to float64 rather than failing inside numba.
            X = X.astype(np.float64)
        n_samples, n_timestamps = X.shape
        dimension, time_delay = self._check_params(n_timestamps)

        if dimension == 1:
            X_dist = _recurrence_plot_dim1(X, n_samples, n_timestamps)
        else:
            X_traj = _trajectories(X, dimension, time_delay)
            n_trajectories = n_timestamps - (dimension - 1) * time_delay
            X_dist = _recurrence_plot_dimn(X_traj, n_samples, n_trajectories, dimension)
        if self.threshold is None:
            X_rp = X_dist
        elif self.threshold == 'point':
            image_size = n_timestamps - (dimension - 1) * time_delay
            percents = np.percentile(
                np.reshape(X_dist, (n_samples, image_size * image_size)),
                self.percentage,
                axis=1,
            )
            X_rp = X_dist < percents[:, None, None]
        elif self.threshold == 'distance':
            percents = self.percentage / 100 * np.max(X_dist, axis=(1, 2))
            X_rp = X_dist < percents[:, None, None]
        else:
            X_rp = X_dist < self.threshold

        if self.flatten:
            return X_rp.reshape(n_samples, -1).astype('float64')
        return X_rp.astype('float64')

    def _check_params(self, n_timestamps: int) -> tuple[int, int]:
        dimension, time_delay = _check_embedding_params(
            self.dimension, self.time_delay, n_timestamps
        )

        if (
            self.threshold is not None
            and self.threshold not in ['point', 'distance']
            and not isinstance(self.threshold, (int, np.integer, float, np.floating))
        ):
            raise TypeError(
                "'threshold' must be either None, 'point', "
                "'distance', a float or an integer."
            )
        if (
            isinstance(self.threshold, (int, np.integer, float, np.floating))
            and self.threshold <= 0
        ):
            raise ValueError(
                "If 'threshold' is a float or an integer, it must be greater than 0."
            )

        if not isinstance(self.percentage, (int, np.integer, float, np.floating)):
            raise TypeError("'percentage' must be a float or an integer.")
        if not 0 <= self.percentage <= 100:
            raise ValueError("'percentage' must be between 0 and 100.")

        return dimension, time_delay
