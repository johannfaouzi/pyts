"""Code for Markov Transition Field."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
from numba import njit, prange
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_array

from pyts._base import UnivariateTransformerMixin
from pyts.preprocessing import KBinsDiscretizer
from pyts.utils import segmentation
from pyts.utils._utils import _ceil_size, _check_bools


@njit("float64[:,:,:](int64[:,:], int64, int64, int64)")
def _markov_transition_matrix(
    X_binned: npt.NDArray[np.int64],
    n_samples: int,
    n_timestamps: int,
    n_bins: int,
) -> npt.NDArray[np.float64]:
    X_mtm = np.zeros((n_samples, n_bins, n_bins))
    for i in prange(n_samples):
        for j in prange(n_timestamps - 1):
            X_mtm[i, X_binned[i, j], X_binned[i, j + 1]] += 1
    return X_mtm


def _normalize_markov_transition_matrix(
    X_mtm: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    sum_mtm = X_mtm.sum(axis=2)
    np.place(sum_mtm, sum_mtm == 0, 1)
    X_mtm /= sum_mtm[:, :, None]
    return X_mtm


def markov_transition_matrix(
    X: npt.ArrayLike,
    n_bins: int = 8,
    strategy: str = 'quantile',
    normalize: bool = True,
) -> npt.NDArray[np.float64]:
    """Compute the Markov transition matrix of each time series.

    Parameters
    ----------
    X : array-like, shape = (n_samples, n_timestamps)
        Input data. To process a single time series, pass it as a single row.

    n_bins : int (default = 8)
        Number of bins into which each time series is discretized.

    strategy : 'uniform', 'quantile', 'normal' or 'kmeans' (default = 'quantile')
        Strategy used to define the widths of the bins:

        - 'uniform': All bins in each sample have identical widths
        - 'quantile': All bins in each sample have the same number of points
        - 'normal': Bin edges are quantiles from a standard normal distribution
        - 'kmeans': Bin edges are the midpoints between the sorted centers
          of a one-dimensional k-means clustering of each sample

    normalize : bool (default = True)
        If True, divide each row by the number of transitions from its
        source bin. Rows without outgoing transitions remain zero. If False,
        return the transition counts.

    Returns
    -------
    X_mtm : array, shape = (n_samples, n_bins, n_bins)
        Element ``X_mtm[i, j, k]`` represents the probability (or count)
        of a transition from bin ``j`` to bin ``k`` for time series ``i``.

    Notes
    -----
    Each matrix is computed from successive observations within a single
    time series, never from transitions between different samples.
    With ``strategy='normal'``, all samples use the same bin edges, so
    counts returned with ``normalize=False`` can be summed across samples
    before row normalization to estimate a pooled transition matrix.
    The other strategies compute bin edges separately for each sample.

    Examples
    --------
    >>> from pyts.image import markov_transition_matrix
    >>> X = [[0, 1, 0, 0]]
    >>> markov_transition_matrix(X, n_bins=2, strategy='uniform')
    array([[[0.5, 0.5],
            [1. , 0. ]]])

    """
    _check_bools(normalize=normalize)
    X_binned = KBinsDiscretizer(n_bins=n_bins, strategy=strategy).transform(X)
    n_samples, n_timestamps = X_binned.shape
    X_mtm = _markov_transition_matrix(X_binned, n_samples, n_timestamps, n_bins)
    if normalize:
        return _normalize_markov_transition_matrix(X_mtm)
    return X_mtm


@njit(
    [
        "float64[:,:,:](int64[:,:], float64[:,:,:], int64, int64, int64)",
        # The direct unit tests for this private helper pass a plain
        # integer array for X_mtm (unlike the real caller, which always
        # passes the float64 output of ``_markov_transition_matrix``), so
        # both are compiled eagerly.
        "float64[:,:,:](int64[:,:], int64[:,:,:], int64, int64, int64)",
    ]
)
def _markov_transition_field(
    X_binned: npt.NDArray[np.int64],
    X_mtm: npt.NDArray[np.float64],
    n_samples: int,
    n_timestamps: int,
    n_bins: int,
) -> npt.NDArray[np.float64]:
    X_mtf = np.zeros((n_samples, n_timestamps, n_timestamps))
    for i in prange(n_samples):
        for j in prange(n_timestamps):
            for k in prange(n_timestamps):
                X_mtf[i, j, k] = X_mtm[i, X_binned[i, j], X_binned[i, k]]
    return X_mtf


@njit(
    [
        "float64[:,:,:](float64[:,:,:], int64, int64, int64[:], int64[:])",
        # The direct unit tests for this private helper pass a plain
        # integer array for X_mtf (unlike the real caller, which always
        # passes the float64 output of ``_markov_transition_field``), so
        # both are compiled eagerly.
        "float64[:,:,:](int64[:,:,:], int64, int64, int64[:], int64[:])",
    ]
)
def _aggregated_markov_transition_field(
    X_mtf: npt.NDArray[np.float64],
    n_samples: int,
    image_size: int,
    start: npt.NDArray[np.int64],
    end: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    X_amtf = np.empty((n_samples, image_size, image_size))
    for i in prange(n_samples):
        for j in prange(image_size):
            for k in prange(image_size):
                X_amtf[i, j, k] = np.mean(
                    X_mtf[i, start[j] : end[j], start[k] : end[k]]
                )
    return X_amtf


@njit("float64[:,:,:](int64[:,:], float64[:,:,:], int64, int64, int64[:], int64[:])")
def _aggregated_markov_transition_field_histogram(
    X_binned: npt.NDArray[np.int64],
    X_mtm: npt.NDArray[np.float64],
    n_samples: int,
    image_size: int,
    start: npt.NDArray[np.int64],
    end: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Aggregate windows using their normalized bin histograms."""
    n_bins = X_mtm.shape[1]
    X_amtf = np.empty((n_samples, image_size, image_size))
    for i in prange(n_samples):
        frequencies = np.zeros((image_size, n_bins))
        for j in range(image_size):
            for row in range(start[j], end[j]):
                frequencies[j, X_binned[i, row]] += 1
            frequencies[j] /= end[j] - start[j]

        weighted = np.zeros((image_size, n_bins))
        for j in range(image_size):
            for a in range(n_bins):
                for b in range(n_bins):
                    weighted[j, b] += frequencies[j, a] * X_mtm[i, a, b]

        for j in range(image_size):
            for k in range(image_size):
                total = 0.0
                for b in range(n_bins):
                    total += weighted[j, b] * frequencies[k, b]
                X_amtf[i, j, k] = total
    return X_amtf


class MarkovTransitionField(BaseEstimator, UnivariateTransformerMixin):
    """Markov Transition Field.

    Parameters
    ----------
    image_size : int or float (default = 1.)
        Shape of the output images. If float, it represents a percentage
        of the size of each time series and must be between 0 and 1. Output
        images are square, thus providing the size of one dimension is enough.

    n_bins : int (default = 8)
        Number of bins (also known as the size of the alphabet)

    strategy : 'uniform', 'quantile', 'normal' or 'kmeans' (default = 'quantile')
        Strategy used to define the widths of the bins:

        - 'uniform': All bins in each sample have identical widths
        - 'quantile': All bins in each sample have the same number of points
        - 'normal': Bin edges are quantiles from a standard normal distribution
        - 'kmeans': Bin edges are the midpoints between the sorted centers
          of a one-dimensional k-means clustering of each sample


    overlapping : bool (default = False)
        If False, reducing the image with the blurring kernel
        will be applied on non-overlapping rectangles. If True,
        it will be applied on possibly overlapping squares.

    flatten : bool (default = False)
        If True, images are flattened to be one-dimensional.

    Notes
    -----
    A transition matrix is computed for each input time series in
    ``transform``; no matrix is learned in ``fit``. Bin edges are computed
    separately for each series, except with ``strategy='normal'``, which
    uses fixed standard-normal quantiles. Use
    :func:`pyts.image.markov_transition_matrix` to obtain the matrices
    directly without constructing the fields.

    References
    ----------
    .. [1] Z. Wang and T. Oates, "Encoding Time Series as Images for Visual
           Inspection and Classification Using Tiled Convolutional Neural
           Networks." AAAI Workshop (2015).

    Examples
    --------
    >>> from pyts.datasets import load_gunpoint
    >>> from pyts.image import MarkovTransitionField
    >>> X, _, _, _ = load_gunpoint(return_X_y=True)
    >>> transformer = MarkovTransitionField()
    >>> X_new = transformer.transform(X)
    >>> X_new.shape
    (50, 150, 150)

    """

    def __init__(
        self,
        image_size: int | float = 1.0,
        n_bins: int = 8,
        strategy: str = 'quantile',
        overlapping: bool = False,
        flatten: bool = False,
    ) -> None:
        self.image_size = image_size
        self.n_bins = n_bins
        self.strategy = strategy
        self.overlapping = overlapping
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
        """Transform each time series into a MTF image.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Input data

        Returns
        -------
        X_new : array-like, shape = (n_samples, image_size, image_size)
            Transformed data. If ``flatten=True``, the shape is
            `(n_samples, image_size * image_size)`.

        """
        _check_bools(overlapping=self.overlapping, flatten=self.flatten)
        X = cast(npt.NDArray[Any], check_array(X))
        n_samples, n_timestamps = X.shape
        image_size = self._check_params(n_timestamps)

        discretizer = KBinsDiscretizer(n_bins=self.n_bins, strategy=self.strategy)
        X_binned = discretizer.fit_transform(X)

        X_mtm = _markov_transition_matrix(
            X_binned, n_samples, n_timestamps, self.n_bins
        )
        X_mtm = _normalize_markov_transition_matrix(X_mtm)

        window_size, remainder = divmod(n_timestamps, image_size)
        if remainder == 0:
            # Equivalent to reshaping the full field into
            # (n_samples, image_size, window_size, image_size, window_size)
            # and averaging over axes (2, 4): each aggregated pixel (j, k)
            # is the mean over the non-overlapping window
            # [j * window_size, (j + 1) * window_size) x
            # [k * window_size, (k + 1) * window_size).
            start = np.arange(0, n_timestamps, window_size, dtype='int64')
            end = start + window_size
        else:
            window_size += 1
            start, end, _ = segmentation(
                n_timestamps, window_size, self.overlapping, image_size
            )
        X_amtf = _aggregated_markov_transition_field_histogram(
            X_binned, X_mtm, n_samples, image_size, start, end
        )
        if self.flatten:
            return X_amtf.reshape(n_samples, -1)
        return X_amtf

    def _check_params(self, n_timestamps: int) -> int:
        if not isinstance(self.image_size, (int, np.integer, float, np.floating)):
            raise TypeError("'image_size' must be an integer or a float.")
        if isinstance(self.image_size, (int, np.integer)):
            if self.image_size < 1 or self.image_size > n_timestamps:
                raise ValueError(
                    "If 'image_size' is an integer, it must be greater "
                    "than or equal to 1 and lower than or equal to "
                    f"n_timestamps (got {self.image_size})."
                )
            image_size = self.image_size
        else:
            if self.image_size <= 0.0 or self.image_size > 1.0:
                raise ValueError(
                    "If 'image_size' is a float, it must be greater than 0 "
                    f"and lower than or equal to 1 (got {self.image_size})."
                )
            image_size = _ceil_size(self.image_size * n_timestamps)
        if not isinstance(self.n_bins, (int, np.integer)):
            raise TypeError("'n_bins' must be an integer.")
        if not self.n_bins >= 2:
            raise ValueError("'n_bins' must be greater than or equal to 2.")
        if self.strategy not in ['uniform', 'quantile', 'normal', 'kmeans']:
            raise ValueError(
                "'strategy' must be 'uniform', 'quantile', 'normal' or 'kmeans'."
            )
        return image_size
