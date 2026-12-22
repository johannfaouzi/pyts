"""Code for discretizers."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any, Self, cast
from warnings import warn

import numpy as np
import numpy.typing as npt
from numba import njit, prange
from numba.typed import List
from scipy.stats import norm
from sklearn.base import BaseEstimator

from pyts._base import UnivariateTransformerMixin
from pyts.utils._utils import _check_bools, _check_writeable_array


@njit(
    [
        "float64[:,:](float64[:], float64[:], int64, int64)",
        # The direct unit tests for this private helper exercise it with
        # plain integer arrays (unlike its real caller, which always
        # passes float64 after ``check_array``), so both are compiled
        # eagerly rather than only covering the production call site.
        "float64[:,:](int64[:], int64[:], int64, int64)",
    ]
)
def _uniform_bins(
    sample_min: npt.NDArray[np.float64],
    sample_max: npt.NDArray[np.float64],
    n_samples: int,
    n_bins: int,
) -> npt.NDArray[np.float64]:
    bin_edges = np.empty((n_bins - 1, n_samples))
    for i in prange(n_samples):
        bin_edges[:, i] = np.linspace(sample_min[i], sample_max[i], n_bins + 1)[1:-1]
    return bin_edges


@njit("float64[:,:](float64[:,:], float64[:], int64, int64)")
def _digitize_1d(
    X: npt.NDArray[np.float64],
    bins: npt.NDArray[np.float64],
    n_samples: int,
    n_timestamps: int,
) -> npt.NDArray[np.float64]:
    X_digit = np.empty((n_samples, n_timestamps))
    for i in prange(n_samples):
        X_digit[i] = np.searchsorted(bins, X[i], side='left')
    return X_digit


@njit("float64[:,:](float64[:,:], float64[:,:], int64, int64)")
def _digitize_2d(
    X: npt.NDArray[np.float64],
    bins: npt.NDArray[np.float64],
    n_samples: int,
    n_timestamps: int,
) -> npt.NDArray[np.float64]:
    X_digit = np.empty((n_samples, n_timestamps))
    for i in prange(n_samples):
        X_digit[i] = np.searchsorted(bins[i], X[i], side='left')
    return X_digit


def _digitize(
    X: npt.NDArray[np.float64], bins: npt.NDArray[np.float64]
) -> npt.NDArray[np.int64]:
    n_samples, n_timestamps = X.shape
    if bins.ndim == 1:
        X_binned = _digitize_1d(X, bins, n_samples, n_timestamps)
    else:
        X_binned = _digitize_2d(X, bins, n_samples, n_timestamps)
    return X_binned.astype('int64')


# Deliberately left without an explicit signature: its real caller passes
# a ``numba.typed.List`` of float64 arrays, but its direct unit tests pass
# plain tuples of arrays of varying arity (2- and 3-tuples) and dtypes
# (int64 and float64) to exercise the padding logic conveniently. Each of
# those tuple shapes is a distinct numba type, so eagerly enumerating every
# combination used across both production and tests is impractical here;
# lazy compilation is the correct choice.
@njit
def _reshape_with_nan(
    X: Any, n_samples: int, lengths: npt.NDArray[np.int64], max_length: int
) -> npt.NDArray[np.float64]:
    X_fill = np.full((n_samples, max_length), np.nan)
    for i in prange(n_samples):
        X_fill[i, : lengths[i]] = X[i]
    return X_fill


@njit("float64[:,:](float64[:,:], int64, int64)")
def _kmeans_bins(
    X: npt.NDArray[np.float64], n_samples: int, n_bins: int
) -> npt.NDArray[np.float64]:
    """Bin edges from one-dimensional k-means clustering of each sample.

    Centers are initialized at the centers of uniform bins, as in
    scikit-learn's ``KBinsDiscretizer``, and Lloyd's algorithm is run
    until the labels no longer change, so the result is deterministic
    and invariant to positive rescaling. Edges are the midpoints
    between consecutive sorted centers.
    """
    n_timestamps = X.shape[1]
    bin_edges = np.empty((n_samples, n_bins - 1))
    for i in prange(n_samples):
        sample_min = X[i, 0]
        sample_max = X[i, 0]
        for j in range(1, n_timestamps):
            if X[i, j] < sample_min:
                sample_min = X[i, j]
            if X[i, j] > sample_max:
                sample_max = X[i, j]
        centers = np.empty(n_bins)
        width = (sample_max - sample_min) / n_bins
        for k in range(n_bins):
            centers[k] = sample_min + (k + 0.5) * width
        labels = np.empty(n_timestamps, dtype=np.int64)
        for j in range(n_timestamps):
            labels[j] = -1
        for _ in range(300):
            changed = False
            for j in range(n_timestamps):
                best = 0
                best_distance = np.abs(X[i, j] - centers[0])
                for k in range(1, n_bins):
                    distance = np.abs(X[i, j] - centers[k])
                    if distance < best_distance:
                        best = k
                        best_distance = distance
                if labels[j] != best:
                    labels[j] = best
                    changed = True
            sums = np.zeros(n_bins)
            counts = np.zeros(n_bins, dtype=np.int64)
            for j in range(n_timestamps):
                sums[labels[j]] += X[i, j]
                counts[labels[j]] += 1
            # Relocate empty clusters to the points farthest from their
            # assigned center, as scikit-learn's KMeans does; without
            # this, a uniform-bin center between two modes can stay
            # empty and its bin is never used.
            relocated = False
            chosen = np.empty(n_timestamps, dtype=np.bool_)
            for j in range(n_timestamps):
                chosen[j] = False
            for k in range(n_bins):
                if counts[k] == 0:
                    farthest = -1
                    farthest_distance = 0.0
                    for j in range(n_timestamps):
                        if not chosen[j]:
                            distance = np.abs(X[i, j] - centers[labels[j]])
                            if distance > farthest_distance:
                                farthest = j
                                farthest_distance = distance
                    if farthest >= 0:
                        centers[k] = X[i, farthest]
                        chosen[farthest] = True
                        relocated = True
            if not changed and not relocated:
                break
            for k in range(n_bins):
                if counts[k] > 0:
                    centers[k] = sums[k] / counts[k]
        for k in range(1, n_bins):
            center = centers[k]
            m = k - 1
            while m >= 0 and centers[m] > center:
                centers[m + 1] = centers[m]
                m -= 1
            centers[m + 1] = center
        for k in range(n_bins - 1):
            bin_edges[i, k] = (centers[k] + centers[k + 1]) / 2
    return bin_edges


class KBinsDiscretizer(BaseEstimator, UnivariateTransformerMixin):
    """Bin continuous data into intervals sample-wise.

    Parameters
    ----------
    n_bins : int (default = 5)
        The number of bins to produce. The intervals for the bins are
        determined by the minimum and maximum of the input data. It must
        be greater than or equal to 2.

    strategy : 'uniform', 'quantile', 'normal' or 'kmeans' (default = 'quantile')
        Strategy used to define the widths of the bins:

        - 'uniform': All bins in each sample have identical widths
        - 'quantile': All bins in each sample have the same number of points
        - 'normal': Bin edges are quantiles from a standard normal distribution
        - 'kmeans': Bin edges are the midpoints between the sorted centers
          of a one-dimensional k-means clustering of each sample, as in
          scikit-learn's ``KBinsDiscretizer``. The clustering is
          deterministic: centers are initialized at the centers of
          uniform bins and Lloyd's algorithm is run until the labels
          no longer change.

    raise_warning : bool (default = True)
        If True, a warning is raised when the number of bins is smaller for
        at least one sample. In this case, you should consider decreasing the
        number of bins or removing these samples.

    Examples
    --------
    >>> from pyts.preprocessing import KBinsDiscretizer
    >>> X = [[0, 1, 0, 2, 3, 3, 2, 1],
    ...      [7, 0, 6, 1, 5, 3, 4, 2]]
    >>> discretizer = KBinsDiscretizer(n_bins=2)
    >>> print(discretizer.transform(X))
    [[0 0 0 1 1 1 1 0]
     [1 0 1 0 1 0 1 0]]

    """

    def __init__(
        self,
        n_bins: int = 5,
        strategy: str = 'quantile',
        raise_warning: bool = True,
    ) -> None:
        self.n_bins = n_bins
        self.strategy = strategy
        self.raise_warning = raise_warning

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

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.int64]:
        """Bin the data.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Data to transform.

        Returns
        -------
        X_new : array-like, shape = (n_samples, n_timestamps)
            Binned data.

        """
        _check_bools(raise_warning=self.raise_warning)
        X = cast(
            npt.NDArray[np.float64],
            _check_writeable_array(X, dtype=np.float64),
        )
        n_samples, n_timestamps = X.shape
        self._check_params(n_timestamps)

        bin_edges = self._compute_bins(X, n_samples, self.n_bins, self.strategy)
        X_new = _digitize(X, bin_edges)
        return X_new

    def _check_params(self, n_timestamps: int) -> None:
        if not isinstance(self.n_bins, (int, np.integer)):
            raise TypeError("'n_bins' must be an integer.")
        if not 2 <= self.n_bins:
            raise ValueError(
                f"'n_bins' must be greater than or equal to 2 (got {self.n_bins})."
            )
        if self.strategy not in ['uniform', 'quantile', 'normal', 'kmeans']:
            raise ValueError(
                "'strategy' must be either 'uniform', 'quantile', "
                f"'normal' or 'kmeans' (got {self.strategy})."
            )

    def _compute_bins(
        self,
        X: npt.NDArray[np.float64],
        n_samples: int,
        n_bins: int,
        strategy: str,
    ) -> npt.NDArray[np.float64]:
        if strategy == 'normal':
            bin_edges = norm.ppf(np.linspace(0, 1, self.n_bins + 1)[1:-1])
        elif strategy == 'uniform':
            sample_min, sample_max = np.min(X, axis=1), np.max(X, axis=1)
            bin_edges = _uniform_bins(sample_min, sample_max, n_samples, n_bins).T
        elif strategy == 'kmeans':
            bin_edges = _kmeans_bins(X, n_samples, n_bins)
            # Samples with fewer distinct values than bins can produce
            # duplicate centers and hence duplicate edges; drop them the
            # same way equal quantiles are dropped above.
            mask = np.c_[
                bin_edges[:, :-1] != bin_edges[:, 1:],
                np.full((n_samples, 1), True),
            ]
            if (n_bins > 2) and np.any(~mask):
                samples = np.where(np.any(~mask, axis=1))[0]
                if self.raise_warning:
                    warn(
                        "Some k-means centers are equal. The number of bins "
                        f"will be smaller for sample {samples}. Consider "
                        "decreasing the number of bins or removing these "
                        "samples.",
                        UserWarning,
                        stacklevel=2,
                    )
                lengths = np.sum(mask, axis=1)
                max_length = np.max(lengths)
                bin_edges_ = List()
                for i in range(n_samples):
                    bin_edges_.append(bin_edges[i][mask[i]])
                bin_edges = _reshape_with_nan(
                    bin_edges_, n_samples, lengths, max_length
                )
        else:
            bin_edges = np.percentile(
                X, np.linspace(0, 100, self.n_bins + 1)[1:-1], axis=1
            ).T
            mask = np.c_[
                bin_edges[:, :-1] != bin_edges[:, 1:],
                np.full((n_samples, 1), True),
            ]
            if (self.n_bins > 2) and np.any(~mask):
                samples = np.where(np.any(~mask, axis=1))[0]
                if self.raise_warning:
                    warn(
                        "Some quantiles are equal. The number of bins "
                        f"will be smaller for sample {samples}. Consider "
                        "decreasing the number of bins or removing these "
                        "samples.",
                        UserWarning,
                        stacklevel=2,
                    )
                lengths = np.sum(mask, axis=1)
                max_length = np.max(lengths)

                bin_edges_ = List()
                for i in range(n_samples):
                    bin_edges_.append(bin_edges[i][mask[i]])

                bin_edges = _reshape_with_nan(
                    bin_edges_, n_samples, lengths, max_length
                )
        return bin_edges
