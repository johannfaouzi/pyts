"""Code for Shapelet transform algorithm."""

import warnings
from itertools import chain
from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
from joblib import Parallel, delayed
from numba import njit, prange
from numba import types as nb_types
from numba.typed import List
from numpy.lib.stride_tricks import as_strided
from sklearn.base import BaseEstimator
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.utils.validation import (
    check_is_fitted,
    check_random_state,
)

from pyts._base import UnivariateTransformerMixin
from pyts.utils._utils import (
    _ceil_sizes,
    _check_bools,
    _check_writeable_array,
    _check_writeable_X_y,
    _windowed_view,
)

# ``_extract_all_shapelets`` groups shapelets by window length: 'shapelets'
# is a list of 2D arrays (one per window size), 'lengths' a list of plain
# int lists (repeating the window length once per row), and 'start_idx'/
# 'end_idx' a list of 1D int64 arrays. The real caller always passes a
# float64 time series with int64 window sizes/steps arrays, but the direct
# unit tests exercise this helper with an int64 time series and with
# 'window_sizes'/'window_steps' as plain tuples of arity 1 and 2 (standing
# in for what production always passes as arrays), so those extra variants
# are covered too.
_EXTRACT_ALL_SHAPELETS_LENGTHS_T = nb_types.ListType(nb_types.List(nb_types.int64))
_EXTRACT_ALL_SHAPELETS_IDX_T = nb_types.ListType(nb_types.int64[::1])
_EXTRACT_ALL_SHAPELETS_RET_FLOAT64 = nb_types.Tuple(
    (
        nb_types.ListType(nb_types.float64[:, ::1]),
        _EXTRACT_ALL_SHAPELETS_LENGTHS_T,
        _EXTRACT_ALL_SHAPELETS_IDX_T,
        _EXTRACT_ALL_SHAPELETS_IDX_T,
    )
)
_EXTRACT_ALL_SHAPELETS_RET_INT64 = nb_types.Tuple(
    (
        nb_types.ListType(nb_types.int64[:, ::1]),
        _EXTRACT_ALL_SHAPELETS_LENGTHS_T,
        _EXTRACT_ALL_SHAPELETS_IDX_T,
        _EXTRACT_ALL_SHAPELETS_IDX_T,
    )
)
_EXTRACT_ALL_SHAPELETS_SIGNATURES = [
    _EXTRACT_ALL_SHAPELETS_RET_FLOAT64(
        nb_types.float64[:],
        nb_types.int64[:],
        nb_types.int64[:],
        nb_types.int64,
    ),
    _EXTRACT_ALL_SHAPELETS_RET_INT64(
        nb_types.int64[:],
        nb_types.UniTuple(nb_types.int64, 1),
        nb_types.UniTuple(nb_types.int64, 1),
        nb_types.int64,
    ),
    _EXTRACT_ALL_SHAPELETS_RET_INT64(
        nb_types.int64[:],
        nb_types.UniTuple(nb_types.int64, 2),
        nb_types.UniTuple(nb_types.int64, 2),
        nb_types.int64,
    ),
]


@njit(_EXTRACT_ALL_SHAPELETS_SIGNATURES)
def _extract_all_shapelets(
    x: npt.NDArray[np.float64],
    window_sizes: npt.NDArray[np.int64],
    window_steps: npt.NDArray[np.int64],
    n_timestamps: int,
) -> tuple[
    List[npt.NDArray[np.float64]],
    List[list[int]],
    List[npt.NDArray[np.int64]],
    List[npt.NDArray[np.int64]],
]:
    """Extract all the shapelets from a single time series."""
    shapelets = List()  # shapelets
    lengths = List()  # lengths of shapelets
    start_idx = List()  # start index of shapelets (included)
    end_idx = List()  # end index of shapelets (excluded)

    # Numba's zip() implementation does not support the `strict` keyword.
    for window_size, window_step in zip(window_sizes, window_steps):
        # Derive the new shape and strides
        overlap = window_size - window_step
        shape_new = ((n_timestamps - overlap) // window_step, window_size // 1)
        strides = x.strides[0]
        strides_new = (window_step * strides, strides)

        # Derive strided view of x
        x_strided = as_strided(x, shape=shape_new, strides=strides_new)
        x_strided = np.copy(x_strided)

        # Add shapelets, lengths, start indices and end indices
        shapelets.append(x_strided)
        lengths.append([x_strided.shape[1]] * x_strided.shape[0])
        start_idx.append(np.arange(0, n_timestamps - window_size + 1, window_step))
        end_idx.append(np.arange(window_size, n_timestamps + 1, window_step))

    return shapelets, lengths, start_idx, end_idx


# The real caller always passes a float64 windowed view of the time series
# together with a float64 shapelet, but the direct unit tests also exercise
# this helper with an int64 'X' and/or an int64 'shapelet' (and, through
# '_derive_all_squared_distances_fit''s own test, a float64 'X' paired with
# an int64 'shapelet'), so all four dtype combinations are compiled eagerly.
@njit(
    [
        "float64[:](float64[:,:,:], float64[:])",
        "float64[:](int64[:,:,:], int64[:])",
        "float64[:](int64[:,:,:], float64[:])",
        "float64[:](float64[:,:,:], int64[:])",
    ]
)
def _derive_shapelet_distances(
    X: npt.NDArray[np.float64], shapelet: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Derive the distance between a shapelet and all the time series."""
    n_samples, n_windows, _ = X.shape
    mean = np.empty((n_samples, n_windows))
    for i in prange(n_samples):
        for j in prange(n_windows):
            mean[i, j] = np.mean((X[i, j] - shapelet) ** 2)
    dist = np.empty(n_samples)
    for i in prange(n_samples):
        dist[i] = np.min(mean[i])
    return dist


# 'shapelets' is a list of 2D arrays (one per window length) and 'lengths'
# a list of plain int lists, exactly what '_extract_all_shapelets' returns
# in production. The direct unit test for this helper (through
# '_derive_all_distances') instead passes 1-tuples standing in for those
# lists, with int64 arrays in place of the int lists, so that variant is
# compiled eagerly too. 'window_sizes' is unused in the body but still
# needs a valid type for both call shapes.
_DERIVE_ALL_SQUARED_DISTANCES_FIT_RET = nb_types.List(nb_types.float64[:])
_DERIVE_ALL_SQUARED_DISTANCES_FIT_SIGNATURES = [
    _DERIVE_ALL_SQUARED_DISTANCES_FIT_RET(
        nb_types.float64[:, :],
        nb_types.int64,
        nb_types.int64,
        nb_types.int64[:],
        nb_types.ListType(nb_types.float64[:, ::1]),
        nb_types.ListType(nb_types.List(nb_types.int64)),
    ),
    _DERIVE_ALL_SQUARED_DISTANCES_FIT_RET(
        nb_types.float64[:, :],
        nb_types.int64,
        nb_types.int64,
        nb_types.UniTuple(nb_types.int64, 1),
        nb_types.UniTuple(nb_types.int64[:, :], 1),
        nb_types.UniTuple(nb_types.int64[:], 1),
    ),
]


@njit(_DERIVE_ALL_SQUARED_DISTANCES_FIT_SIGNATURES)
def _derive_all_squared_distances_fit(
    X: npt.NDArray[np.float64],
    n_samples: int,
    n_timestamps: int,
    window_sizes: npt.NDArray[np.int64],
    shapelets: List[npt.NDArray[np.float64]],
    lengths: List[list[int]],
) -> list[npt.NDArray[np.float64]]:
    """Derive the squared distances between all shapelets and time series."""
    distances = []  # save the distances in a list

    for i in prange(len(lengths)):
        window_size = lengths[i][0]
        X_window = _windowed_view(
            X, n_samples, n_timestamps, window_size, window_step=1
        )
        for j in prange(shapelets[i].shape[0]):
            dist = _derive_shapelet_distances(X_window, shapelets[i][j])
            distances.append(dist)

    return distances


# 'shapelets' is a flat list of 1D float64 arrays in production (built by
# 'ShapeletTransform._transform'). The direct unit test for this helper
# (through '_derive_all_distances') instead passes a 2-tuple of int64
# arrays standing in for that list, with 'window_sizes' also passed as a
# plain 2-tuple rather than an array, so those variants are compiled
# eagerly too.
_DERIVE_ALL_SQUARED_DISTANCES_TRANSFORM_RET = nb_types.Tuple(
    (nb_types.List(nb_types.float64[:]), nb_types.List(nb_types.int64[::1]))
)
_DERIVE_ALL_SQUARED_DISTANCES_TRANSFORM_SIGNATURES = [
    _DERIVE_ALL_SQUARED_DISTANCES_TRANSFORM_RET(
        nb_types.float64[:, :],
        nb_types.int64,
        nb_types.int64,
        nb_types.int64[:],
        nb_types.ListType(nb_types.float64[::1]),
        nb_types.int64[:],
    ),
    _DERIVE_ALL_SQUARED_DISTANCES_TRANSFORM_RET(
        nb_types.float64[:, :],
        nb_types.int64,
        nb_types.int64,
        nb_types.UniTuple(nb_types.int64, 2),
        nb_types.UniTuple(nb_types.int64[:], 2),
        nb_types.int64[:],
    ),
]


@njit(_DERIVE_ALL_SQUARED_DISTANCES_TRANSFORM_SIGNATURES)
def _derive_all_squared_distances_transform(
    X: npt.NDArray[np.float64],
    n_samples: int,
    n_timestamps: int,
    window_sizes: npt.NDArray[np.int64],
    shapelets: List[npt.NDArray[np.float64]],
    lengths: npt.NDArray[np.int64],
) -> tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.int64]]]:
    """Derive the squared distances between all shapelets and time series."""
    distances = []  # save the distances in a list
    permutation = []  # save the permutation of the indices

    # Numba's zip() implementation does not support the `strict` keyword.
    for _shapelet, window_size in zip(shapelets, window_sizes):
        X_window = _windowed_view(
            X, n_samples, n_timestamps, window_size, window_step=1
        )
        indices = np.where(lengths == window_size)[0]
        permutation.append(indices)

        for idx in indices:
            dist = _derive_shapelet_distances(X_window, shapelets[idx])
            distances.append(dist)

    return distances, permutation


def _derive_all_distances(
    X: npt.NDArray[np.float64],
    window_sizes: npt.NDArray[np.int64],
    shapelets: List[npt.NDArray[np.float64]],
    lengths: List[list[int]] | npt.NDArray[np.int64],
    fit: bool,
) -> npt.NDArray[np.float64]:
    """Derive the distances between all the shapelets and the time series."""
    n_samples, n_timestamps = X.shape
    if fit:
        distances = _derive_all_squared_distances_fit(
            X, n_samples, n_timestamps, window_sizes, shapelets, lengths
        )
        return np.sqrt(np.asarray(distances)).T
    else:
        distances, permutation = _derive_all_squared_distances_transform(
            X, n_samples, n_timestamps, window_sizes, shapelets, lengths
        )
        # Compute the inverse permutation of the indices
        permutation = np.concatenate(permutation)
        inverse_perm = np.arange(permutation.size)[np.argsort(permutation)]

        return np.sqrt(np.asarray(distances))[inverse_perm].T


# The real caller always passes float64 scores (from mutual_info_classif or
# f_classif), but the direct unit tests pass an int64 'scores' array, so
# both are compiled eagerly.
@njit(
    [
        "int64[:](float64[:], int64[:], int64[:])",
        "int64[:](int64[:], int64[:], int64[:])",
    ]
)
def _remove_similar_shapelets(
    scores: npt.NDArray[np.float64],
    start_idx: npt.NDArray[np.int64],
    end_idx: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Remove self-similar shapelets."""

    kept_idx = []
    remaining_idx = np.full(scores.size, True)

    # Sort the indices by scores
    argsorted_scores = np.argsort(scores)
    sorted_start_idx = start_idx[argsorted_scores]
    sorted_end_idx = end_idx[argsorted_scores]

    # While there are non-similar shapelets remaining
    while np.any(remaining_idx):
        idx = argsorted_scores[remaining_idx][-1]  # Find the best shapelet
        kept_idx.append(idx)

        start, end = start_idx[idx], end_idx[idx]  # Find start and end indices

        # Find non-similar shapelets
        remaining_idx = np.logical_and(
            np.logical_or(sorted_start_idx >= end, sorted_end_idx <= start),
            remaining_idx,
        )

    return np.array(kept_idx)


class ShapeletTransform(BaseEstimator, UnivariateTransformerMixin):
    """Shapelet Transform Algorithm.

    The Shapelet Transform algorithm extracts the most discriminative
    shapelets from a data set of time series. A shapelet is defined as
    a subset of consecutive points from a time series. Two criteria are
    made available: mutual information and F-scores.

    Parameters
    ----------
    n_shapelets : int or 'auto' (default = 'auto')
        The number of shapelets to keep. If 'auto', `n_timestamps // 2`
        shapelets are considered, where `n_timestamps` is the number of
        time points in the dataset. Note that there might be a smaller
        number of shapelets if fewer than ``n_shapelets`` shapelets have been
        extracted during the search.

    criterion : 'mutual_info' or 'anova' (default = 'mutual_info')
        Criterion to perform the selection of the shapelets.
        'mutual_info' uses the mutual information, while 'anova' use
        the ANOVA F-value.

    window_sizes : array-like or 'auto '(default = 'auto')
        Size of the sliding windows. If 'auto', the range for the
        window sizes is determined automatically.
        Otherwise, all the elements must be either integers or floats.
        In the latter case, each element represents the percentage
        of the size of each time series and must be between 0 and 1; the size
        of the sliding windows will be computed as
        ``np.ceil(window_sizes * n_timestamps)``.

    window_steps : None or array-like (default = None)
        Step of the sliding windows. If None, each ``window_step`` is equal
        to 1. Otherwise, all the elements must be either integers or floats.
        In the latter case, each element represents the percentage of the size
        of each time series and must be between 0 and 1; the step of the
        sliding windows will be computed as
        ``np.ceil(window_steps * n_timestamps)``.
        Must be None if ``window_sizes='auto'``.

    remove_similar : bool (default = True)
        If True, self-similar shapelets are removed, keeping only
        the non-self-similar shapelets with the highest scores. Two
        shapelets are considered to be self-similar if they are
        taken from the the same time series and have at least one
        overlapping index.

    sort : bool (default = False)
        If True, shapelets are sorted in descending order according to
        their associated scores. If False, the order is undefined.

    verbose : int (default = 0)
        Verbosity level when fitting: if non zero, progress messages are
        printed. Above 50, the output is sent to stdout.
        The frequency of the messages increases with the verbosity level.

    random_state : int, RandomState instance or None (default = None)
        If int, random_state is the seed used by the random number generator;
        If RandomState instance, random_state is the random number generator;
        If None, the random number generator is the RandomState instance used
        by ``np.random``. Only used if ``window_sizes='auto'`` in order to
        subsample the dataset to find the best range or if
        ``criterion=='mutual_info'`` to add small noise to the data.

    n_jobs : None or int (default = None)
        The number of jobs to run in parallel for ``fit``.
        If -1, then the number of jobs is set to the number of cores.

    Attributes
    ----------
    shapelets_ : array, shape = (n_shapelets,)
        The array with the selected shapelets.

    indices_ : array, shape = (n_shapelets, 3)
        The indices for the corresponding shapelets in the training set.
        The first column consists of the indices of the samples.
        The second column consists of the starting indices (included)
        of the shapelets. The third column consists of the ending indices
        (excluded) of the shapelets.

    scores_ : array, shape = (n_shapelets,)
        The scores associated to the shapelets. The higher, the more
        discriminant.
        If ``criterion='mutual_info'``, mutual information scores are reported.
        If ``criterion='anova'``, F-scores are reported.

    window_range_ : None or tuple
        Range of the window sizes if ``window_sizes='auto'``. None otherwise.

    References
    ----------
    .. [1] J. Lines, L. M. Davis, J. Hills and A. Bagnall, "A Shapelet
           Transform for Time Series Classification". Data Mining and Knowledge
           Discovery, 289-297 (2012).

    Examples
    --------
    >>> from pyts.transformation import ShapeletTransform
    >>> X = [[0, 2, 3, 4, 3, 2, 1],
    ...      [0, 1, 3, 4, 3, 4, 5],
    ...      [2, 1, 0, 2, 1, 5, 4],
    ...      [1, 2, 2, 1, 0, 3, 5]]
    >>> y = [0, 0, 1, 1]
    >>> st = ShapeletTransform(n_shapelets=2, window_sizes=[3])
    >>> st.fit(X, y)
    ShapeletTransform(...)
    >>> len(st.shapelets_)
    2
    >>> st.indices_.shape
    (2, 3)

    """

    def __init__(
        self,
        n_shapelets: int | str = 'auto',
        criterion: str = 'mutual_info',
        window_sizes: npt.ArrayLike | str = 'auto',
        window_steps: npt.ArrayLike | None = None,
        remove_similar: bool = True,
        sort: bool = False,
        verbose: int = 0,
        random_state: int | np.random.RandomState | None = None,
        n_jobs: int | None = None,
    ) -> None:
        self.n_shapelets = n_shapelets
        self.criterion = criterion
        self.window_sizes = window_sizes
        self.window_steps = window_steps
        self.remove_similar = remove_similar
        self.sort = sort
        self.verbose = verbose
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        """Fit the model according to the given training data.

        It finds the ``n_shapelets`` best shapelets in the training set.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Univariate time series.

        y : array-like, shape = (n_samples,)
            Class labels for each data sample.

        Returns
        -------
        self : object

        """
        _check_bools(remove_similar=self.remove_similar, sort=self.sort)
        X, y = _check_writeable_X_y(X, y, dtype=np.float64)
        (n_shapelets, window_sizes, window_steps, n_jobs, rng) = self._check_params(
            X, y
        )

        _X_new, scores, shapelets, indices = self._fit(
            X,
            y,
            n_shapelets,
            window_sizes,
            window_steps,
            self.remove_similar,
            n_jobs,
            rng,
        )

        if self.sort:
            idx_sorted = np.argsort(scores)[::-1]
            self.scores_ = scores[idx_sorted]
            self.shapelets_ = shapelets[idx_sorted]
            self.indices_ = indices[idx_sorted]
        else:
            self.scores_ = scores
            self.shapelets_ = shapelets
            self.indices_ = indices

        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Transform the provided data.

        It computes the distances between the selected shapelets
        and the samples.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Univariate time series.

        Returns
        -------
        X_new : array, shape = (n_samples, n_shapelets)
            Distances between the selected shapelets and the samples.

        """
        check_is_fitted(self, ['shapelets_', 'indices_', 'scores_'])
        X = cast(
            npt.NDArray[np.float64],
            _check_writeable_array(X, dtype=np.float64),
        )
        return self._transform(X)

    # This overrides UnivariateTransformerMixin.fit_transform with a fully
    # custom implementation (rather than delegating to fit().transform())
    # and, by pre-existing design, requires `y` and does not accept
    # arbitrary **fit_params.
    def fit_transform(  # pyrefly: ignore[bad-override]
        self, X: npt.ArrayLike, y: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        """Fit the model than transform the given training data.

        It finds the ``n_shapelets`` best shapelets in the training set
        and computes the distances between them and the training set.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Univariate time series.

        y : array-like, shape = (n_samples,)
            Class labels for each data sample.

        Returns
        -------
        X_new : array, shape = (n_samples, n_shapelets)
            Distances between the selected shapelets and the samples.

        """
        _check_bools(remove_similar=self.remove_similar, sort=self.sort)
        X, y = _check_writeable_X_y(X, y, dtype=np.float64)
        (n_shapelets, window_sizes, window_steps, n_jobs, rng) = self._check_params(
            X, y
        )

        X_new, scores, shapelets, indices = self._fit(
            X,
            y,
            n_shapelets,
            window_sizes,
            window_steps,
            self.remove_similar,
            n_jobs,
            rng,
        )

        if self.sort:
            idx_sorted = np.argsort(scores)[::-1]
            self.scores_ = scores[idx_sorted]
            self.shapelets_ = shapelets[idx_sorted]
            self.indices_ = indices[idx_sorted]
            X_new = X_new[:, idx_sorted]
        else:
            self.scores_ = scores
            self.shapelets_ = shapelets
            self.indices_ = indices
        return X_new

    def _check_params(
        self, X: npt.NDArray[np.float64], y: npt.NDArray[Any]
    ) -> tuple[
        int,
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        int,
        np.random.RandomState,
    ]:
        n_timestamps = X.shape[1]

        # Checking for 'n_shapelets'
        if not (
            self.n_shapelets == 'auto'
            or isinstance(self.n_shapelets, (int, np.integer))
        ):
            raise TypeError("'n_shapelets' must be 'auto' or an integer.")
        if isinstance(self.n_shapelets, (int, np.integer)) and not self.n_shapelets > 0:
            raise ValueError(
                "If 'n_shapelets' is an integer, it must be a "
                f"positive integer (got {self.n_shapelets})."
            )

        # Checking for 'criterion'
        if self.criterion not in ('mutual_info', 'anova'):
            raise ValueError(
                "'criterion' must be either 'mutual_info' or "
                f"'anova' (got {self.criterion})."
            )

        # Checking for 'window_sizes' (type only; values are validated and
        # converted below, once 'window_sizes_array' is known to be True)
        window_sizes_auto = (
            isinstance(self.window_sizes, str) and self.window_sizes == 'auto'
        )
        window_sizes_array = isinstance(self.window_sizes, (list, tuple, np.ndarray))
        if not (window_sizes_auto or window_sizes_array):
            raise TypeError(
                "'window_sizes' must be 'auto', a list, a tuple or a numpy.ndarray."
            )

        # Checking for 'window_steps' (type only; values are validated and
        # converted below, once 'window_sizes' has its final value)
        if not (
            (self.window_steps is None)
            or isinstance(self.window_steps, (list, tuple, np.ndarray))
        ):
            raise TypeError("'window_steps' must be None or array-like.")
        if self.window_steps is not None and window_sizes_auto:
            raise ValueError("'window_steps' must be None if window_sizes='auto'.")

        # Checking for 'verbose'
        if not (isinstance(self.verbose, (int, np.integer)) and self.verbose >= 0):
            raise ValueError(
                f"'verbose' must be a positive integer (got {self.verbose})."
            )

        # Checking for 'n_jobs'
        if not (self.n_jobs is None or isinstance(self.n_jobs, int)):
            raise TypeError("'n_jobs' must be None or an integer.")

        # Derive 'n_jobs' and 'random_state'
        n_jobs = 1 if self.n_jobs is None else self.n_jobs
        rng = check_random_state(self.random_state)

        # Derive 'n_shapelets'
        if self.n_shapelets == 'auto':
            n_shapelets = X.shape[1] // 2
        else:
            n_shapelets = self.n_shapelets

        # Derive 'window_sizes' and 'window_range_'. Exactly one of
        # 'window_sizes_array'/'window_sizes_auto' is True here (the type
        # check above already ruled out every other case).
        if window_sizes_array:
            window_sizes = np.array(self.window_sizes)
            if window_sizes.ndim != 1:
                raise ValueError("'window_sizes' must be one-dimensional.")
            if not issubclass(window_sizes.dtype.type, (np.integer, np.floating)):
                raise ValueError(
                    "The elements of 'window_sizes' must be integers or floats."
                )
            if issubclass(window_sizes.dtype.type, np.floating):
                if not (np.min(window_sizes) > 0 and np.max(window_sizes) <= 1):
                    raise ValueError(
                        "If the elements of 'window_sizes' are floats, they "
                        "all must be greater than 0 and lower than or equal "
                        "to 1."
                    )
                window_sizes = _ceil_sizes(window_sizes * n_timestamps)
            else:
                if not (
                    np.min(window_sizes) > 0 and np.max(window_sizes) <= n_timestamps
                ):
                    raise ValueError(
                        "If the elements of 'window_sizes' are integers, they "
                        "all must be greater than 0 and lower than or equal "
                        "to n_timestamps."
                    )
            self.window_range_ = None
        else:
            window_sizes = self._auto_length_computation(X, y, rng, n_jobs)
            self.window_range_ = (window_sizes[0], window_sizes[-1])

        # Derive 'window_steps'
        if self.window_steps is None:
            window_steps = np.ones_like(window_sizes)
        else:
            window_steps = np.array(self.window_steps)
            if window_steps.ndim != 1:
                raise ValueError("'window_steps' must be one-dimensional.")
            if window_steps.size != window_sizes.size:
                raise ValueError(
                    "If 'window_steps' is not None, it must have "
                    "the same size as 'window_sizes'."
                )
            if not issubclass(window_steps.dtype.type, (np.integer, np.floating)):
                raise ValueError(
                    "If 'window_steps' is not None, the elements of "
                    "'window_steps' must be integers or floats."
                )
            if issubclass(window_steps.dtype.type, np.floating):
                if not (np.min(window_steps) > 0 and np.max(window_steps) <= 1):
                    raise ValueError(
                        "If the elements of 'window_steps' are floats, they "
                        "all must be greater than 0 and lower than or equal "
                        "to 1."
                    )
                window_steps = _ceil_sizes(window_steps * n_timestamps)
            else:
                if not (
                    (np.min(window_steps) > 0)
                    and (np.max(window_steps) <= n_timestamps)
                ):
                    raise ValueError(
                        "If the elements of 'window_steps' are integers, they "
                        "all must be greater than 0 and lower than or equal "
                        "to n_timestamps."
                    )

        # ``_extract_all_shapelets`` is only compiled for int64 window sizes
        # and steps. Integer inputs keep their original dtype above (e.g.
        # an int32 array, or a plain list on platforms whose default integer
        # is 32-bit), so they are converted here.
        window_sizes = window_sizes.astype(np.int64, copy=False)
        window_steps = window_steps.astype(np.int64, copy=False)
        return n_shapelets, window_sizes, window_steps, n_jobs, rng

    def _fit_one_time_series(
        self,
        x: npt.NDArray[np.float64],
        X: npt.NDArray[np.float64],
        y: npt.NDArray[Any],
        n_timestamps: int,
        n_shapelets: int,
        window_sizes: npt.NDArray[np.int64],
        window_steps: npt.NDArray[np.int64],
        remove_similar: bool,
        i: int,
        seed: int | None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.object_],
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
    ]:
        """Fit one time series."""
        # Extract all shapelets
        shapelets, lengths, start_idx, end_idx = _extract_all_shapelets(
            x, window_sizes, window_steps, n_timestamps
        )

        # Derive distances between shapelets and time series
        X_dist = _derive_all_distances(X, window_sizes, shapelets, lengths, fit=True)

        if self.criterion == 'mutual_info':
            scores = mutual_info_classif(
                X_dist, y, discrete_features=False, random_state=seed
            )
        else:
            # A shapelet whose distance is the same for every sample gets an
            # undefined (NaN) F-score, which the selection below would sort
            # above every real score. Such a shapelet carries no information
            # about the classes, so it is given the lowest possible score.
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', 'Features .* are constant')
                warnings.filterwarnings('ignore', 'invalid value', RuntimeWarning)
                scores, _ = f_classif(X_dist, y)
            scores = np.nan_to_num(scores, nan=0.0)

        # Flatten the list of 2D arrays into an array of 1D arrays
        shapelets = [list(shapelet) for shapelet in shapelets]
        shapelets = np.asarray(list(chain.from_iterable(shapelets)), dtype='object')

        # Concatenate the list/tuple of 1D arrays into one 1D array
        start_idx = np.concatenate(start_idx)
        end_idx = np.concatenate(end_idx)

        # Remove similar shapelets
        if remove_similar:
            idx = _remove_similar_shapelets(scores.copy(), start_idx, end_idx)
            scores = scores[idx]
            shapelets = shapelets[idx]
            start_idx = start_idx[idx]
            end_idx = end_idx[idx]
            X_dist = X_dist[:, idx]

        # Keep at most 'n_shapelets'
        if scores.size > n_shapelets - 1:
            idx = np.argpartition(scores, scores.size - n_shapelets)[-n_shapelets:]
            scores = scores[idx]
            shapelets = shapelets[idx]
            start_idx = start_idx[idx]
            end_idx = end_idx[idx]
            X_dist = X_dist[:, idx]

        time_series_idx = np.full(scores.size, i)
        return X_dist, scores, shapelets, start_idx, end_idx, time_series_idx

    def _fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[Any],
        n_shapelets: int,
        window_sizes: npt.NDArray[np.int64],
        window_steps: npt.NDArray[np.int64],
        remove_similar: bool,
        n_jobs: int,
        rng: np.random.RandomState,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64] | npt.NDArray[np.object_],
        npt.NDArray[np.int64],
    ]:
        """Fit all the time series"""
        n_samples, n_timestamps = X.shape

        # Each time series has its own seed, drawn before the parallel loop:
        # workers given ``rng`` itself would use copies of it, so the results
        # would depend on ``n_jobs``. ANOVA is deterministic.
        seeds: list[int | None]
        if self.criterion == 'mutual_info':
            seeds = rng.randint(np.iinfo(np.int32).max, size=n_samples).tolist()
        else:
            seeds = [None] * n_samples

        # joblib memory-maps large arrays as read-only for the workers by default,
        # and the compiled functions need writeable arrays (copy-on-write here).
        res = Parallel(n_jobs=n_jobs, verbose=self.verbose, mmap_mode='c')(
            delayed(self._fit_one_time_series)(
                X[i],
                X,
                y,
                n_timestamps,
                n_shapelets,
                window_sizes,
                window_steps,
                remove_similar,
                i,
                seeds[i],
            )
            for i in range(n_samples)
        )

        (X_dist, scores, shapelets, start_idx, end_idx, time_series_idx) = zip(
            *res, strict=False
        )

        # Concatenate the results
        X_dist = np.hstack(X_dist)
        scores = np.concatenate(scores)
        shapelets = np.concatenate(shapelets)
        if shapelets.ndim > 1:
            shapelets = shapelets.astype('float64')
        start_idx = np.concatenate(start_idx)
        end_idx = np.concatenate(end_idx)
        time_series_idx = np.concatenate(time_series_idx)

        # Keep at most 'n_shapelets'
        if scores.size > n_shapelets - 1:
            idx = np.argpartition(scores, scores.size - n_shapelets)[-n_shapelets:]
            X_dist = X_dist[:, idx]
            scores = scores[idx]
            shapelets = shapelets[idx]
            start_idx = start_idx[idx]
            end_idx = end_idx[idx]
            time_series_idx = time_series_idx[idx]

        # Derive the 'indices' attributes
        indices = np.empty((scores.size, 3), dtype='int64')
        indices[:, 0] = time_series_idx
        indices[:, 1] = start_idx
        indices[:, 2] = end_idx

        return X_dist, scores, shapelets, indices

    def _transform(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        lengths = self.indices_[:, 2] - self.indices_[:, 1]
        window_sizes = np.unique(lengths)
        n_timestamps, max_length = X.shape[1], window_sizes[-1]
        if n_timestamps < max_length:
            raise ValueError(
                "The time series must have at least as many timestamps as the "
                f"longest shapelet ({n_timestamps} < {max_length})."
            )

        # Convert the array of arrays of shapelets to a numba.typed.List object
        shapelets_list = List()
        for x in self.shapelets_:
            shapelets_list.append(x.astype('float64'))

        X_new = _derive_all_distances(
            X, window_sizes, shapelets_list, lengths, fit=False
        )
        return X_new

    def _auto_length_computation(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[Any],
        rng: np.random.RandomState,
        n_jobs: int,
    ) -> npt.NDArray[np.int64]:
        """Derive the window sizes automatically."""
        n_samples, n_timestamps = X.shape
        window_sizes = np.arange(1, n_timestamps + 1)
        window_steps = np.ones_like(window_sizes)

        if n_samples > 10:
            shapelet_lengths = []
            for _i in range(10):
                idx = rng.choice(n_samples, size=10, replace=False)
                X_small, y_small = X[idx], y[idx]
                _, _, shapelets, _ = self._fit(
                    X_small,
                    y_small,
                    10,
                    window_sizes,
                    window_steps,
                    self.remove_similar,
                    n_jobs,
                    rng,
                )
                shapelet_lengths.extend([len(shapelet) for shapelet in shapelets])

            window_range = np.percentile(
                shapelet_lengths, [25, 75], method='lower'
            ).astype('int64')
            window_sizes = np.arange(window_range[0], window_range[1] + 1)

        else:
            _, _, shapelets, _ = self._fit(
                X,
                y,
                100,
                window_sizes,
                window_steps,
                self.remove_similar,
                n_jobs,
                rng,
            )
            shapelet_lengths = [len(shapelet) for shapelet in shapelets]
            window_range = np.percentile(
                shapelet_lengths, [25, 75], method='lower'
            ).astype('int64')
            window_sizes = np.arange(window_range[0], window_range[1] + 1)

        return window_sizes
