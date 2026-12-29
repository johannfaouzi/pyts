"""Fuzzy recurrence plots."""

from typing import Self, cast

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator
from sklearn.utils import check_array, check_random_state

from pyts._base import UnivariateTransformerMixin
from pyts.image._recurrence import _check_embedding_params, _trajectories
from pyts.utils._utils import _check_bools


def _update_memberships(
    distances: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Update fuzzy c-means memberships from squared Euclidean distances."""
    zeros = distances == 0
    weights = np.divide(
        distances.min(axis=1, keepdims=True),
        distances,
        out=np.zeros_like(distances),
        where=~zeros,
    )
    exact = zeros.any(axis=1)
    weights[exact] = zeros[exact]
    return weights / weights.sum(axis=1, keepdims=True)


def _fuzzy_memberships(
    X: npt.NDArray[np.float64],
    n_clusters: int,
    max_iter: int,
    tol: float,
    rng: np.random.RandomState,
) -> npt.NDArray[np.float64]:
    """Fit fuzzy c-means with a weighting exponent of two to one series."""
    scale = np.max(np.abs(X))
    if scale > 0:
        X = X / scale
    memberships = rng.uniform(size=(X.shape[0], n_clusters))
    memberships /= memberships.sum(axis=1, keepdims=True)
    centers = np.zeros((n_clusters, X.shape[1]))
    distances = np.empty_like(memberships)
    for _ in range(max_iter):
        weights = memberships**2
        totals = weights.sum(axis=0)[:, None]
        np.divide(weights.T @ X, totals, out=centers, where=totals > 0)
        for j, center in enumerate(centers):
            diff = X - center
            distances[:, j] = np.einsum('ij,ij->i', diff, diff)
        updated = _update_memberships(distances)
        change = np.max(np.abs(updated - memberships))
        memberships = updated
        if change <= tol:
            break
    return memberships


def _fuzzy_recurrence(
    memberships: npt.NDArray[np.float64],
    trajectories: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compose the state-to-cluster fuzzy relation with its transpose."""
    n_trajectories = memberships.shape[0]
    recurrence = np.zeros((n_trajectories, n_trajectories))
    scratch = np.empty_like(recurrence)
    for cluster in memberships.T:
        np.minimum.outer(cluster, cluster, out=scratch)
        np.maximum(recurrence, scratch, out=recurrence)
    _, indices = np.unique(trajectories, axis=0, return_inverse=True)
    indices = indices.reshape(-1)
    recurrence[indices[:, None] == indices[None, :]] = 1.0
    return recurrence


class FuzzyRecurrencePlot(BaseEstimator, UnivariateTransformerMixin):
    r"""Fuzzy Recurrence Plot.

    Recurrence strengths are estimated by fuzzy c-means clustering of
    the trajectories from each time series instead of a distance threshold.

    Parameters
    ----------
    n_clusters : int (default = 2)
        Number of fuzzy clusters. Must be between 2 and the number of
        trajectories, inclusive.

    dimension : int or float (default = 1)
        Dimension of the trajectory. A float in (0, 1] specifies a
        fraction of the time series length.

    time_delay : int or float (default = 1)
        Gap between consecutive points of a trajectory. A float in (0, 1]
        specifies a fraction of the time series length.

    max_iter : int (default = 100)
        Maximum number of fuzzy c-means iterations.

    tol : float (default = 1e-5)
        Stop when the largest absolute membership change is at most
        this value.

    random_state : int, RandomState instance or None (default = None)
        Controls the initialization of cluster memberships. An integer
        gives reproducible results independently for each time series.

    flatten : bool (default = False)
        If True, images are flattened to be one-dimensional.

    Notes
    -----
    Fuzzy c-means with weighting exponent 2 gives the membership matrix
    :math:`U` for the embedded states. Their similarity is the max-min
    composition of the memberships [1]_:

    .. math::

        R_{ij} = \max_k \min(U_{ik}, U_{jk}).

    Identical states have similarity one, including the main diagonal.
    The returned values are similarities in [0, 1], like the binarized
    output of :class:`RecurrencePlot`. To obtain the grayscale intensities
    used in [1]_, display the complement or use a reversed grayscale
    colormap. Each time series is clustered independently.
    Results can depend strongly on the initial memberships, particularly
    with more clusters, even when many iterations are used. Set
    ``random_state`` to an integer for reproducible results.

    References
    ----------
    .. [1] T. D. Pham, "Fuzzy recurrence plots". EPL, 116, 50008 (2016).
           https://doi.org/10.1209/0295-5075/116/50008

    Examples
    --------
    >>> from pyts.image import FuzzyRecurrencePlot
    >>> X = [[0, 1, 0, 1, 0, 1]]
    >>> transformer = FuzzyRecurrencePlot(random_state=0)
    >>> transformer.transform(X).shape
    (1, 6, 6)

    """

    def __init__(
        self,
        n_clusters: int = 2,
        dimension: int | float = 1,
        time_delay: int | float = 1,
        max_iter: int = 100,
        tol: float = 1e-5,
        random_state: int | np.random.RandomState | None = None,
        flatten: bool = False,
    ) -> None:
        self.n_clusters = n_clusters
        self.dimension = dimension
        self.time_delay = time_delay
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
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
        """Transform each time series into a fuzzy recurrence plot.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)

        Returns
        -------
        X_new : array, shape = (n_samples, image_size, image_size)
            Fuzzy recurrence plots. If flatten=True, the shape is
            (n_samples, image_size ** 2). The image size equals
            n_timestamps - (dimension - 1) * time_delay.

        """
        _check_bools(flatten=self.flatten)
        X = cast(npt.NDArray[np.float64], check_array(X, dtype=np.float64))
        n_samples, n_timestamps = X.shape
        dimension, time_delay = _check_embedding_params(
            self.dimension, self.time_delay, n_timestamps
        )
        trajectories = _trajectories(X, dimension, time_delay)
        n_trajectories = trajectories.shape[1]
        self._check_params(n_trajectories)

        X_rp = np.empty((n_samples, n_trajectories, n_trajectories))
        for i, states in enumerate(trajectories):
            rng = check_random_state(self.random_state)
            memberships = _fuzzy_memberships(
                states, self.n_clusters, self.max_iter, self.tol, rng
            )
            X_rp[i] = _fuzzy_recurrence(memberships, states)
        if self.flatten:
            return X_rp.reshape(n_samples, -1)
        return X_rp

    def _check_params(self, n_trajectories: int) -> None:
        if isinstance(self.n_clusters, (bool, np.bool_)) or not isinstance(
            self.n_clusters, (int, np.integer)
        ):
            raise TypeError("'n_clusters' must be an integer.")
        if not 2 <= self.n_clusters <= n_trajectories:
            raise ValueError(
                "'n_clusters' must be between 2 and the number of trajectories."
            )
        if isinstance(self.max_iter, (bool, np.bool_)) or not isinstance(
            self.max_iter, (int, np.integer)
        ):
            raise TypeError("'max_iter' must be an integer.")
        if self.max_iter < 1:
            raise ValueError("'max_iter' must be positive.")
        if isinstance(self.tol, (bool, np.bool_)) or not isinstance(
            self.tol, (int, float, np.integer, np.floating)
        ):
            raise TypeError("'tol' must be a real number.")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("'tol' must be finite and positive.")
