"""Fuzzy joint recurrence plots."""

from typing import Self

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator

from pyts._base import MultivariateTransformerMixin
from pyts.image import FuzzyRecurrencePlot
from pyts.multivariate.utils import check_3d_array


class FuzzyJointRecurrencePlot(BaseEstimator, MultivariateTransformerMixin):
    """Fuzzy Joint Recurrence Plot.

    The recurrence strengths of the individual features of each multivariate
    time series are combined by element-wise multiplication [1]_.

    Parameters
    ----------
    n_clusters : int (default = 2)
        Number of clusters used for each feature.

    dimension : int or float (default = 1)
        Dimension of the trajectory. A float in (0, 1] specifies a
        fraction of the time series length.

    time_delay : int or float (default = 1)
        Gap between consecutive points of a trajectory. A float in (0, 1]
        specifies a fraction of the time series length.

    max_iter : int (default = 100)
        Maximum number of fuzzy c-means iterations for each feature.

    tol : float (default = 1e-5)
        Stop when the largest absolute membership change is at most
        this value.

    random_state : int, RandomState instance or None (default = None)
        Controls the initialization of cluster memberships.

    Notes
    -----
    The individual fuzzy recurrence plots can depend strongly on the
    initialization, particularly with more clusters. Set ``random_state``
    to an integer for reproducible results.

    See Also
    --------
    pyts.image.FuzzyRecurrencePlot : Fuzzy recurrence plot for univariate input.

    References
    ----------
    .. [1] T. D. Pham, "Fuzzy cross and fuzzy joint recurrence plots".
           Physica A: Statistical Mechanics and its Applications, 540,
           123026 (2020). https://doi.org/10.1016/j.physa.2019.123026

    Examples
    --------
    >>> from pyts.multivariate.image import FuzzyJointRecurrencePlot
    >>> X = [[[0, 1, 0, 1], [2, 3, 3, 2]]]
    >>> FuzzyJointRecurrencePlot(random_state=0).transform(X).shape
    (1, 4, 4)

    """

    def __init__(
        self,
        n_clusters: int = 2,
        dimension: int | float = 1,
        time_delay: int | float = 1,
        max_iter: int = 100,
        tol: float = 1e-5,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.dimension = dimension
        self.time_delay = time_delay
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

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
        """Transform each time series into a fuzzy joint recurrence plot.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_features, n_timestamps)
            Multivariate time series.

        Returns
        -------
        X_new : array, shape = (n_samples, image_size, image_size)
            Fuzzy joint recurrence plots, with image_size equal to
            n_timestamps - (dimension - 1) * time_delay.

        """
        X = check_3d_array(X)
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")
        frp = FuzzyRecurrencePlot(
            n_clusters=self.n_clusters,
            dimension=self.dimension,
            time_delay=self.time_delay,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
        )
        X_jrp = frp.transform(X[:, 0, :])
        for feature in range(1, X.shape[1]):
            X_jrp *= frp.transform(X[:, feature, :])
        return X_jrp
