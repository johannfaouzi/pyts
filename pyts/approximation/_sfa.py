"""Code for Symbolic Fourier Approximation."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_array, check_is_fitted

from pyts._base import UnivariateTransformerMixin
from pyts.approximation._dft import DiscreteFourierTransform
from pyts.approximation._mcb import MultipleCoefficientBinning
from pyts.utils._utils import _check_bools


class SymbolicFourierApproximation(BaseEstimator, UnivariateTransformerMixin):
    """Symbolic Fourier Approximation.

    Parameters
    ----------
    n_coefs : None, int or float (default = None)
        The number of Fourier coefficients to keep. If None, all the Fourier
        coeeficients are kept. If an integer, the ``n_coefs`` most significant
        Fourier coefficients are returned if ``anova=True``, otherwise the
        first ``n_coefs`` Fourier coefficients are returned. If a float, it
        represents a percentage of the size of each time series and must be
        between 0 and 1. The number of coefficients will be computed as
        ``ceil(n_coefs * (n_timestamps - 1))`` if ``drop_sum=True`` and
        ``ceil(n_coefs * n_timestamps)`` if ``drop_sum=False``.

    n_bins : int (default = 4)
        The number of bins to produce. The intervals for the bins are
        determined by the minimum and maximum of the input data. It must
        be between 2 and 26.

    strategy : str (default = 'quantile')
        Strategy used to define the widths of the bins:

        - 'uniform': All bins in each sample have identical widths
        - 'quantile': All bins in each sample have the same number of points
        - 'normal': Bin edges are quantiles from a standard normal distribution
        - 'entropy': Bin edges are computed using information gain

    drop_sum : bool (default = False)
        If True, the first Fourier coefficient (i.e. the sum of the time
        series) is dropped. If False, the real part of the first Fourier
        coefficient is kept.

    anova : bool (default = False)
        If True, the Fourier coefficient selection is done via a one-way
        ANOVA test. If False, the first Fourier coefficients are selected.

    norm_mean : bool (default = False)
        If True, center the data before scaling. If ``norm_mean=True`` and
        ``anova=False``, the first Fourier coefficient will be dropped.

    norm_std : bool (default = False)
        If True, scale the data to unit variance.

    alphabet : None, 'ordinal' or array-like, shape = (n_bins,)
        Alphabet to use. If None, the first `n_bins` letters of the Latin
        alphabet are used if `n_bins` is lower than 27, otherwise the alphabet
        will be defined to [chr(i) for i in range(n_bins)]. If 'ordinal',
        integers are used.

    Attributes
    ----------
    bin_edges_ : array, shape = (n_bins - 1,) or (n_timestamps, n_bins - 1)
        Bin edges with shape = (n_bins - 1,) if ``strategy='normal'`` or
        (n_timestamps, n_bins - 1) otherwise.

    support_ : array, shape = (n_coefs,)
        Indices of the kept Fourier coefficients.

    References
    ----------
    .. [1] P. Schäfer, and M. Högqvist, "SFA: A Symbolic Fourier Approximation
           and Index for Similarity Search in High Dimensional Datasets",
           International Conference on Extending Database Technology,
           15, 516-527 (2012).

    Examples
    --------
    >>> from pyts.approximation import SymbolicFourierApproximation
    >>> from pyts.datasets import load_gunpoint
    >>> X, _, _, _ = load_gunpoint(return_X_y=True)
    >>> transformer = SymbolicFourierApproximation(n_coefs=4)
    >>> X_new = transformer.fit_transform(X)
    >>> X_new.shape
    (50, 4)

    """

    def __init__(
        self,
        n_coefs: int | float | None = None,
        n_bins: int = 4,
        strategy: str = 'quantile',
        drop_sum: bool = False,
        anova: bool = False,
        norm_mean: bool = False,
        norm_std: bool = False,
        alphabet: str | npt.ArrayLike | None = None,
    ) -> None:
        self.n_coefs = n_coefs
        self.drop_sum = drop_sum
        self.anova = anova
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.n_bins = n_bins
        self.strategy = strategy
        self.alphabet = alphabet

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike | None = None) -> Self:
        """Select Fourier coefficients and compute bin edges for each feature.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Data to transform.

        y : None or array-like, shape = (n_samples,) (default = None)
            Class labels for each sample. Only used if ``anova=True`` or
            ``strategy='entropy'.``

        """
        _check_bools(
            drop_sum=self.drop_sum,
            anova=self.anova,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        X = cast(npt.NDArray[np.float64], check_array(X, dtype=np.float64))
        self._check_n_coefs(X.shape[1])
        dft = DiscreteFourierTransform(
            n_coefs=self.n_coefs,
            drop_sum=self._drop_sum(),
            anova=self.anova,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        mcb = MultipleCoefficientBinning(
            n_bins=self.n_bins, strategy=self.strategy, alphabet=self.alphabet
        )
        self._pipeline = Pipeline([('dft', dft), ('mcb', mcb)])
        self._pipeline.fit(X, y)  # pyrefly: ignore[bad-argument-type]
        self.support_ = self._pipeline.named_steps['dft'].support_
        self.bin_edges_ = self._pipeline.named_steps['mcb'].bin_edges_
        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[Any]:
        """Transform the provided data.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Data to transform.

        Returns
        -------
        X_new : array, shape = (n_samples, n_coefs)
            Transformed data.

        """
        check_is_fitted(self, ['support_', 'bin_edges_'])
        # pyrefly: ignore[bad-return, bad-argument-type]
        return self._pipeline.transform(X)

    # This overrides UnivariateTransformerMixin.fit_transform with a fully
    # custom implementation (rather than delegating to fit().transform())
    # and, by pre-existing design, does not accept arbitrary **fit_params.
    def fit_transform(  # pyrefly: ignore[bad-override]
        self, X: npt.ArrayLike, y: npt.ArrayLike | None = None
    ) -> npt.NDArray[Any]:
        """Fit then transform the provided data.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Data to transform.

        y : None or array-like, shape = (n_samples,)
            Class labels for each sample. Only used if ``anova=True`` or
            ``strategy='entropy'.``

        Returns
        -------
        X_new : array-like, shape = (n_samples, n_coefs)
            Transformed data.

        """
        _check_bools(
            drop_sum=self.drop_sum,
            anova=self.anova,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        X = cast(npt.NDArray[np.float64], check_array(X, dtype=np.float64))
        self._check_n_coefs(X.shape[1])
        dft = DiscreteFourierTransform(
            n_coefs=self.n_coefs,
            drop_sum=self._drop_sum(),
            anova=self.anova,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        mcb = MultipleCoefficientBinning(
            n_bins=self.n_bins, strategy=self.strategy, alphabet=self.alphabet
        )
        self._pipeline = Pipeline([('dft', dft), ('mcb', mcb)])
        # pyrefly: ignore[bad-argument-type]
        X_sfa = self._pipeline.fit_transform(X, y)
        self.support_ = self._pipeline.named_steps['dft'].support_
        self.bin_edges_ = self._pipeline.named_steps['mcb'].bin_edges_
        return X_sfa

    def _check_n_coefs(self, n_timestamps: int) -> None:
        # Without this check, DiscreteFourierTransform would report that
        # 'drop_sum=True' although it was set implicitly.
        if (
            self._drop_sum()
            and not self.drop_sum
            and isinstance(self.n_coefs, (int, np.integer))
            and not 1 <= self.n_coefs <= n_timestamps - 1
        ):
            raise ValueError(
                "If 'n_coefs' is an integer, it must be greater than or "
                "equal to 1 and lower than or equal to (n_timestamps - 1) "
                "if 'norm_mean=True' and 'anova=False'."
            )

    def _drop_sum(self) -> bool:
        """Whether the first Fourier coefficient is dropped.

        Once each series is centered (``norm_mean=True``), its first Fourier
        coefficient (the sum of the series) is zero up to rounding errors.
        Without the ANOVA selection, which discards constant coefficients,
        it would be binned as is, so it is dropped as documented.
        """
        return bool(self.drop_sum or (self.norm_mean and not self.anova))
