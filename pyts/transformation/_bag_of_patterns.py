"""Code for Bag-of-patterns representation for time series."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Self

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.utils.validation import check_array, check_is_fitted

from pyts._base import UnivariateTransformerMixin
from pyts.bag_of_words import BagOfWords
from pyts.utils._utils import _check_bools, _word_vectorizer_params


class BagOfPatterns(BaseEstimator, UnivariateTransformerMixin):
    """Bag-of-patterns representation for time series.

    This algorithm uses a sliding window to extract subsequences from the
    time series and transforms each subsequence into a word using the
    Piecewise Aggregate Approximation and the Symbolic Aggregate approXimation
    algorithms. Thus it transforms each time series into a bag of words.
    Then it derives the frequencies of each word for each time series.

    Parameters
    ----------
    window_size : int or float (default = 0.5)
        Length of the sliding window. If float, it represents
        a percentage of the size of each time series and must be
        between 0 and 1.

    word_size : int or float (default = 0.5)
        Length of the words. If float, it represents
        a percentage of the length of the sliding window and must be
        between 0. and 1.

    n_bins : int (default = 4)
        Size of the alphabet used to discretize the data. It must be
        between 2 and 26. The alphabet size is independent of the word length
        and may exceed it.

    strategy : 'uniform', 'quantile', 'normal' or 'kmeans' (default = 'normal')
        Strategy used to define the widths of the bins:

        - 'uniform': All bins in each sample have identical widths
        - 'quantile': All bins in each sample have the same number of points
        - 'normal': Bin edges are quantiles from a standard normal distribution
        - 'kmeans': Bin edges are the midpoints between the sorted centers
          of a one-dimensional k-means clustering of each sample

    numerosity_reduction : bool (default = True)
        If True, delete sample-wise all but one occurrence of back to back
        identical occurrences of the same words.

    window_step : int or float (default = 1)
        Step of the sliding window. If float, it represents the percentage of
        the size of each time series and must be between 0 and 1. The step of
        sliding window will be computed as
        ``ceil(window_step * n_timestamps)``.

    norm_mean : bool (default = True)
        If True, center each subseries before scaling.

    norm_std : bool (default = True)
        If True, scale each subseries to unit variance.

    sparse : bool (default = True)
        Return a sparse matrix if True, else return an array.

    overlapping : bool (default = True)
        If True, time points may belong to two bins when decreasing the size
        of the subsequence with the Piecewise Aggregate Approximation
        algorithm. If False, each time point belong to one single bin, but
        the size of the bins may vary.

    alphabet : None or array-like, shape = (n_bins,)
        Alphabet to use. If None, the first `n_bins` letters of the Latin
        alphabet are used.

    Attributes
    ----------
    vocabulary_ : dict
        A mapping of feature indices to terms.

    References
    ----------
    .. [1] J. Lin, R. Khade and Y. Li, "Rotation-invariant similarity in time
           series using bag-of-patterns representation". Journal of Intelligent
           Information Systems, 39 (2), 287-315 (2012).

    Examples
    --------
    >>> import numpy as np
    >>> from pyts.transformation import BagOfPatterns
    >>> X = np.arange(12).reshape(2, 6)
    >>> bop = BagOfPatterns(window_size=4, word_size=4, sparse=False)
    >>> bop.fit_transform(X)
    array(...)
    >>> bop.set_params(numerosity_reduction=False)
    BagOfPatterns(...)
    >>> bop.fit_transform(X)
    array(...)

    """

    def __init__(
        self,
        window_size: int | float = 0.5,
        word_size: int | float = 0.5,
        n_bins: int = 4,
        strategy: str = 'normal',
        numerosity_reduction: bool = True,
        window_step: int | float = 1,
        norm_mean: bool = True,
        norm_std: bool = True,
        sparse: bool = True,
        overlapping: bool = True,
        alphabet: npt.ArrayLike | None = None,
    ) -> None:
        self.window_size = window_size
        self.word_size = word_size
        self.n_bins = n_bins
        self.strategy = strategy
        self.numerosity_reduction = numerosity_reduction
        self.window_step = window_step
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.sparse = sparse
        self.overlapping = overlapping
        self.alphabet = alphabet

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike | None = None) -> Self:
        """Learn the dictionary.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Input data

        y
            Ignored

        Returns
        -------
        self : object

        """
        # Transform each time series into a bag of words
        _check_bools(
            numerosity_reduction=self.numerosity_reduction,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            sparse=self.sparse,
            overlapping=self.overlapping,
        )
        X = check_array(X, dtype=np.float64)
        bow = self._bag_of_words(X.shape[1])
        X_bow = bow.transform(X)

        # Learn the vocabulary
        vectorizer = CountVectorizer(**_word_vectorizer_params())
        vectorizer.fit(X_bow)
        self.vocabulary_ = {value: key for key, value in vectorizer.vocabulary_.items()}
        self._vectorizer = vectorizer
        self._bow = bow
        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.int64] | csr_matrix:
        """Derive word frequencies for each time series.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Data to transform.

        Returns
        -------
        X_new : array, shape = (n_samples, n_words)
            Word frequencies.

        """
        X = check_array(X, dtype=np.float64)
        check_is_fitted(self, ['vocabulary_', '_bow'])

        # Transform each time series into a bag of words
        X_bow = self._bow.transform(X)

        # Derive frequencies for each word in the vocabulary
        X_bop = self._vectorizer.transform(X_bow)
        if not self.sparse:
            # sklearn has no py.typed stubs, so CountVectorizer.transform's
            # return type is inferred from source as the generic `spmatrix`
            # base, which lacks `toarray` statically even though every
            # concrete sparse matrix (what is actually returned) has it.
            return X_bop.toarray()  # pyrefly: ignore[missing-attribute]
        return csr_matrix(X_bop)

    # This overrides UnivariateTransformerMixin.fit_transform with a fully
    # custom implementation (rather than delegating to fit().transform())
    # and, by pre-existing design, does not accept arbitrary **fit_params.
    def fit_transform(  # pyrefly: ignore[bad-override]
        self, X: npt.ArrayLike, y: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.int64] | csr_matrix:
        """Derive word frequencies for each time series.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Data to transform.

        y
            Ignored

        Returns
        -------
        X_new : array, shape = (n_samples, n_words)
            Word frequencies.

        """
        # Transform each time series into a bag of words
        _check_bools(
            numerosity_reduction=self.numerosity_reduction,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            sparse=self.sparse,
            overlapping=self.overlapping,
        )
        X = check_array(X, dtype=np.float64)
        bow = self._bag_of_words(X.shape[1])
        X_bow = bow.transform(X)

        # Derive frequencies of each word
        vectorizer = CountVectorizer(**_word_vectorizer_params())
        X_bop = vectorizer.fit_transform(X_bow)
        self.vocabulary_ = {value: key for key, value in vectorizer.vocabulary_.items()}
        self._vectorizer = vectorizer
        self._bow = bow
        if not self.sparse:
            # Same generic-`spmatrix`-inference issue as in transform()
            # above: CountVectorizer.fit_transform really returns a
            # concrete sparse matrix, which does have `toarray`.
            return X_bop.toarray()  # pyrefly: ignore[missing-attribute]
        return csr_matrix(X_bop)

    def _bag_of_words(self, n_timestamps: int) -> BagOfWords:
        """BagOfWords with the sizes resolved for the training series.

        Float sizes are resolved with the length of the training series, so
        that series of another length given to ``transform`` are cut into
        words of the same size.
        """
        bow = BagOfWords(
            window_size=self.window_size,
            word_size=self.word_size,
            n_bins=self.n_bins,
            strategy=self.strategy,
            numerosity_reduction=self.numerosity_reduction,
            window_step=self.window_step,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            overlapping=self.overlapping,
            alphabet=self.alphabet,
        )
        window_size, word_size, window_step, _ = bow._check_params(n_timestamps)
        return bow.set_params(
            window_size=window_size, word_size=word_size, window_step=window_step
        )
