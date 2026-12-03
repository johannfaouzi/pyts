"""Code for Bag-of-SFA Symbols in Vector Space."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any, Literal, Self, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from pyts._base import UnivariateClassifierMixin
from pyts.approximation import SymbolicFourierApproximation
from pyts.classification._vector_space import (
    _class_term_frequencies,
    _cosine_similarity,
    _deprecated_tfidf_params,
)
from pyts.utils._utils import (
    _ceil_size,
    _check_bools,
    _windowed_view,
    _word_vectorizer_params,
)


def _log_frequencies(frequencies: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Logarithmic term frequencies, 1 + log10(f) if f > 0 and 0 otherwise."""
    positive = frequencies > 0
    log_frequencies = np.zeros_like(frequencies)
    log_frequencies[positive] = 1 + np.log10(frequencies[positive])
    return log_frequencies


class BOSSVS(UnivariateClassifierMixin, BaseEstimator):
    r"""Bag-of-SFA Symbols in Vector Space.

    Each time series is transformed into an histogram using the
    Bag-of-SFA Symbols (BOSS) algorithm. Then, for each class, the histograms
    are added up and a tf-idf vector is computed. The predicted class for
    a new sample is the class giving the highest cosine similarity between
    its tf vector and the tf-idf vectors of each class.

    Parameters
    ----------
    word_size : int (default = 4)
        Size of each word.

    n_bins : int (default = 4)
        The number of bins to produce. It must be between 2 and 26.

    window_size : int or float (default = 10)
        Size of the sliding window. If float, it represents the percentage of
        the size of each time series and must be between 0 and 1. The window
        size will be computed as ``ceil(window_size * n_timestamps)``.

    window_step : int or float (default = 1)
        Step of the sliding window. If float, it represents the percentage of
        the size of each time series and must be between 0 and 1. The window
        size will be computed as ``ceil(window_step * n_timestamps)``.

    anova : bool (default = False)
        If True, the Fourier coefficient selection is done via a one-way
        ANOVA test. If False, the first Fourier coefficients are selected.

    drop_sum : bool (default = False)
        If True, the first Fourier coefficient (i.e. the sum of the subseries)
        is dropped. Otherwise, it is kept.

    norm_mean : bool (default = False)
        If True, center each subseries before scaling. The first Fourier
        coefficient of a centered subseries is zero, so it is not used in the
        words.

    norm_std : bool (default = False)
        If True, scale each subseries to unit variance.

    strategy : str (default = 'quantile')
        Strategy used to define the widths of the bins:

        - 'uniform': All bins in each sample have identical widths
        - 'quantile': All bins in each sample have the same number of points
        - 'normal': Bin edges are quantiles from a standard normal distribution
        - 'entropy': Bin edges are computed using information gain

    alphabet : None or array-like, shape = (n_bins,)
        Alphabet to use. If None, the first `n_bins` letters of the Latin
        alphabet are used.

    numerosity_reduction : bool (default = True)
        If True, delete sample-wise all but one occurrence of back to back
        identical occurrences of the same words.

    use_idf : bool
        Enable inverse-document-frequency reweighting.

        .. deprecated:: 0.15
            ``use_idf``, ``smooth_idf`` and ``sublinear_tf`` are deprecated
            and will be removed in 0.16. Setting one of them keeps the tf-idf
            weights of scikit-learn's ``TfidfVectorizer`` used up to 0.14
            (with ``use_idf=True``, ``smooth_idf=False`` and
            ``sublinear_tf=True`` by default) instead of the weights of the
            original paper (see Notes).

    smooth_idf : bool
        Smooth idf weights by adding one to document frequencies, as if an
        extra document was seen containing every term in the collection
        exactly once. Prevents zero divisions.

        .. deprecated:: 0.15
            See ``use_idf``.

    sublinear_tf : bool
        Apply sublinear tf scaling, i.e. replace tf with 1 + log(tf).

        .. deprecated:: 0.15
            See ``use_idf``.

    Attributes
    ----------
    classes_ : array, shape = (n_classes,)
        An array of class labels known to the classifier.

    idf_ : array, shape = (n_words,) , or None
        The inverse document frequency of each word. None if ``use_idf=False``
        (deprecated).

    tfidf_ : array, shape = (n_classes, n_words)
        Term-document matrix.

    vocabulary_ : dict
        A mapping of feature indices to terms.

    Notes
    -----
    The weight of a word :math:`t` for a class :math:`c` is [1]_

    .. math::

        w_{t,c} = \left(1 + \log_{10}(f_{t,c})\right)
        \log_{10}\left(1 + \frac{N}{n_t}\right)

    if :math:`f_{t,c} > 0`, and zero otherwise, where :math:`f_{t,c}` is the
    number of occurrences of :math:`t` in the bags of words of the time
    series of :math:`c`, :math:`N` is the number of classes and :math:`n_t`
    is the number of classes whose time series contain :math:`t`. A time
    series is represented by the term frequencies
    :math:`1 + \log_{10}(f_t)` of its words, and the norm of this vector
    includes the words absent from the training set.

    The base of the logarithm is not given in [1]_: base 10 is used, as in
    the author's implementation. That implementation differs from [1]_ in
    three ways: it divides the term frequency by the inverse document
    frequency, it sets the weight of the words present in every class to
    zero, and it represents a time series by the numbers of occurrences of
    its words.

    References
    ----------
    .. [1] P. Schäfer, "Scalable Time Series Classification". Data Mining and
           Knowledge Discovery, 30(5), 1273-1298 (2016).

    Examples
    --------
    >>> from pyts.classification import BOSSVS
    >>> from pyts.datasets import load_gunpoint
    >>> X_train, X_test, y_train, y_test = load_gunpoint(return_X_y=True)
    >>> clf = BOSSVS(window_size=28)
    >>> clf.fit(X_train, y_train)
    BOSSVS(...)
    >>> clf.score(X_test, y_test)
    0.96

    """

    def __init__(
        self,
        word_size: int = 4,
        n_bins: int = 4,
        window_size: int | float = 10,
        window_step: int | float = 1,
        anova: bool = False,
        drop_sum: bool = False,
        norm_mean: bool = False,
        norm_std: bool = False,
        strategy: str = 'quantile',
        alphabet: str | npt.ArrayLike | None = None,
        numerosity_reduction: bool = True,
        use_idf: bool | Literal['deprecated'] = 'deprecated',
        smooth_idf: bool | Literal['deprecated'] = 'deprecated',
        sublinear_tf: bool | Literal['deprecated'] = 'deprecated',
    ) -> None:
        self.word_size = word_size
        self.n_bins = n_bins
        self.window_size = window_size
        self.window_step = window_step
        self.anova = anova
        self.drop_sum = drop_sum
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.strategy = strategy
        self.alphabet = alphabet
        self.numerosity_reduction = numerosity_reduction
        self.use_idf = use_idf
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        """Compute the document-term matrix.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Training vector.

        y : array-like, shape = (n_samples,)
            Class labels for each data sample.

        Returns
        -------
        self : object

        """
        _check_bools(
            anova=self.anova,
            drop_sum=self.drop_sum,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            numerosity_reduction=self.numerosity_reduction,
        )
        X, y = check_X_y(X, y)
        n_samples, n_timestamps = X.shape
        check_classification_targets(y)
        le = LabelEncoder()
        y_ind = le.fit_transform(y)
        self.classes_ = le.classes_
        n_classes = self.classes_.size

        window_size, window_step = self._check_params(n_timestamps)
        n_windows = (n_timestamps - window_size + window_step) // window_step

        X_windowed = _windowed_view(
            X, n_samples, n_timestamps, window_size, window_step
        )
        X_windowed = X_windowed.reshape(n_samples * n_windows, window_size)

        sfa = SymbolicFourierApproximation(
            n_coefs=self.word_size,
            drop_sum=self.drop_sum,
            anova=self.anova,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            n_bins=self.n_bins,
            strategy=self.strategy,
            alphabet=self.alphabet,
        )
        y_repeated = np.repeat(y, n_windows)
        X_sfa = sfa.fit_transform(X_windowed, y_repeated)

        X_word = np.asarray([''.join(X_sfa[i]) for i in range(n_samples * n_windows)])
        X_word = X_word.reshape(n_samples, n_windows)

        if self.numerosity_reduction:
            not_equal = np.c_[X_word[:, 1:] != X_word[:, :-1], np.full(n_samples, True)]
            X_bow = np.asarray(
                [' '.join(X_word[i, not_equal[i]]) for i in range(n_samples)]
            )
        else:
            X_bow = np.asarray([' '.join(X_word[i]) for i in range(n_samples)])

        self._window_size = window_size
        self._window_step = window_step
        self._sfa = sfa

        tfidf_params = _deprecated_tfidf_params(self)
        if tfidf_params is not None:
            return self._fit_sklearn_tfidf(X_bow, y_ind, n_classes, tfidf_params)
        self._sklearn_tfidf = None

        frequencies, vectorizer = _class_term_frequencies(X_bow, y_ind, n_classes)
        self.idf_ = np.log10(1 + n_classes / np.count_nonzero(frequencies, axis=0))
        self.tfidf_ = _log_frequencies(frequencies) * self.idf_
        self.vocabulary_ = dict(enumerate(vectorizer.get_feature_names_out()))
        self._vectorizer = vectorizer
        return self

    def _fit_sklearn_tfidf(
        self,
        X_bow: npt.NDArray[Any],
        y_ind: npt.NDArray[np.intp],
        n_classes: int,
        tfidf_params: dict[str, bool],
    ) -> Self:
        # Deprecated tf-idf weights of scikit-learn's TfidfVectorizer.
        X_class = np.array([' '.join(X_bow[y_ind == i]) for i in range(n_classes)])
        tfidf = TfidfVectorizer(
            norm=None,
            use_idf=tfidf_params['use_idf'],
            smooth_idf=tfidf_params['smooth_idf'],
            sublinear_tf=tfidf_params['sublinear_tf'],
            **_word_vectorizer_params(),
        )
        # sklearn has no py.typed stubs, so TfidfVectorizer.fit_transform's
        # return type is inferred from source as the generic `spmatrix`
        # base, which lacks `toarray` statically even though every
        # concrete sparse matrix (what is actually returned) has it.
        self.tfidf_ = tfidf.fit_transform(X_class).toarray()  # pyrefly: ignore[missing-attribute]
        self.vocabulary_ = {value: key for key, value in tfidf.vocabulary_.items()}
        if tfidf_params['use_idf']:
            self.idf_ = tfidf.idf_
        else:
            self.idf_ = None
        self._sklearn_tfidf = tfidf
        return self

    def decision_function(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Evaluate the cosine similarity between document-term matrix and X.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_timestamps)
            Test samples.

        Returns
        -------
        X : array, shape (n_samples, n_classes)
            Cosine similarity between the document-term matrix and X.

        """
        check_is_fitted(self, ['vocabulary_', 'tfidf_', 'idf_'])
        X = cast(npt.NDArray[np.float64], check_array(X, dtype=np.float64))
        n_samples, n_timestamps = X.shape
        if n_timestamps < self._window_size:
            raise ValueError(
                "The time series must have at least as many timestamps as the "
                f"window size used in `fit` ({n_timestamps} < {self._window_size})."
            )

        X_windowed = _windowed_view(
            X, n_samples, n_timestamps, self._window_size, self._window_step
        )
        X_windowed = X_windowed.reshape(-1, self._window_size)

        X_sfa = self._sfa.transform(X_windowed)
        X_word = np.asarray([''.join(X_sfa[i]) for i in range(X_sfa.shape[0])])
        # The number of windows depends on the length of the series, which
        # may differ from the one seen in ``fit``.
        X_word = X_word.reshape(n_samples, -1)

        if self.numerosity_reduction:
            not_equal = np.c_[X_word[:, 1:] != X_word[:, :-1], np.full(n_samples, True)]
            X_bow = np.asarray(
                [' '.join(X_word[i, not_equal[i]]) for i in range(n_samples)]
            )
        else:
            X_bow = np.asarray([' '.join(X_word[i]) for i in range(n_samples)])

        if self._sklearn_tfidf is not None:
            # Kept sparse rather than densified with ``.toarray()``: X_tf is
            # (n_samples, n_words), and n_words can be large while each
            # document only uses a handful of distinct words, so densifying
            # the whole test-set matrix just to feed it to
            # ``cosine_similarity`` (which accepts sparse input directly)
            # wastes memory proportional to n_samples * n_words.
            X_tf = self._sklearn_tfidf.transform(X_bow)  # pyrefly: ignore[missing-attribute]
            if self.idf_ is not None:
                X_tf = X_tf.multiply(1 / self.idf_).tocsr()  # pyrefly: ignore[missing-attribute]
            return cosine_similarity(X_tf, self.tfidf_)

        # Term frequencies of the words of the vocabulary, kept sparse.
        X_tf = csr_matrix(self._vectorizer.transform(X_bow), dtype=np.float64)
        X_tf.data = _log_frequencies(X_tf.data)
        # The norm of each vector includes the words absent from the
        # vocabulary, as in the cosine similarity of the paper.
        X_all = csr_matrix(
            CountVectorizer(**_word_vectorizer_params()).fit_transform(X_bow),
            dtype=np.float64,
        )
        X_all.data = _log_frequencies(X_all.data) ** 2
        X_norms = np.sqrt(np.asarray(X_all.sum(axis=1)).ravel())
        return _cosine_similarity(X_tf, self.tfidf_, X_norms)

    def predict(self, X: npt.ArrayLike) -> npt.NDArray[Any]:
        """Predict the class labels for the provided data.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Test samples.

        Returns
        -------
        y_pred : array, shape = (n_samples,)
            Class labels for each data sample.

        """
        return self.classes_[self.decision_function(X).argmax(axis=1)]

    def _check_params(self, n_timestamps: int) -> tuple[int, int]:
        # Words are built by joining symbols into space-separated tokens, so
        # the integer symbols of ``alphabet='ordinal'`` cannot be supported:
        # once there are more than 10 bins, joined integers are ambiguous
        # (``'1' + '11'`` and ``'11' + '1'`` give the same word). It is
        # rejected here with a clear error, as in SAXVSM and BagOfWords.
        if not (
            self.alphabet is None
            or isinstance(self.alphabet, (list, tuple, np.ndarray))
        ):
            raise TypeError(
                "'alphabet' must be None or array-like "
                f"with shape (n_bins,) (got {self.alphabet})."
            )
        if not isinstance(self.word_size, (int, np.integer)):
            raise TypeError("'word_size' must be an integer.")
        if not self.word_size >= 1:
            raise ValueError("'word_size' must be a positive integer.")

        if not isinstance(self.window_size, (int, np.integer, float, np.floating)):
            raise TypeError("'window_size' must be an integer or a float.")
        if isinstance(self.window_size, (int, np.integer)):
            if self.drop_sum:
                if not 1 <= self.window_size <= (n_timestamps - 1):
                    raise ValueError(
                        "If 'window_size' is an integer, it must be greater "
                        "than or equal to 1 and lower than or equal to "
                        "(n_timestamps - 1) if 'drop_sum=True'."
                    )
            else:
                if not 1 <= self.window_size <= n_timestamps:
                    raise ValueError(
                        "If 'window_size' is an integer, it must be greater "
                        "than or equal to 1 and lower than or equal to "
                        "n_timestamps if 'drop_sum=False'."
                    )
            window_size = self.window_size
        else:
            if not 0 < self.window_size <= 1:
                raise ValueError(
                    "If 'window_size' is a float, it must be greater "
                    "than 0 and lower than or equal to 1."
                )
            window_size = _ceil_size(self.window_size * n_timestamps)

        if not isinstance(self.window_step, (int, np.integer, float, np.floating)):
            raise TypeError("'window_step' must be an integer or a float.")
        if isinstance(self.window_step, (int, np.integer)):
            if not 1 <= self.window_step <= n_timestamps:
                raise ValueError(
                    "If 'window_step' is an integer, it must be greater "
                    "than or equal to 1 and lower than or equal to "
                    "n_timestamps."
                )
            window_step = self.window_step
        else:
            if not 0 < self.window_step <= 1:
                raise ValueError(
                    "If 'window_step' is a float, it must be greater "
                    "than 0 and lower than or equal to 1."
                )
            window_step = _ceil_size(self.window_step * n_timestamps)

        if self.drop_sum:
            if not self.word_size <= (window_size - 1):
                raise ValueError(
                    "'word_size' must be lower than or equal to "
                    "(window_size - 1) if 'drop_sum=True'."
                )
        elif self.norm_mean and not self.anova:
            # SymbolicFourierApproximation drops the first Fourier coefficient
            # of centered windows, which is zero, unless ANOVA selects them.
            if not self.word_size <= (window_size - 1):
                raise ValueError(
                    "'word_size' must be lower than or equal to "
                    "(window_size - 1) if 'norm_mean=True' and 'anova=False'."
                )
        else:
            if not self.word_size <= window_size:
                raise ValueError(
                    "'word_size' must be lower than or equal to "
                    "window_size if 'drop_sum=False'."
                )
        return window_size, window_step
