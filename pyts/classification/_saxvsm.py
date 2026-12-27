"""Code for SAX-VSM."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any, Literal, Self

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
from pyts.bag_of_words import BagOfWords
from pyts.classification._vector_space import (
    _class_term_frequencies,
    _cosine_similarity,
    _deprecated_tfidf_params,
)
from pyts.utils._utils import _check_bools, _word_vectorizer_params


class SAXVSM(UnivariateClassifierMixin, BaseEstimator):
    r"""Classifier based on SAX-VSM representation and tf-idf statistics.

    Time series are first transformed into bag of words using Symbolic
    Aggregate approXimation (SAX) algorithm followed by a bag-of-words
    model. Then the classes are transformed into a Vector Space Model
    (VSM) using term frequencies (tf) and inverse document frequencies
    (idf). The predicted class of a time series is the class whose tf-idf
    vector has the highest cosine similarity with the frequencies of the
    words of the time series.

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

    threshold_std : int, float or None (default = 0.01)
        Threshold used to determine whether a subsequence is standardized.
        Subsequences whose standard deviations are lower than this threshold
        are not standardized. If None, all the subsequences are standardized.

    norm_mean : bool (default = True)
        If True, center each subseries before scaling.

    norm_std : bool (default = True)
        If True, scale each subseries to unit variance.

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

        w_{t,c} = \log(1 + f_{t,c}) \log\left(\frac{N}{n_t}\right)

    where :math:`f_{t,c}` is the number of occurrences of :math:`t` in the
    bag of words of :math:`c` (the words of all its time series), :math:`N`
    is the number of classes and :math:`n_t` is the number of classes whose
    bag of words contains :math:`t`. The words present in every class have a
    zero weight and are discarded, as in the original implementation. A
    time series is represented by the numbers of occurrences of its words
    in the vocabulary.

    References
    ----------
    .. [1] P. Senin, and S. Malinchik, "SAX-VSM: Interpretable Time Series
           Classification Using SAX and Vector Space Model". International
           Conference on Data Mining, 13, 1175-1180 (2013).

    Examples
    --------
    >>> from pyts.classification import SAXVSM
    >>> from pyts.datasets import load_gunpoint
    >>> X_train, X_test, y_train, y_test = load_gunpoint(return_X_y=True)
    >>> clf = SAXVSM(window_size=64, word_size=12, n_bins=5, strategy='normal')
    >>> clf.fit(X_train, y_train)
    SAXVSM(...)
    >>> clf.score(X_test, y_test)
    1.0

    """

    def __init__(
        self,
        window_size: int | float = 0.5,
        word_size: int | float = 0.5,
        n_bins: int = 4,
        strategy: str = 'normal',
        numerosity_reduction: bool = True,
        window_step: int | float = 1,
        threshold_std: int | float | None = 0.01,
        norm_mean: bool = True,
        norm_std: bool = True,
        use_idf: bool | Literal['deprecated'] = 'deprecated',
        smooth_idf: bool | Literal['deprecated'] = 'deprecated',
        sublinear_tf: bool | Literal['deprecated'] = 'deprecated',
        overlapping: bool = True,
        alphabet: npt.ArrayLike | None = None,
    ) -> None:
        self.window_size = window_size
        self.word_size = word_size
        self.n_bins = n_bins
        self.strategy = strategy
        self.numerosity_reduction = numerosity_reduction
        self.window_step = window_step
        self.threshold_std = threshold_std
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.use_idf = use_idf
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf
        self.overlapping = overlapping
        self.alphabet = alphabet

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        """Fit the model according to the given training data.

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
            numerosity_reduction=self.numerosity_reduction,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            overlapping=self.overlapping,
        )
        X, y = check_X_y(X, y)
        check_classification_targets(y)
        le = LabelEncoder()
        y_ind = le.fit_transform(y)
        self.classes_ = le.classes_
        n_classes = self.classes_.size

        # Transform each time series into a bag of words
        bow = BagOfWords(
            window_size=self.window_size,
            word_size=self.word_size,
            n_bins=self.n_bins,
            strategy=self.strategy,
            numerosity_reduction=self.numerosity_reduction,
            window_step=self.window_step,
            threshold_std=self.threshold_std,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            overlapping=self.overlapping,
            alphabet=self.alphabet,
        )
        # Resolve float sizes with the length of the training series, so that
        # test series of another length are cut into words of the same size.
        window_size, word_size, window_step, _ = bow._check_params(X.shape[1])
        bow.set_params(
            window_size=window_size, word_size=word_size, window_step=window_step
        )
        X_bow = bow.fit_transform(X)
        self._bow = bow

        tfidf_params = _deprecated_tfidf_params(self)
        if tfidf_params is not None:
            return self._fit_sklearn_tfidf(X_bow, y_ind, n_classes, tfidf_params)
        self._sklearn_tfidf = None

        frequencies, vectorizer = _class_term_frequencies(X_bow, y_ind, n_classes)
        idf = np.log(n_classes / np.count_nonzero(frequencies, axis=0))
        # The words present in every class (zero idf) are discarded.
        support = np.flatnonzero(idf > 0)
        words = vectorizer.get_feature_names_out()
        self.idf_ = idf[support]
        self.tfidf_ = np.log1p(frequencies[:, support]) * self.idf_
        self.vocabulary_ = {i: words[j] for i, j in enumerate(support)}
        self._vectorizer = vectorizer
        self._support = support
        return self

    def _fit_sklearn_tfidf(
        self,
        X_bow: npt.NDArray[Any],
        y_ind: npt.NDArray[np.intp],
        n_classes: int,
        tfidf_params: dict[str, bool],
    ) -> Self:
        # Deprecated tf-idf weights of scikit-learn's TfidfVectorizer.
        X_class = [' '.join(X_bow[y_ind == classe]) for classe in range(n_classes)]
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
        X : array-like, shape (n_samples, n_classes)
            Cosine similarity between the document-term matrix and X.

        """
        check_is_fitted(self, ['vocabulary_', 'tfidf_', 'idf_', 'classes_'])
        X = check_array(X)
        X_bow = self._bow.transform(X)
        if self._sklearn_tfidf is not None:
            vectorizer = CountVectorizer(
                vocabulary=self._sklearn_tfidf.vocabulary_,
                **_word_vectorizer_params(),
            )
            # Kept sparse rather than densified with ``.toarray()``: shape is
            # (n_samples, n_words), and n_words can be large while each
            # document only uses a handful of distinct words, so densifying
            # the whole test-set matrix just to feed it to
            # ``cosine_similarity`` (which accepts sparse input directly)
            # wastes memory proportional to n_samples * n_words.
            X_transformed = vectorizer.transform(X_bow)  # pyrefly: ignore[missing-attribute]
            return cosine_similarity(X_transformed, self.tfidf_)
        # Numbers of occurrences of the words of the vocabulary, kept sparse.
        X_tf = csr_matrix(self._vectorizer.transform(X_bow))[:, self._support]
        return _cosine_similarity(X_tf, self.tfidf_)

    def predict(self, X: npt.ArrayLike) -> npt.NDArray[Any]:
        """Predict the class labels for the provided data.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_timestamps)
            Test samples.

        Returns
        -------
        y_pred : array-like, shape = (n_samples,)
            Class labels for each data sample.

        """
        return self.classes_[self.decision_function(X).argmax(axis=1)]
