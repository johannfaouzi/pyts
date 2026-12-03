"""Shared code for the classifiers based on a vector space model."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

from typing import Any
from warnings import warn

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, sparray
from sklearn.feature_extraction.text import CountVectorizer

from pyts.utils._utils import _word_vectorizer_params

_DEPRECATED_TFIDF_PARAMS = {'use_idf': True, 'smooth_idf': False, 'sublinear_tf': True}


def _deprecated_tfidf_params(estimator: Any) -> dict[str, bool] | None:
    """Parameters of TfidfVectorizer if one of them was set, None otherwise.

    The tf-idf weights of scikit-learn's TfidfVectorizer differ from the ones
    of the original papers. Setting one of its parameters keeps them, with
    the former default values for the other parameters.
    """
    params = {name: getattr(estimator, name) for name in _DEPRECATED_TFIDF_PARAMS}
    set_params = [
        name
        for name, value in params.items()
        if not (isinstance(value, str) and value == 'deprecated')
    ]
    if not set_params:
        return None
    warn(
        "The parameters 'use_idf', 'smooth_idf' and 'sublinear_tf' are "
        "deprecated in version 0.15 and will be removed in version 0.16. "
        f"Setting them ({', '.join(set_params)} here) keeps the tf-idf "
        "weights of scikit-learn's TfidfVectorizer instead of the ones of "
        "the original paper.",
        FutureWarning,
        stacklevel=3,
    )
    return {
        name: params[name] if name in set_params else default
        for name, default in _DEPRECATED_TFIDF_PARAMS.items()
    }


def _class_term_frequencies(
    X_bow: npt.NDArray[Any], y_ind: npt.NDArray[np.intp], n_classes: int
) -> tuple[npt.NDArray[np.float64], CountVectorizer]:
    """Frequency of each word in the bag of words of each class.

    The bag of words of a class gathers the words of all its time series.
    """
    vectorizer = CountVectorizer(**_word_vectorizer_params())
    X_class = [' '.join(X_bow[y_ind == i]) for i in range(n_classes)]
    # pyrefly: ignore[missing-attribute]
    frequencies = vectorizer.fit_transform(X_class).toarray().astype(np.float64)
    return frequencies, vectorizer


def _cosine_similarity(
    X: csr_matrix | sparray,
    Y: npt.NDArray[np.float64],
    X_norms: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Cosine similarity between the rows of X and the rows of Y.

    ``X_norms`` overrides the norms of the rows of X, which may include
    words absent from the columns of X. The similarity is zero for a zero
    vector.
    """
    X = csr_matrix(X)
    if X_norms is None:
        X_norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    Y_norms = np.linalg.norm(Y, axis=1)
    dot = np.asarray(X @ Y.T, dtype=np.float64)
    norms = np.outer(X_norms, Y_norms)
    return np.divide(dot, norms, out=np.zeros_like(dot), where=norms > 0)
