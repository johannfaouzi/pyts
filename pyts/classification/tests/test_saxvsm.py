"""Testing for SAX-VSM."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re
from math import log

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from pyts.classification import SAXVSM

X = [
    [0, 0, 0, 1, 0, 0, 1, 1, 1],
    [0, 1, 1, 1, 0, 0, 1, 1, 1],
    [0, 0, 0, 1, 0, 0, 0, 1, 0],
]
y = [0, 0, 1]


@pytest.mark.filterwarnings("ignore:The parameters 'use_idf':FutureWarning")
def test_actual_results_strategy_uniform():
    """Test the deprecated weights of scikit-learn's TfidfVectorizer."""
    # Data
    X = [
        [0, 0, 0, 1, 0, 0, 1, 1, 1],
        [0, 1, 1, 1, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 0, 1, 0],
    ]
    y = [0, 0, 1]

    clf = SAXVSM(
        window_size=4,
        word_size=4,
        n_bins=2,
        strategy='uniform',
        numerosity_reduction=False,
        sublinear_tf=False,
    )
    decision_function_actual = clf.fit(X, y).decision_function(X)

    # X_bow = ["aaab aaba abaa baab aabb abbb",
    #          "abbb bbba bbaa baab aabb abbb",
    #          "aaab aaba abaa baaa aaab aaba"]

    assert clf.vocabulary_ == {
        0: 'aaab',
        1: 'aaba',
        2: 'aabb',
        3: 'abaa',
        4: 'abbb',
        5: 'baaa',
        6: 'baab',
        7: 'bbaa',
        8: 'bbba',
    }

    freq = np.asarray(
        [
            [1, 1, 1, 1, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 2, 0, 1, 1, 1],
            [2, 2, 0, 1, 0, 1, 0, 0, 0],
        ]
    )
    tf = np.asarray([[1, 1, 2, 1, 3, 0, 2, 1, 1], [2, 2, 0, 1, 0, 1, 0, 0, 0]])
    idf = np.asarray(
        [
            1,
            1,
            log(2) + 1,
            1,
            log(2) + 1,
            log(2) + 1,
            log(2) + 1,
            log(2) + 1,
            log(2) + 1,
        ]
    )
    decision_function_desired = cosine_similarity(freq, tf * idf[None, :])
    np.testing.assert_allclose(
        decision_function_actual,
        decision_function_desired,
        atol=1e-5,
        rtol=0.0,
    )

    pred_actual = clf.predict(X)
    pred_desired = cosine_similarity(freq, tf * idf[None, :]).argmax(axis=1)
    np.testing.assert_array_equal(pred_actual, pred_desired)


@pytest.mark.filterwarnings("ignore:The parameters 'use_idf':FutureWarning")
def test_actual_results_strategy_quantile():
    """Test the deprecated weights of scikit-learn's TfidfVectorizer."""
    # Data
    X = [
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.0, 0.3, 0.2, 0.4, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.0, 0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5],
    ]
    y = [0, 0, 1]

    clf = SAXVSM(
        window_size=4,
        word_size=4,
        n_bins=2,
        strategy='quantile',
        numerosity_reduction=False,
        sublinear_tf=False,
    )
    decision_function_actual = clf.fit(X, y).decision_function(X)

    # X_bow = ["aabb aabb aabb aabb aabb aabb aabb",
    #          "abab baba abab aabb aabb aabb aabb",
    #          "abab baba abab baba abab baba abab"]

    assert clf.vocabulary_ == {0: 'aabb', 1: 'abab', 2: 'baba'}

    freq = np.asarray([[7, 0, 0], [4, 2, 1], [0, 4, 3]])
    tf = np.asarray([[11, 2, 1], [0, 4, 3]])
    idf = np.asarray([log(2) + 1, 1, 1])
    decision_function_desired = cosine_similarity(freq, tf * idf[None, :])
    np.testing.assert_allclose(
        decision_function_actual,
        decision_function_desired,
        atol=1e-5,
        rtol=0.0,
    )

    pred_actual = clf.fit(X, y).predict(X)
    pred_desired = cosine_similarity(freq, tf * idf[None, :]).argmax(axis=1)
    np.testing.assert_array_equal(pred_actual, pred_desired)

    # Without IDF weighting
    clf = SAXVSM(
        window_size=4,
        word_size=4,
        n_bins=2,
        strategy='quantile',
        numerosity_reduction=False,
        sublinear_tf=False,
        use_idf=False,
    )
    decision_function_actual = clf.fit(X, y).decision_function(X)

    decision_function_desired = cosine_similarity(freq, tf)
    np.testing.assert_allclose(
        decision_function_actual,
        decision_function_desired,
        atol=1e-5,
        rtol=0.0,
    )

    pred_actual = clf.fit(X, y).predict(X)
    pred_desired = cosine_similarity(freq, tf).argmax(axis=1)
    np.testing.assert_array_equal(pred_actual, pred_desired)


def test_paper_weights_strategy_uniform():
    """The weights are log(1 + f) log(N / n_t), as in the original paper."""
    clf = SAXVSM(
        window_size=4,
        word_size=4,
        n_bins=2,
        strategy='uniform',
        numerosity_reduction=False,
    )
    decision_function_actual = clf.fit(X, y).decision_function(X)

    # X_bow = ["aaab aaba abaa baab aabb abbb",
    #          "abbb bbba bbaa baab aabb abbb",
    #          "aaab aaba abaa baaa aaab aaba"]
    # 'aaab', 'aaba' and 'abaa' are present in both classes: they are
    # discarded.
    assert clf.vocabulary_ == {
        0: 'aabb',
        1: 'abbb',
        2: 'baaa',
        3: 'baab',
        4: 'bbaa',
        5: 'bbba',
    }
    np.testing.assert_allclose(clf.idf_, np.full(6, log(2)))
    tfidf_desired = np.log1p([[2, 3, 0, 2, 1, 1], [0, 0, 1, 0, 0, 0]]) * log(2)
    np.testing.assert_allclose(clf.tfidf_, tfidf_desired)

    freq = np.asarray([[1, 1, 0, 1, 0, 0], [1, 2, 0, 1, 1, 1], [0, 0, 1, 0, 0, 0]])
    decision_function_desired = cosine_similarity(freq, tfidf_desired)
    np.testing.assert_allclose(decision_function_actual, decision_function_desired)
    np.testing.assert_array_equal(clf.predict(X), [0, 0, 1])


def test_paper_weights_class_without_specific_word():
    """A class whose words are all present in other classes has zero weights."""
    X_quantile = [
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.0, 0.3, 0.2, 0.4, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.0, 0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5],
    ]
    clf = SAXVSM(
        window_size=4,
        word_size=4,
        n_bins=2,
        strategy='quantile',
        numerosity_reduction=False,
    )
    # X_bow = ["aabb aabb aabb aabb aabb aabb aabb",
    #          "abab baba abab aabb aabb aabb aabb",
    #          "abab baba abab baba abab baba abab"]
    decision_function = clf.fit(X_quantile, y).decision_function(X_quantile)
    assert clf.vocabulary_ == {0: 'aabb'}
    np.testing.assert_allclose(clf.tfidf_, [[log(12) * log(2)], [0]])
    np.testing.assert_allclose(decision_function, [[1, 0], [1, 0], [0, 0]])


def test_single_class():
    """With a single class, every word is discarded."""
    clf = SAXVSM(window_size=4, word_size=4, n_bins=2, strategy='uniform')
    clf.fit(X, [1, 1, 1])
    assert clf.vocabulary_ == {}
    np.testing.assert_array_equal(clf.decision_function(X), np.zeros((3, 1)))
    np.testing.assert_array_equal(clf.predict(X), [1, 1, 1])


@pytest.mark.parametrize(
    'params, set_params',
    [
        ({'use_idf': True}, 'use_idf'),
        ({'smooth_idf': False}, 'smooth_idf'),
        ({'sublinear_tf': True, 'use_idf': False}, 'use_idf, sublinear_tf'),
    ],
)
def test_deprecated_tfidf_parameters(params, set_params):
    """Setting the parameters of TfidfVectorizer is deprecated."""
    clf = SAXVSM(window_size=4, word_size=4, n_bins=2, strategy='uniform', **params)
    msg = (
        "The parameters 'use_idf', 'smooth_idf' and 'sublinear_tf' are "
        "deprecated in version 0.15 and will be removed in version 0.16. "
        f"Setting them ({set_params} here)"
    )
    with pytest.warns(FutureWarning, match=re.escape(msg)):
        clf.fit(X, y)
    # The former default values are used for the parameters not set.
    tfidf_params = {'use_idf': True, 'smooth_idf': False, 'sublinear_tf': True}
    tfidf_params.update(params)
    for name, value in tfidf_params.items():
        assert getattr(clf._sklearn_tfidf, name) == value


def test_float_sizes_resolved_with_training_series():
    """Float sizes are resolved in ``fit`` and reused for other lengths.

    They used to be resolved again with the length of the test series, whose
    words were then not comparable with the training vocabulary.
    """
    rng = np.random.RandomState(0)
    X_fit, y_fit = rng.randn(10, 60), np.repeat([0, 1], 5)
    clf = SAXVSM(window_size=0.25, word_size=0.5, window_step=0.05)
    clf.fit(X_fit, y_fit)
    params = clf._bow.get_params()
    assert (params['window_size'], params['word_size'], params['window_step']) == (
        15,
        8,
        3,
    )
    X_test = rng.randn(3, 40)
    word_sizes = {len(word) for word in ' '.join(clf._bow.transform(X_test)).split()}
    assert word_sizes == {8}
    assert clf.predict(X_test).shape == (3,)


def test_fit_with_constant_subsequences():
    X = np.array([[1] * 16 + [2] * 4])
    y = np.array([1])
    clf = SAXVSM(window_size=0.5, word_size=0.5, n_bins=3, strategy='normal')
    clf.fit(X, y)
    np.testing.assert_array_equal(clf.predict(X), y)


def test_alphabet_larger_than_window():
    X = [[0, 0, 1, 2, 0, 1], [2, 1, 0, 0, 2, 1]]
    clf = SAXVSM(window_size=3, word_size=2, n_bins=5, strategy='normal')
    clf.fit(X, [0, 1])
    assert clf.decision_function(X).shape == (2, 2)
    assert np.isfinite(clf.decision_function(X)).all()
