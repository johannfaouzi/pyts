"""Testing for Bag-of-SFA Symbols in Vector Space."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re

import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pyts.approximation import SymbolicFourierApproximation
from pyts.classification import BOSSVS

rng = np.random.RandomState(42)
X = rng.randn(8, 20)
y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1])


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        ({'word_size': '4'}, TypeError, "'word_size' must be an integer."),
        (
            {'window_size': None},
            TypeError,
            "'window_size' must be an integer or a float.",
        ),
        (
            {'window_step': '2'},
            TypeError,
            "'window_step' must be an integer or a float.",
        ),
        (
            {'word_size': 0},
            ValueError,
            "'word_size' must be a positive integer.",
        ),
        (
            {'window_size': 0},
            ValueError,
            "If 'window_size' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to n_timestamps if 'drop_sum=False'.",
        ),
        (
            {'window_size': 0, 'drop_sum': True},
            ValueError,
            "If 'window_size' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to (n_timestamps - 1) if 'drop_sum=True'.",
        ),
        (
            {'window_size': 2.0},
            ValueError,
            "If 'window_size' is a float, it must be greater than 0 and lower than "
            "or equal to 1.",
        ),
        (
            {'window_step': 0},
            ValueError,
            "If 'window_step' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to n_timestamps.",
        ),
        (
            {'window_step': 2.0},
            ValueError,
            "If 'window_step' is a float, it must be greater than 0 and lower than "
            "or equal to 1.",
        ),
        (
            {'window_size': 4, 'word_size': 4, 'drop_sum': True},
            ValueError,
            "'word_size' must be lower than or equal to (window_size - 1) if "
            "'drop_sum=True'.",
        ),
        (
            {'window_size': 4, 'word_size': 5},
            ValueError,
            "'word_size' must be lower than or equal to window_size if "
            "'drop_sum=False'.",
        ),
        (
            {'window_size': 4, 'word_size': 4, 'norm_mean': True},
            ValueError,
            "'word_size' must be lower than or equal to (window_size - 1) if "
            "'norm_mean=True' and 'anova=False'.",
        ),
    ],
)
def test_parameter_check(params, error, err_msg):
    """Test parameter validation."""
    clf = BOSSVS(**params)
    with pytest.raises(error, match=re.escape(err_msg)):
        clf.fit(X, y)


@pytest.mark.filterwarnings("ignore:The parameters 'use_idf':FutureWarning")
def test_actual_results_no_numerosity_reduction():
    """Test the deprecated weights of scikit-learn's TfidfVectorizer."""
    bossvs = BOSSVS(
        word_size=4,
        n_bins=3,
        window_size=10,
        window_step=10,
        anova=False,
        drop_sum=False,
        norm_mean=False,
        norm_std=False,
        strategy='quantile',
        alphabet=None,
        numerosity_reduction=False,
        use_idf=True,
        smooth_idf=False,
        sublinear_tf=True,
    )

    X_windowed = X.reshape(8, 2, 10).reshape(16, 10)
    sfa = SymbolicFourierApproximation(
        n_coefs=4,
        drop_sum=False,
        anova=False,
        norm_mean=False,
        norm_std=False,
        n_bins=3,
        strategy='quantile',
        alphabet=None,
    )
    y_repeated = np.repeat(y, 2)
    X_sfa = sfa.fit_transform(X_windowed, y_repeated)
    X_word = np.asarray([''.join(X_sfa[i]) for i in range(16)])
    X_word = X_word.reshape(8, 2)
    X_bow = np.asarray([' '.join(X_word[i]) for i in range(8)])
    X_class = np.array([' '.join(X_bow[y == i]) for i in range(2)])

    tfidf = TfidfVectorizer(
        norm=None, use_idf=True, smooth_idf=False, sublinear_tf=True
    )
    tfidf_desired = tfidf.fit_transform(X_class).toarray()

    # Vocabulary
    vocabulary_desired = {value: key for key, value in tfidf.vocabulary_.items()}

    # Tf-idf
    tfidf_actual = bossvs.fit(X, y).tfidf_

    # Decision function
    decision_function_actual = bossvs.decision_function(X)
    decision_function_desired = cosine_similarity(tfidf.transform(X_bow), tfidf_desired)

    # Predictions
    y_pred_actual = bossvs.predict(X)
    y_pred_desired = decision_function_desired.argmax(axis=1)

    # Testing
    assert bossvs.vocabulary_ == vocabulary_desired
    np.testing.assert_allclose(tfidf_actual, tfidf_desired, atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        decision_function_actual, decision_function_desired, atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(y_pred_actual, y_pred_desired, atol=1e-5, rtol=0)


@pytest.mark.filterwarnings("ignore:The parameters 'use_idf':FutureWarning")
def test_actual_results_numerosity_reduction():
    """Test the deprecated weights of scikit-learn's TfidfVectorizer."""
    bossvs = BOSSVS(
        word_size=4,
        n_bins=3,
        window_size=0.5,
        window_step=0.5,
        anova=False,
        drop_sum=False,
        norm_mean=False,
        norm_std=False,
        strategy='quantile',
        alphabet=None,
        numerosity_reduction=True,
        use_idf=False,
        smooth_idf=False,
        sublinear_tf=True,
    )

    X_windowed = X.reshape(8, 2, 10).reshape(16, 10)
    sfa = SymbolicFourierApproximation(
        n_coefs=4,
        drop_sum=False,
        anova=False,
        norm_mean=False,
        norm_std=False,
        n_bins=3,
        strategy='quantile',
        alphabet=None,
    )
    y_repeated = np.repeat(y, 2)
    X_sfa = sfa.fit_transform(X_windowed, y_repeated)
    X_word = np.asarray([''.join(X_sfa[i]) for i in range(16)])
    X_word = X_word.reshape(8, 2)
    not_equal = np.c_[X_word[:, 1:] != X_word[:, :-1], np.full(8, True)]
    X_bow = np.asarray([' '.join(X_word[i, not_equal[i]]) for i in range(8)])
    X_class = np.array([' '.join(X_bow[y == i]) for i in range(2)])

    tfidf = TfidfVectorizer(
        norm=None, use_idf=False, smooth_idf=False, sublinear_tf=True
    )
    tfidf_desired = tfidf.fit_transform(X_class).toarray()
    vocabulary_desired = {value: key for key, value in tfidf.vocabulary_.items()}

    # Tf-idf
    tfidf_actual = bossvs.fit(X, y).tfidf_

    # Decision function
    decision_function_actual = bossvs.decision_function(X)
    decision_function_desired = cosine_similarity(tfidf.transform(X_bow), tfidf_desired)

    # Predictions
    y_pred_actual = bossvs.predict(X)
    y_pred_desired = decision_function_desired.argmax(axis=1)

    # Testing
    assert bossvs.vocabulary_ == vocabulary_desired
    np.testing.assert_allclose(tfidf_actual, tfidf_desired, atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        decision_function_actual, decision_function_desired, atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(y_pred_actual, y_pred_desired, atol=1e-5, rtol=0)


def _bags_of_words(X, sfa, numerosity_reduction):
    X_sfa = sfa.transform(X.reshape(-1, 10))
    X_word = np.asarray([''.join(word) for word in X_sfa]).reshape(X.shape[0], -1)
    if numerosity_reduction:
        not_equal = np.c_[X_word[:, 1:] != X_word[:, :-1], np.full(X.shape[0], True)]
        return np.asarray([' '.join(X_word[i, not_equal[i]]) for i in range(len(X))])
    return np.asarray([' '.join(words) for words in X_word])


def _log_frequencies(frequencies):
    frequencies = np.asarray(frequencies, dtype=np.float64)
    return np.where(frequencies > 0, 1 + np.log10(np.maximum(frequencies, 1)), 0)


@pytest.mark.parametrize('numerosity_reduction', [False, True])
def test_paper_weights(numerosity_reduction):
    """The weights and the cosine similarity are the ones of the paper."""
    bossvs = BOSSVS(
        word_size=3,
        n_bins=3,
        window_size=10,
        window_step=5,
        strategy='quantile',
        numerosity_reduction=numerosity_reduction,
    ).fit(X, y)

    sfa = SymbolicFourierApproximation(n_coefs=3, n_bins=3, strategy='quantile')
    X_windowed = np.lib.stride_tricks.sliding_window_view(X, 10, axis=1)[:, ::5]
    sfa.fit(X_windowed.reshape(-1, 10), np.repeat(y, 3))
    X_bow = _bags_of_words(X_windowed, sfa, numerosity_reduction)
    X_class = [' '.join(X_bow[y == i]) for i in range(2)]
    vectorizer = CountVectorizer(lowercase=False, token_pattern=r'\S+')
    frequencies = vectorizer.fit_transform(X_class).toarray()

    # tf(t, C) = 1 + log10(f), idf(t, C) = log10(1 + N / n_t)
    idf_desired = np.log10(1 + 2 / np.count_nonzero(frequencies, axis=0))
    tfidf_desired = _log_frequencies(frequencies) * idf_desired
    assert bossvs.vocabulary_ == dict(enumerate(vectorizer.get_feature_names_out()))
    np.testing.assert_allclose(bossvs.idf_, idf_desired)
    np.testing.assert_allclose(bossvs.tfidf_, tfidf_desired)

    # New series, with words absent from the training set
    X_new = np.random.RandomState(0).randn(5, 20)
    X_new_windowed = np.lib.stride_tricks.sliding_window_view(X_new, 10, axis=1)
    X_new_bow = _bags_of_words(X_new_windowed[:, ::5], sfa, numerosity_reduction)
    assert set(' '.join(X_new_bow).split()) - set(bossvs.vocabulary_.values())
    tf_new = _log_frequencies(vectorizer.transform(X_new_bow).toarray())
    # The norm of a series includes all its words
    norms_new = [
        np.linalg.norm(_log_frequencies(np.unique(bow.split(), return_counts=True)[1]))
        for bow in X_new_bow
    ]
    decision_function_desired = (tf_new @ tfidf_desired.T) / np.outer(
        norms_new, np.linalg.norm(tfidf_desired, axis=1)
    )
    np.testing.assert_allclose(
        bossvs.decision_function(X_new), decision_function_desired
    )
    np.testing.assert_array_equal(
        bossvs.predict(X_new), decision_function_desired.argmax(axis=1)
    )


@pytest.mark.parametrize(
    'params, set_params',
    [
        ({'use_idf': False}, 'use_idf'),
        ({'smooth_idf': True}, 'smooth_idf'),
        ({'sublinear_tf': False}, 'sublinear_tf'),
    ],
)
def test_deprecated_tfidf_parameters(params, set_params):
    """Setting the parameters of TfidfVectorizer is deprecated."""
    clf = BOSSVS(word_size=2, window_size=10, **params)
    msg = (
        "The parameters 'use_idf', 'smooth_idf' and 'sublinear_tf' are "
        "deprecated in version 0.15 and will be removed in version 0.16. "
        f"Setting them ({set_params} here)"
    )
    with pytest.warns(FutureWarning, match=re.escape(msg)):
        clf.fit(X, y)
    tfidf_params = {'use_idf': True, 'smooth_idf': False, 'sublinear_tf': True}
    tfidf_params.update(params)
    for name, value in tfidf_params.items():
        assert getattr(clf._sklearn_tfidf, name) == value
    assert clf.predict(X).shape == (8,)


def test_predict_series_of_another_length():
    """Series of another length are cut into the windows used in ``fit``."""
    rng_length = np.random.RandomState(0)
    X_fit = rng_length.randn(10, 60)
    y_fit = np.repeat([0, 1], 5)
    clf = BOSSVS(word_size=4, window_size=0.25).fit(X_fit, y_fit)
    assert clf.predict(rng_length.randn(3, 40)).shape == (3,)
    msg_error = (
        "The time series must have at least as many timestamps as the window "
        "size used in `fit` (10 < 15)."
    )
    with pytest.raises(ValueError, match=re.escape(msg_error)):
        clf.predict(rng_length.randn(3, 10))


@pytest.mark.parametrize('value', ['False', 'bad', None, 0, 1])
def test_numerosity_reduction_must_be_bool(value):
    err_msg = f"'numerosity_reduction' must be a bool (got {value!r})."
    with pytest.raises(TypeError, match=re.escape(err_msg)):
        BOSSVS(numerosity_reduction=value).fit(X, y)
