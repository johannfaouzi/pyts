"""Testing for MultivariateClassifier."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re

import numpy as np
import pytest

from pyts.classification import BOSSVS, SAXVSM, KNeighborsClassifier, TimeSeriesForest
from pyts.multivariate.classification import MultivariateClassifier
from pyts.transformation import BOSS

n_samples, n_features, n_timestamps, n_classes = 40, 3, 30, 2
rng = np.random.RandomState(42)
X = rng.randn(n_samples, n_features, n_timestamps)
y = rng.randint(n_classes, size=n_samples)


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        (
            {'estimator': [SAXVSM(), SAXVSM(), BOSS()]},
            ValueError,
            "Estimator 2 must be a classifier.",
        ),
        (
            {'estimator': [SAXVSM()]},
            ValueError,
            "If 'estimator' is a list, its length must be equal to "
            "the number of features (1 != 3)",
        ),
        (
            {'estimator': None},
            TypeError,
            "'estimator' must be a classifier that inherits from "
            "sklearn.base.BaseEstimator or a list thereof.",
        ),
        (
            {'estimator': SAXVSM(), 'voting': 'mean'},
            ValueError,
            "'voting' must be either 'hard' or 'soft' (got 'mean').",
        ),
        (
            {'estimator': SAXVSM(), 'voting': 'soft'},
            ValueError,
            "voting='soft' requires every classifier to implement "
            "predict_proba (classifier 0 does not).",
        ),
    ],
)
def test_parameter_check(params, error, err_msg):
    """Test parameter validation."""
    clf = MultivariateClassifier(**params)
    with pytest.raises(error, match=re.escape(err_msg)):
        clf.fit(X, y)


@pytest.mark.parametrize('voting', ['hard', 'soft'])
@pytest.mark.parametrize(
    'weights', [[1, -1, 1], [0, 0, 0], [1, np.nan, 0], [1, np.inf, 0]]
)
def test_invalid_voting_weights(voting, weights):
    """An invalid vote should fail before any per-feature classifier is fitted."""
    clf = MultivariateClassifier(KNeighborsClassifier(), weights=weights, voting=voting)
    with pytest.raises(ValueError, match="'weights'"):
        clf.fit(X, y)


@pytest.mark.parametrize('voting', ['hard', 'soft'])
@pytest.mark.parametrize(
    'weights, votes, winner, probabilities',
    [
        ([1e308, 1e308, 1.5e308, 1.5e308], [0, 0, 1, 1], 1, [0.4, 0.6]),
        ([1, 4, 1, 6], [0, 0, 0, 1], 0, [0.5, 0.5]),
    ],
)
def test_weighted_votes(voting, weights, votes, winner, probabilities):
    """Avoid overflowing vote totals while preserving exact ties."""
    X_train = np.array([np.zeros(4), np.ones(4)])[:, :, None]
    X_test = np.array(votes)[None, :, None]
    original = np.array(weights, dtype=float)
    clf = MultivariateClassifier(
        KNeighborsClassifier(), weights=original, voting=voting
    )
    clf.fit(X_train, [0, 1])
    np.testing.assert_array_equal(clf.predict(X_test), [winner])
    if voting == 'soft':
        np.testing.assert_allclose(clf.predict_proba(X_test), [probabilities])
    np.testing.assert_array_equal(original, weights)


def test_small_positive_weight_with_zero_weights():
    """A single nonzero vote must retain the classifier's probabilities."""
    weights = [0, np.nextafter(0.0, 1.0), 0]
    clf = MultivariateClassifier(
        KNeighborsClassifier(n_neighbors=2), weights=weights, voting='soft'
    )
    clf.fit(X[:2], ['a', 'b'])
    np.testing.assert_allclose(clf.predict_proba(X[:1]), [[0.5, 0.5]])


@pytest.mark.parametrize(
    'params, X, error, err_msg',
    [
        (
            {'estimator': BOSS()},
            X[0, 0],
            ValueError,
            "X must be 3-dimensional (got 1).",
        ),
        (
            {'estimator': BOSS()},
            X[0],
            ValueError,
            "X must be 3-dimensional (got 2).",
        ),
    ],
)
def test_input_check(params, X, error, err_msg):
    """Test input data validation."""
    clf = MultivariateClassifier(**params)
    with pytest.raises(error, match=re.escape(err_msg)):
        clf.fit(X, y)


@pytest.mark.parametrize(
    'params',
    [
        {'estimator': SAXVSM()},
        {'estimator': [SAXVSM() for _ in range(n_features)]},
        {'estimator': [SAXVSM(), SAXVSM(), BOSSVS()]},
    ],
)
def test_actual_results_without_weights(params):
    """Test that the actual results are the expected ones."""
    arr_actual = MultivariateClassifier(**params).fit(X, y).predict(X)
    predictions = []
    if isinstance(params['estimator'], list):
        for i in range(n_features):
            predictions.append(params['estimator'][i].fit(X[:, i], y).predict(X[:, i]))
    else:
        for i in range(n_features):
            predictions.append(params['estimator'].fit(X[:, i], y).predict(X[:, i]))
    predictions = np.asarray(predictions)
    arr_desired = []
    for i in range(n_samples):
        arr_desired.append(np.argmax(np.bincount(predictions[:, i])))
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    'params',
    [
        {'estimator': SAXVSM(), 'weights': [0.1, 0.7, 0.2]},
        {
            'estimator': [SAXVSM() for _ in range(n_features)],
            'weights': [0.1, 0.7, 0.2],
        },
        {
            'estimator': [SAXVSM(), SAXVSM(), BOSSVS()],
            'weights': [0.1, 0.7, 0.2],
        },
    ],
)
def test_actual_results_with_weights(params):
    """Test that the actual results are the expected ones."""
    arr_actual = MultivariateClassifier(**params).fit(X, y).predict(X)
    predictions = []
    if isinstance(params['estimator'], list):
        for i in range(n_features):
            predictions.append(params['estimator'][i].fit(X[:, i], y).predict(X[:, i]))
    else:
        for i in range(n_features):
            predictions.append(params['estimator'].fit(X[:, i], y).predict(X[:, i]))
    predictions = np.asarray(predictions)
    arr_desired = []
    for i in range(n_samples):
        arr_desired.append(np.argmax(np.bincount(predictions[:, i], params['weights'])))
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


def test_shared_estimator_instance_is_cloned():
    """The same instance listed for every feature is fitted per feature."""
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    from pyts.classification import KNeighborsClassifier

    rng = np.random.RandomState(0)
    X_sep = rng.randn(30, 3, 20)
    y_sep = np.repeat([0, 1], 15)
    # Only the first two features separate the classes; the third is noise.
    X_sep[y_sep == 1, :2] += 2
    knn = KNeighborsClassifier(n_neighbors=1)

    shared = MultivariateClassifier([knn] * 3).fit(X_sep, y_sep)
    separate = MultivariateClassifier(
        [KNeighborsClassifier(n_neighbors=1) for _ in range(3)]
    ).fit(X_sep, y_sep)

    np.testing.assert_array_equal(shared.predict(X_sep), separate.predict(X_sep))
    assert len({id(estimator) for estimator in shared.estimators_}) == 3
    # The estimator passed by the user is left unfitted.
    with pytest.raises(NotFittedError):
        check_is_fitted(knn)


def test_predict_proba_not_available_with_hard_voting():
    """``predict_proba`` only exists with soft voting."""
    clf = MultivariateClassifier(KNeighborsClassifier()).fit(X, y)
    assert not hasattr(clf, 'predict_proba')
    with pytest.raises(AttributeError) as exc_info:
        clf.predict_proba(X)
    msg = "predict_proba is not available when voting='hard'."
    assert msg in str(exc_info.value) + str(exc_info.value.__cause__)


@pytest.mark.parametrize('weights', [None, [0.1, 0.7, 0.2]])
@pytest.mark.parametrize('y_labels', [y, np.array(['b', 'a'])[y]])
def test_soft_voting(weights, y_labels):
    """Soft voting averages the class probabilities for each feature."""
    estimators = [
        KNeighborsClassifier(n_neighbors=5),
        TimeSeriesForest(n_estimators=20, random_state=0),
        KNeighborsClassifier(n_neighbors=3),
    ]
    clf = MultivariateClassifier(estimators, weights=weights, voting='soft')
    clf.fit(X, y_labels)
    y_proba = clf.predict_proba(X)

    y_ind = np.searchsorted(np.unique(y_labels), y_labels)
    probas = [
        estimators[i].fit(X[:, i], y_ind).predict_proba(X[:, i])
        for i in range(n_features)
    ]
    y_proba_desired = np.average(probas, axis=0, weights=weights)
    np.testing.assert_allclose(y_proba, y_proba_desired)
    np.testing.assert_allclose(y_proba.sum(axis=1), 1)
    assert y_proba.shape == (n_samples, n_classes)
    np.testing.assert_array_equal(
        clf.predict(X), clf.classes_[np.argmax(y_proba_desired, axis=1)]
    )
