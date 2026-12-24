"""Testing for k-nearest-neighbors."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import inspect

import numpy as np
import pytest
from numba import njit
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier as SklearnKNN

from pyts.classification import KNeighborsClassifier
from pyts.metrics import dtw

X = np.arange(40).reshape(8, 5)
y = np.array([0, 0, 0, 1, 1, 0, 1, 1])
y_proba = np.vstack([1 - y, y]).T
X_test = X + 0.1


@pytest.mark.parametrize(
    'params',
    [
        ({'metric': 'euclidean'}),
        ({'metric': 'manhattan'}),
        ({'metric': 'dtw'}),
        ({'metric': 'dtw_classic'}),
        ({'metric': 'dtw_sakoechiba'}),
        ({'metric': 'dtw_sakoechiba', 'metric_params': {}}),
        ({'metric': 'dtw_sakoechiba', 'metric_params': {'window_size': 0.5}}),
        ({'metric': 'dtw_itakura'}),
        ({'metric': 'dtw_itakura', 'metric_params': {}}),
        ({'metric': 'dtw_itakura', 'metric_params': {'max_slope': 3.0}}),
        ({'metric': 'dtw_multiscale'}),
        ({'metric': 'dtw_fast'}),
        ({'metric': 'boss'}),
    ],
)
def test_actual_results(params):
    """Test that the actual results are the expected ones."""
    knn = KNeighborsClassifier(n_neighbors=1, **params)
    proba_actual = knn.fit(X, y).predict_proba(X_test)
    pred_actual = knn.predict(X_test)
    np.testing.assert_array_equal(proba_actual, y_proba)
    np.testing.assert_array_equal(pred_actual, y)


def test_boss_predictions_on_training_data():
    X = np.array([[3, 0], [1, 10], [6, 7], [2, 10]])
    clf = KNeighborsClassifier(n_neighbors=3, metric='boss').fit(X, [0, 0, 1, 1])

    # Only the first row ignores the second feature when finding its neighbors.
    expected_proba = np.array([[2, 1], [1, 2], [1, 2], [1, 2]]) / 3
    np.testing.assert_array_equal(clf.predict(X), [0, 1, 1, 1])
    np.testing.assert_allclose(clf.predict_proba(X), expected_proba)


@pytest.mark.parametrize(
    'method, options, X, pred_desired',
    [
        (
            'multiscale',
            None,
            [[3, 1, 0, 3, 3], [1, 3, 2, 3, 1], [3, 1, 3, 1, 3], [3, 0, 2, 3, 0]],
            [0, 0, 1, 1],
        ),
        (
            'fast',
            {'radius': 1},
            [[3, 3, 0, 2, 3], [1, 0, 1, 2, 2], [3, 1, 0, 1, 2], [1, 3, 3, 2, 2]],
            [1, 1, 0, 1],
        ),
    ],
)
def test_approximate_dtw_predictions_on_training_data(method, options, X, pred_desired):
    X = np.array(X)
    clf = KNeighborsClassifier(
        n_neighbors=3, metric=f'dtw_{method}', metric_params=options
    )
    clf.fit(X, [0, 0, 1, 1])

    # The distance from a time series to another one is not always equal to
    # the distance in the other direction.
    distances = np.array(
        [[dtw(a, b, method=method, options=options) for b in X] for a in X]
    )
    assert not np.allclose(distances, distances.T)

    proba_desired = np.where(np.array(pred_desired)[:, None] == [0, 1], 2, 1) / 3
    np.testing.assert_array_equal(clf.predict(X), pred_desired)
    np.testing.assert_allclose(clf.predict_proba(X), proba_desired)


@njit
def absolute_distance(x, y):
    return abs(x - y)


@pytest.mark.parametrize(
    'method, options',
    [('sakoechiba', {'window_size': 0.5}), ('itakura', {'max_slope': 3.0})],
)
@pytest.mark.parametrize('dist', ['absolute', absolute_distance, 'square'])
def test_constrained_pointwise_distance(method, options, dist):
    rng = np.random.RandomState(42)
    X = rng.normal(size=(6, 8))
    X_test = rng.normal(size=(3, 8))
    y = np.array(['a', 'b', 'b', 'a', 'b', 'a'])
    params = dict(options, dist=dist)
    classifier = KNeighborsClassifier(
        n_neighbors=3,
        weights='distance',
        metric='dtw_' + method,
        metric_params=params,
    ).fit(X, y)
    train_distances = np.array(
        [[dtw(x, z, method=method, options=options, dist=dist) for z in X] for x in X]
    )
    test_distances = np.array(
        [
            [dtw(x, z, method=method, options=options, dist=dist) for z in X]
            for x in X_test
        ]
    )
    reference = SklearnKNN(n_neighbors=3, weights='distance', metric='precomputed').fit(
        train_distances, y
    )
    distances, indices = classifier._clf.kneighbors(X_test)
    expected_distances, expected_indices = reference.kneighbors(test_distances)
    np.testing.assert_allclose(distances, expected_distances)
    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_allclose(
        classifier.predict_proba(X_test), reference.predict_proba(test_distances)
    )
    np.testing.assert_array_equal(
        classifier.predict(X_test), reference.predict(test_distances)
    )
    assert params == dict(options, dist=dist)


def test_unknown_parameter_is_rejected_at_construction():
    """Unknown parameters fail immediately instead of at fit time.

    They used to be accepted, then rejected by scikit-learn's own classifier
    when fitting, and silently dropped by ``clone`` and ``get_params``.
    """
    # Passed by unpacking a dict on purpose: an unknown keyword is exactly
    # what is tested, and static analyzers would flag ``foo=1`` written out.
    unknown_params = {'foo': 1}
    with pytest.raises(TypeError, match="unexpected keyword argument 'foo'"):
        KNeighborsClassifier(**unknown_params)


def test_parameters_match_scikit_learn():
    """Every scikit-learn parameter is exposed and survives ``clone``."""
    sklearn_params = set(inspect.signature(SklearnKNN.__init__).parameters) - {'self'}
    clf = KNeighborsClassifier(n_neighbors=3, leaf_size=10, p=1, n_jobs=2)
    assert sklearn_params <= set(clf.get_params())
    assert clone(clf).get_params() == clf.get_params()


@njit
def asymmetric_distance(x, y):
    return max(x - y, 0.0) + 0.5 * max(y - x, 0.0)


@pytest.mark.parametrize(
    'metric',
    [
        'dtw',
        'dtw_classic',
        'dtw_sakoechiba',
        'dtw_itakura',
        'dtw_multiscale',
        'dtw_fast',
    ],
)
def test_asymmetric_dist_on_training_data(metric):
    """The predictions for the training array and for a copy are equal."""
    X = np.random.RandomState(0).randn(10, 12)
    clf = KNeighborsClassifier(
        n_neighbors=3, metric=metric, metric_params={'dist': asymmetric_distance}
    ).fit(X, np.arange(10) % 2)
    np.testing.assert_array_equal(clf.predict_proba(X), clf.predict_proba(X.copy()))


def test_asymmetric_region_on_training_data():
    """The same as above for ``metric='dtw'`` with an asymmetric region."""
    X = np.random.RandomState(0).randn(10, 12)
    region = [np.maximum(np.arange(12) - 4, 0), np.arange(12) + 1]
    params = {'method': 'region', 'options': {'region': region}}
    clf = KNeighborsClassifier(n_neighbors=3, metric='dtw', metric_params=params)
    clf.fit(X, np.arange(10) % 2)
    np.testing.assert_array_equal(clf.predict_proba(X), clf.predict_proba(X.copy()))
