"""Tests for fuzzy recurrence plots."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone

from pyts.image import FuzzyRecurrencePlot
from pyts.image._fuzzy_recurrence import (
    _fuzzy_memberships,
    _fuzzy_recurrence,
    _update_memberships,
)


def test_membership_update():
    distances = np.array([[1.0, 4.0, 2.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
    expected = [[4 / 7, 1 / 7, 2 / 7], [0.5, 0.0, 0.5], [1 / 3] * 3]
    assert_allclose(_update_memberships(distances), expected)


def test_max_min_composition():
    memberships = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.8, 0.2]])
    trajectories = np.array([[0.0], [1.0], [2.0], [0.0]])
    expected = [
        [1, 0.3, 0.6, 1],
        [0.3, 1, 0.4, 0.3],
        [0.6, 0.4, 1, 0.6],
        [1, 0.3, 0.6, 1],
    ]
    assert_allclose(_fuzzy_recurrence(memberships, trajectories), expected)


def test_fcm_one_iteration_against_equations():
    X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [4.0, 6.0]])
    rng = np.random.RandomState(42)
    initial = rng.uniform(size=(len(X), 2))
    initial /= initial.sum(axis=1, keepdims=True)
    centers = (initial**2).T @ X / (initial**2).sum(axis=0)[:, None]
    expected = []
    for point in X:
        distances = [np.linalg.norm(point - center) for center in centers]
        expected.append(
            [
                1 / sum((distance / other) ** 2 for other in distances)
                for distance in distances
            ]
        )
    actual = _fuzzy_memberships(X, 2, 1, 1e-5, np.random.RandomState(42))
    assert_allclose(actual, expected)
    assert_allclose(actual.sum(axis=1), 1.0)


def test_fuzzy_recurrence_two_states():
    X = [[0.0, 4.0, 0.0, 4.0, 4.0, 0.0]]
    expected = np.equal.outer(X[0], X[0])[None, :, :].astype(float)
    assert_allclose(
        FuzzyRecurrencePlot(random_state=42).fit_transform(X), expected, atol=1e-8
    )


@pytest.mark.parametrize('dimension, time_delay', [(2, 2), (0.25, 0.25)])
def test_embedding_and_flatten(dimension, time_delay):
    X = np.array([[0.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 2.0]])
    frp = FuzzyRecurrencePlot(
        dimension=dimension, time_delay=time_delay, random_state=0
    )
    result = frp.transform(X)
    states = np.column_stack((X[0, :-2], X[0, 2:]))
    memberships = _fuzzy_memberships(states, 2, 100, 1e-5, np.random.RandomState(0))
    expected = _fuzzy_recurrence(memberships, states)
    assert result.shape == (1, 6, 6)
    assert_allclose(result[0], expected)
    assert_array_equal(
        clone(frp).set_params(flatten=True).transform(X), result.reshape(1, -1)
    )


def test_similarity_invariants_and_batch_independence():
    X = np.random.RandomState(13).randn(3, 20)
    frp = FuzzyRecurrencePlot(n_clusters=3, dimension=2, random_state=7)
    result = frp.transform(X)
    assert result.shape == (3, 19, 19)
    assert np.all((0 <= result) & (result <= 1))
    assert np.any((0 < result) & (result < 1))
    assert_array_equal(result, result.transpose(0, 2, 1))
    assert_array_equal(np.diagonal(result, axis1=1, axis2=2), np.ones((3, 19)))
    assert_array_equal(result, clone(frp).fit_transform(X))
    assert_array_equal(result[1], frp.transform(X[1:2])[0])


@pytest.mark.parametrize('value', [0.0, 7.0, np.finfo(float).max])
def test_constant_series(value):
    X = np.full((2, 6), value)
    assert_array_equal(
        FuzzyRecurrencePlot(n_clusters=3, random_state=3).transform(X),
        np.ones((2, 6, 6)),
    )


def test_extreme_values_and_scaling():
    X = np.array([[-1.0, -0.5, 0.0, 0.5, 1.0]])
    frp = FuzzyRecurrencePlot(random_state=0)
    assert_allclose(frp.transform(X), frp.transform(X * np.finfo(float).max))
    assert_allclose(frp.transform(X), frp.transform(X * 1e-300))


@pytest.mark.parametrize(
    'params, error, match',
    [
        ({'n_clusters': True}, TypeError, 'n_clusters'),
        ({'n_clusters': 2.5}, TypeError, 'n_clusters'),
        ({'n_clusters': 1}, ValueError, 'n_clusters'),
        ({'n_clusters': 7}, ValueError, 'n_clusters'),
        ({'dimension': 3, 'time_delay': 3}, ValueError, 'trajectories'),
        ({'dimension': 6}, ValueError, 'n_clusters'),
        ({'max_iter': False}, TypeError, 'max_iter'),
        ({'max_iter': '10'}, TypeError, 'max_iter'),
        ({'max_iter': 0}, ValueError, 'max_iter'),
        ({'tol': True}, TypeError, 'tol'),
        ({'tol': '0.1'}, TypeError, 'tol'),
        ({'tol': 0}, ValueError, 'tol'),
        ({'tol': np.inf}, ValueError, 'tol'),
        ({'tol': np.nan}, ValueError, 'tol'),
        ({'flatten': 1}, TypeError, 'flatten'),
        ({'random_state': -1}, ValueError, 'Seed'),
    ],
)
def test_invalid_parameters(params, error, match):
    with pytest.raises(error, match=match):
        FuzzyRecurrencePlot(**params).transform([[0, 1, 2, 3, 4, 5]])


@pytest.mark.parametrize('X', [[[0.0, np.nan]], [[0.0, np.inf]], [0, 1, 2]])
def test_invalid_input(X):
    with pytest.raises(ValueError):
        FuzzyRecurrencePlot().transform(X)


def test_numpy_parameters():
    X = [[0.0, 1.0, 2.0, 3.0]]
    expected = FuzzyRecurrencePlot(random_state=4).transform(X)
    actual = FuzzyRecurrencePlot(
        n_clusters=np.int64(2),
        max_iter=np.int64(100),
        tol=np.float64(1e-5),
        random_state=4,
        flatten=np.bool_(False),
    ).transform(X)
    assert_array_equal(actual, expected)
