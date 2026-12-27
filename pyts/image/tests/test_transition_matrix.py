"""Tests for the public Markov transition matrix function."""

import numpy as np
import pytest

from pyts.image import MarkovTransitionField, markov_transition_matrix
from pyts.preprocessing import KBinsDiscretizer


@pytest.mark.parametrize('strategy', ['uniform', 'quantile', 'normal', 'kmeans'])
@pytest.mark.parametrize('normalize', [False, True])
def test_markov_transition_matrix(strategy, normalize):
    X = np.array([[-3, 0, 2, 5, 1, -2], [3, -1, 4, 0, 2, -2]])
    n_bins = 3
    bins = KBinsDiscretizer(n_bins=n_bins, strategy=strategy).transform(X)
    expected = np.zeros((2, n_bins, n_bins))
    for i, row in enumerate(bins):
        np.add.at(expected[i], (row[:-1], row[1:]), 1)

    if normalize:
        sums = expected.sum(axis=-1, keepdims=True)
        expected = expected / np.where(sums == 0, 1, sums)

    np.testing.assert_allclose(
        markov_transition_matrix(X, n_bins, strategy, normalize),
        expected,
    )


@pytest.mark.parametrize('strategy', ['uniform', 'quantile', 'normal', 'kmeans'])
def test_markov_transition_field_uses_same_matrix(strategy):
    X = np.array([[-3, 0, 2, 5, 1, -2], [3, -1, 4, 0, 2, -2]])
    n_bins = 3
    matrices = markov_transition_matrix(X, n_bins, strategy)
    bins = KBinsDiscretizer(n_bins=n_bins, strategy=strategy).transform(X)
    expected = np.stack(
        [matrix[row[:, None], row] for row, matrix in zip(bins, matrices, strict=True)]
    )
    actual = MarkovTransitionField(n_bins=n_bins, strategy=strategy).transform(X)
    np.testing.assert_allclose(actual, expected)


def test_counts_exclude_transitions_between_series():
    X = [[-1, -1, 1], [-1, 1, 1]]
    counts = markov_transition_matrix(X, n_bins=2, strategy='normal', normalize=False)
    np.testing.assert_array_equal(counts, [[[1, 1], [0, 0]], [[0, 1], [0, 1]]])
    np.testing.assert_array_equal(counts.sum(axis=0), [[1, 2], [0, 1]])


def test_zero_outgoing_transitions():
    X = np.array([[5, 5, 5]])
    actual = markov_transition_matrix(X, n_bins=2, strategy='uniform')
    np.testing.assert_array_equal(actual, [[[1, 0], [0, 0]]])
    actual = markov_transition_matrix([[5]], n_bins=2, strategy='uniform')
    np.testing.assert_array_equal(actual, np.zeros((1, 2, 2)))


def test_read_only_input():
    X = np.arange(12).reshape(2, 6)
    expected = markov_transition_matrix(X, n_bins=3)
    X.setflags(write=False)
    np.testing.assert_array_equal(markov_transition_matrix(X, n_bins=3), expected)
    assert not X.flags.writeable


@pytest.mark.parametrize(
    'kwargs, error, message',
    [
        ({'normalize': 'False'}, TypeError, "'normalize' must be a bool"),
        ({'n_bins': 1}, ValueError, "'n_bins' must be greater"),
        ({'n_bins': 2.5}, TypeError, "'n_bins' must be an integer"),
        ({'strategy': 'bad'}, ValueError, "'strategy' must be either"),
    ],
)
def test_invalid_parameters(kwargs, error, message):
    with pytest.raises(error, match=message):
        markov_transition_matrix([[0, 1]], **kwargs)


@pytest.mark.parametrize('X', [[], [0, 1], [[np.nan, 1]], [[np.inf, 1]]])
def test_invalid_input(X):
    with pytest.raises(ValueError):
        markov_transition_matrix(X)
