"""Tests for fuzzy joint recurrence plots."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone

from pyts.image import FuzzyRecurrencePlot
from pyts.multivariate.image import FuzzyJointRecurrencePlot


@pytest.mark.parametrize('n_features', [1, 2, 3])
def test_fuzzy_joint_product(n_features):
    X = np.random.RandomState(7).randn(2, n_features, 12)
    params = dict(n_clusters=3, dimension=2, time_delay=2, random_state=6)
    frp = FuzzyRecurrencePlot(**params)
    expected = np.prod([frp.transform(X[:, j]) for j in range(n_features)], axis=0)
    fjrp = FuzzyJointRecurrencePlot(**params)
    result = fjrp.fit_transform(X)
    assert result.shape == (2, 10, 10)
    assert_array_equal(result, expected)
    assert_array_equal(result, clone(fjrp).transform(X))
    assert_array_equal(result, result.transpose(0, 2, 1))
    assert np.all((0 <= result) & (result <= 1))


def test_constant_feature_is_neutral():
    X = np.array([[[0.0, 0.5, 0.2, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]]])
    result = FuzzyJointRecurrencePlot(random_state=0).transform(X)
    expected = FuzzyRecurrencePlot(random_state=0).transform(X[:, 0])
    assert_array_equal(result, expected)


@pytest.mark.parametrize('X', [np.ones((2, 4)), np.ones((2, 0, 4))])
def test_invalid_input(X):
    with pytest.raises(ValueError):
        FuzzyJointRecurrencePlot().transform(X)


def test_invalid_parameters():
    with pytest.raises(ValueError, match='n_clusters'):
        FuzzyJointRecurrencePlot(n_clusters=8).transform(np.ones((2, 2, 4)))
