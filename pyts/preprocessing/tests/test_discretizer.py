"""Testing for discretizers."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re

import numpy as np
import pytest

from pyts.preprocessing import KBinsDiscretizer
from pyts.preprocessing._discretizer import (
    _digitize,
    _reshape_with_nan,
    _uniform_bins,
)

n_samples, n_timestamps = 3, 10
X = np.arange(n_samples * n_timestamps).reshape(n_samples, n_timestamps)


@pytest.mark.parametrize(
    'sample_min, sample_max, n_bins, arr_desired',
    [
        (np.arange(50), np.arange(20, 70), 2, [np.arange(10, 60)]),
        (np.arange(30, 80), np.arange(-10, 40), 2, [np.arange(10, 60)]),
        (
            np.arange(30),
            np.arange(30, 60),
            3,
            [np.arange(10, 40), np.arange(20, 50)],
        ),
    ],
)
def test_uniform_bins(sample_min, sample_max, n_bins, arr_desired):
    """Test '_uniform_bins' function."""
    arr_actual = _uniform_bins(
        sample_min, sample_max, n_samples=sample_min.size, n_bins=n_bins
    )
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize(
    'X, bins, arr_desired',
    [
        (
            X,
            np.array([4.5, 14.5, 24.5]),
            [[i] * 5 + [i + 1] * 5 for i in range(3)],
        ),
        (
            X,
            np.array(
                [
                    [-0.5, 1.5, 8.5, 11.5],
                    [9.5, 11.5, 18.5, 21.5],
                    [19.5, 21.5, 28.5, 31.5],
                ]
            ),
            [[1] * 2 + [2] * 7 + [3] for _ in range(3)],
        ),
    ],
)
def test_digitize(X, bins, arr_desired):
    """Test '_digitize' function."""
    X_float = np.asarray(X, dtype='float64')
    arr_actual = _digitize(X_float, bins)
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize(
    'params, arr_desired',
    [
        (
            {
                'X': (np.array([2.0, 4.0, 8.0]), np.array([3.0, 5.0])),
                'n_samples': 2,
                'lengths': np.array([3, 2]),
                'max_length': 3,
            },
            [[2, 4, 8], [3, 5, np.nan]],
        ),
        (
            {
                'X': (np.array([2, 4, 8]), np.array([3]), np.array([5, 7])),
                'n_samples': 3,
                'lengths': np.array([3, 1, 2]),
                'max_length': 3,
            },
            [[2, 4, 8], [3, np.nan, np.nan], [5, 7, np.nan]],
        ),
        (
            {
                'X': (np.array([3]), np.array([2, 4, 8]), np.array([5, 7])),
                'n_samples': 3,
                'lengths': np.array([1, 3, 2]),
                'max_length': 3,
            },
            [[3, np.nan, np.nan], [2, 4, 8], [5, 7, np.nan]],
        ),
    ],
)
def test_reshape_with_nan(params, arr_desired):
    arr_actual = _reshape_with_nan(**params)
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        ({'n_bins': None}, TypeError, "'n_bins' must be an integer."),
        (
            {'n_bins': 1},
            ValueError,
            "'n_bins' must be greater than or equal to 2 (got 1).",
        ),
        (
            {'n_bins': 0},
            ValueError,
            "'n_bins' must be greater than or equal to 2 (got 0).",
        ),
        (
            {'strategy': 'whoops'},
            ValueError,
            "'strategy' must be either 'uniform', 'quantile', 'normal' or 'kmeans' "
            "(got {}).".format('whoops'),
        ),
    ],
)
def test_parameter_check(params, error, err_msg):
    """Test parameter validation."""
    discretizer = KBinsDiscretizer(**params)
    with pytest.raises(error, match=re.escape(err_msg)):
        discretizer.transform(X)


def test_warning_smaller_n_bins():
    """Test that a warning is raised when n_bins will be smaller."""
    X_new = np.r_[np.zeros((1, n_timestamps)), X]
    discretizer = KBinsDiscretizer()
    warning_msg = (
        "Some quantiles are equal. The number of bins will be "
        f"smaller for sample {[0]}. Consider decreasing the number "
        "of bins or removing these samples."
    )
    with pytest.warns(UserWarning, match=re.escape(warning_msg)):
        discretizer._compute_bins(X_new, n_samples + 1, n_bins=5, strategy='quantile')


def test_quantile_bins_are_invariant_to_positive_rescaling():
    series = np.arange(8, dtype=np.float64)
    X = np.vstack((series, series * 1e-10))
    arr_actual = KBinsDiscretizer(n_bins=4, strategy='quantile').fit_transform(X)
    np.testing.assert_array_equal(arr_actual, [[0, 0, 1, 1, 2, 2, 3, 3]] * 2)


def test_kmeans_bins_are_invariant_to_positive_rescaling():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 100))
    discretizer = KBinsDiscretizer(n_bins=5, strategy='kmeans')
    arr_actual = discretizer.fit_transform(X)
    arr_rescaled = discretizer.fit_transform(X * 1e-9)
    np.testing.assert_array_equal(arr_actual, arr_rescaled)


@pytest.mark.parametrize(
    'params, X, arr_desired',
    [
        (
            {'n_bins': 10, 'strategy': 'quantile'},
            X,
            [list(range(10))] * n_samples,
        ),
        (
            {'n_bins': 10, 'strategy': 'uniform'},
            X,
            [list(range(10))] * n_samples,
        ),
        (
            {'n_bins': 5, 'strategy': 'quantile'},
            X,
            [np.repeat(np.arange(5), 2)] * n_samples,
        ),
        (
            {'n_bins': 5, 'strategy': 'uniform'},
            X,
            [np.repeat(np.arange(5), 2)] * n_samples,
        ),
        ({'n_bins': 3, 'strategy': 'normal'}, [[-0.5, 0, 0.5]], [[0, 1, 2]]),
        (
            {'n_bins': 2, 'strategy': 'kmeans'},
            [[0.0, 0.1, 0.2, 10.0, 10.1, 10.2]],
            [[0, 0, 0, 1, 1, 1]],
        ),
        (
            {'n_bins': 3, 'strategy': 'kmeans'},
            [[0.0, 0.1, 0.2, 10.0, 10.1, 10.2], [0.0, 5.0, 6.0, 7.0, 20.0, 21.0]],
            [[0, 1, 1, 2, 2, 2], [0, 1, 1, 1, 2, 2]],
        ),
    ],
)
def test_actual_results(params, X, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = KBinsDiscretizer(**params).fit_transform(X)
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


def test_kmeans_warning_smaller_n_bins():
    """Test that equal k-means centers warn like equal quantiles do."""
    X_const = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 10.0]])
    discretizer = KBinsDiscretizer(n_bins=3, strategy='kmeans')
    with pytest.warns(UserWarning, match='Some k-means centers are equal'):
        arr_actual = discretizer.transform(X_const)
    np.testing.assert_array_equal(arr_actual, [[0, 0, 0, 0], [0, 1, 1, 2]])


@pytest.mark.parametrize('n_bins', range(2, 27))
def test_quantile_edges_equal_to_values(n_bins):
    """A value that is equal to a quantile is always in the lower bin."""
    discretizer = KBinsDiscretizer(n_bins=n_bins, strategy='quantile')
    for n_steps in range(n_bins, 10 * n_bins):
        idx = np.arange(n_steps + 1)
        # Bin k contains the ranks in (k * n_steps / n_bins, ...]
        expected = np.maximum(-(-idx * n_bins // n_steps) - 1, 0)
        actual = discretizer.transform(idx[None, :].astype('float64'))
        np.testing.assert_array_equal(actual, [expected])


def test_quantile_split_between_adjacent_values():
    """Rounding the midpoint up must not put both values in the lower bin."""
    upper = 1.0 + 2 * np.spacing(1.0)
    lower = np.nextafter(upper, 0.0)
    X = np.array([[upper, lower], [1.0, 3.0]])
    actual = KBinsDiscretizer(n_bins=2, strategy='quantile').transform(X)
    np.testing.assert_array_equal(actual, [[1, 0], [0, 1]])
