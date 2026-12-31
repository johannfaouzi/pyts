"""Testing for Multiple Coefficient Binning."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re

import numpy as np
import pytest

from pyts.approximation import MultipleCoefficientBinning, SymbolicFourierApproximation
from pyts.approximation._mcb import _digitize, _uniform_bins

X = np.arange(30).reshape(10, 3)
y = [0, 0, 0, 1, 1, 2, 1, 0, 0, 2]


@pytest.mark.parametrize(
    'timestamp_min, timestamp_max, n_bins, arr_desired',
    [
        (np.arange(5), np.arange(2, 7), 2, np.arange(1, 6).reshape(5, 1)),
        (
            [4, 8, -2, 2],
            [8, 20, 2, 10],
            4,
            [[5, 6, 7], [11, 14, 17], [-1, 0, 1], [4, 6, 8]],
        ),
        (
            [0, 10, 10],
            [12, 28, 70],
            6,
            [[2, 4, 6, 8, 10], [13, 16, 19, 22, 25], [20, 30, 40, 50, 60]],
        ),
    ],
)
def test_uniform_bins(timestamp_min, timestamp_max, n_bins, arr_desired):
    """Test that the actual results are the expected ones."""
    timestamp_min = np.asarray(timestamp_min)
    timestamp_max = np.asarray(timestamp_max)
    n_timestamps = timestamp_min.size
    arr_actual = _uniform_bins(timestamp_min, timestamp_max, n_timestamps, n_bins)
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    'X, bins, arr_desired',
    [
        (
            [[0, 1], [0.2, 0.8], [0.4, 0.6], [0.6, 0.4], [0.8, 0.2], [1, 0]],
            [0.2, 0.4, 0.6, 0.8],
            [[0, 4], [0, 3], [1, 2], [2, 1], [3, 0], [4, 0]],
        ),
        (
            [[0, 1], [0.4, 1.8], [0.4, 1.6], [0.6, 1.4], [0.2, 1.2], [1, 2]],
            [0.2, 0.4, 0.6, 0.8],
            [[0, 4], [1, 4], [1, 4], [2, 4], [0, 4], [4, 4]],
        ),
        (
            [[0, 1], [0.4, 1.8], [0.4, 1.6], [0.6, 1.4], [0.2, 1.2], [1, 2]],
            [[0.2, 0.4, 0.6, 0.8], [0.2, 0.4, 0.6, 0.8]],
            [[0, 4], [1, 4], [1, 4], [2, 4], [0, 4], [4, 4]],
        ),
        (
            [[0, 1], [0.4, 1.8], [0.4, 1.6], [0.6, 1.4], [0.2, 1.2], [1, 2]],
            [[0.2, 0.4, 0.6, 0.8], [0.2, 1.4, 1.6, 2.8]],
            [[0, 1], [1, 3], [1, 2], [2, 1], [0, 1], [4, 3]],
        ),
    ],
)
def test_digitize(X, bins, arr_desired):
    """Test that the actual results are the expected ones."""
    X = np.asarray(X)
    bins = np.asarray(bins)
    arr_actual = _digitize(X, bins)
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        ({'n_bins': '3'}, TypeError, "'n_bins' must be an integer."),
        (
            {'alphabet': 'whoops'},
            TypeError,
            "'alphabet' must be None, 'ordinal' or array-like with shape (n_bins,) "
            "(got {})".format('whoops'),
        ),
        (
            {'n_bins': 1},
            ValueError,
            "'n_bins' must be greater than or equal to 2 and lower than "
            "or equal to min(n_samples, 26) (got 1).",
        ),
        (
            {'n_bins': 15},
            ValueError,
            "'n_bins' must be greater than or equal to 2 and lower than "
            "or equal to min(n_samples, 26) (got 15).",
        ),
        (
            {'strategy': 'whoops'},
            ValueError,
            "'strategy' must be either 'uniform', 'quantile', 'normal' or 'entropy' "
            "(got {})".format('whoops'),
        ),
        (
            {'alphabet': ['a', 'b', 'c']},
            ValueError,
            "If 'alphabet' is array-like, its shape must be equal to (n_bins,).",
        ),
    ],
)
def test_parameter_check(params, error, err_msg):
    """Test parameter validation."""
    mcb = MultipleCoefficientBinning(**params)
    with pytest.raises(error, match=re.escape(err_msg)):
        mcb.fit(X, y)


def test_constant_sample():
    """Test that a ValueError is raised with a constant sample."""
    discretizer = MultipleCoefficientBinning()
    msg_error = "At least one timestamp is constant."
    with pytest.raises(ValueError, match=msg_error):
        discretizer.fit_transform(np.ones((10, 15)))


def test_consistent_length():
    """Test that a ValueError is raised with a constant sample."""
    msg_error = (
        "The number of timestamps in X must be the same as "
        "the number of timestamps when `fit` was called "
        f"({3} != {1})."
    )
    mcb = MultipleCoefficientBinning()
    mcb.fit(X, y)
    with pytest.raises(ValueError, match=re.escape(msg_error)):
        mcb.transform(X[:, :1])


def test_identical_bin_edges():
    """Test that an error is raised when two consecutive bins are equal."""
    msg_error = (
        "At least two consecutive quantiles are equal. "
        "Consider trying with a smaller number of bins or "
        "removing timestamps with low variation."
    )
    mcb = MultipleCoefficientBinning(n_bins=6, strategy='quantile')
    with pytest.raises(ValueError, match=msg_error):
        mcb.fit(np.r_[np.zeros((4, 2)), np.ones((4, 2))])


@pytest.mark.parametrize('n_bins', [2, 3, 4])
@pytest.mark.parametrize(
    'X',
    [
        np.tile(np.arange(8), (2, 1)).T,
        np.column_stack((np.arange(8), np.arange(8)[::-1])),
        np.column_stack((np.arange(8), 2 * np.arange(8) - 3.5)),
        np.column_stack((np.arange(8), np.arange(8) + 10)),
        np.arange(8)[:, None],
    ],
)
def test_quantiles_are_checked_within_timestamps(X, n_bins):
    """Equal bin edges across timestamps do not create empty bins."""
    expected_edges = np.percentile(X, np.linspace(0, 100, n_bins + 1)[1:-1], axis=0).T
    expected = np.column_stack(
        [np.digitize(X[:, i], expected_edges[i], right=True) for i in range(X.shape[1])]
    )
    mcb = MultipleCoefficientBinning(n_bins=n_bins, alphabet='ordinal')
    actual = mcb.fit_transform(X)
    np.testing.assert_allclose(mcb.bin_edges_, expected_edges)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('n_bins', [3, 4])
@pytest.mark.parametrize(
    'X',
    [
        np.array([0, 0, 0, 0, 0, 0, 1, 2])[:, None],
        np.column_stack(([0, 0, 0, 0, 0, 0, 1, 2], np.arange(8) + 10)),
        np.column_stack((np.arange(8) + 10, [0, 0, 0, 0, 0, 0, 1, 2])),
        np.tile([0, 0, 0, 0, 0, 0, 1, 2], (2, 1)).T,
    ],
)
def test_repeated_quantiles_in_each_timestamp(X, n_bins):
    """Reject an empty bin even in a single or non-first timestamp."""
    mcb = MultipleCoefficientBinning(n_bins=n_bins)
    with pytest.raises(
        ValueError, match='At least two consecutive quantiles are equal'
    ):
        mcb.fit(X)


@pytest.mark.parametrize('n_bins', [2, 4])
def test_sfa_with_equal_quantile_distributions(n_bins):
    """Distinct Fourier coefficients may share a non-degenerate distribution."""
    X = np.column_stack((np.arange(8), np.zeros(8)))
    sfa = SymbolicFourierApproximation(
        n_coefs=2, n_bins=n_bins, strategy='quantile', alphabet='ordinal'
    )
    expected = np.tile(np.repeat(np.arange(n_bins), 8 // n_bins), (2, 1)).T
    np.testing.assert_array_equal(sfa.fit_transform(X), expected)


def test_y_none_entropy():
    """Test that an error is raised when y is None and 'entropy' is used."""
    msg_error = "y cannot be None if strategy='entropy'."
    mcb = MultipleCoefficientBinning(n_bins=2, strategy='entropy')
    with pytest.raises(ValueError, match=msg_error):
        mcb.fit(X, None)


def test_high_n_bins_entropy():
    """Test that an error is raised when 'n_bins' is too large."""
    msg_error = (
        f"The number of bins is too high for timestamp {0}. "
        "Consider trying with a smaller number of bins or "
        "removing this timestamp."
    )
    mcb = MultipleCoefficientBinning(n_bins=9, strategy='entropy')
    with pytest.raises(ValueError, match=msg_error):
        mcb.fit(X, y)


@pytest.mark.parametrize(
    'params, X, y, arr_desired',
    [
        (
            {},
            X,
            None,
            np.asarray([['a', 'a', 'a', 'b', 'b', 'c', 'c', 'd', 'd', 'd']] * 3).T,
        ),
        (
            {'strategy': 'uniform'},
            X,
            None,
            np.asarray([['a', 'a', 'a', 'b', 'b', 'c', 'c', 'd', 'd', 'd']] * 3).T,
        ),
        (
            {'alphabet': 'ordinal'},
            X,
            None,
            np.asarray([[0, 0, 0, 1, 1, 2, 2, 3, 3, 3]] * 3).T,
        ),
        (
            {'n_bins': 10, 'strategy': 'quantile', 'alphabet': 'ordinal'},
            X,
            None,
            np.asarray([np.arange(10)] * 3).T,
        ),
        (
            {'n_bins': 10, 'strategy': 'uniform', 'alphabet': 'ordinal'},
            X,
            None,
            np.asarray([np.arange(10)] * 3).T,
        ),
        (
            {'n_bins': 5, 'strategy': 'quantile', 'alphabet': 'ordinal'},
            X,
            None,
            np.asarray([np.repeat(np.arange(5), 2)] * 3).T,
        ),
        (
            {'n_bins': 5, 'strategy': 'uniform', 'alphabet': 'ordinal'},
            X,
            None,
            np.asarray([np.repeat(np.arange(5), 2)] * 3).T,
        ),
        (
            {'n_bins': 3, 'strategy': 'normal'},
            [[-0.5], [0], [0.5]],
            None,
            [['a'], ['b'], ['c']],
        ),
        (
            {'n_bins': 6, 'strategy': 'entropy'},
            X,
            y,
            np.asarray([['a', 'a', 'a', 'b', 'b', 'c', 'd', 'e', 'e', 'f']] * 3).T,
        ),
        (
            {'n_bins': 6, 'strategy': 'entropy', 'alphabet': 'ordinal'},
            X,
            y,
            np.asarray([[0, 0, 0, 1, 1, 2, 3, 4, 4, 5]] * 3).T,
        ),
    ],
)
def test_actual_results(params, X, y, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = MultipleCoefficientBinning(**params).fit_transform(X, y)
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize(
    'params',
    [
        ({}),
        ({'strategy': 'uniform'}),
        ({'alphabet': 'ordinal'}),
        ({'n_bins': 10, 'strategy': 'quantile', 'alphabet': 'ordinal'}),
        ({'n_bins': 5, 'strategy': 'quantile', 'alphabet': 'ordinal'}),
        ({'n_bins': 5, 'strategy': 'normal'}),
        ({'n_bins': 6, 'strategy': 'entropy'}),
        ({'n_bins': 6, 'strategy': 'entropy', 'alphabet': 'ordinal'}),
    ],
)
def test_fit_transform(params):
    """Test that fit and transform yield the same results as fit_transform."""
    arr_1 = MultipleCoefficientBinning(**params).fit(X, y).transform(X)
    arr_2 = MultipleCoefficientBinning(**params).fit_transform(X, y)
    np.testing.assert_array_equal(arr_1, arr_2)


@pytest.mark.parametrize(
    'scale, offset', [(1e-10, 0.0), (1e-7, 0.0), (1.0, 1e6), (1e8, 0.0)]
)
def test_entropy_bins_invariant_to_scale_and_offset(scale, offset):
    """The 'entropy' bins do not depend on the scale and offset of the data.

    scikit-learn's decision trees convert the data to float32 and ignore
    features whose range is below 1e-7: very small values could not be split,
    and large offsets merged distinct values.
    """
    rng = np.random.RandomState(42)
    X_ent = rng.randn(60, 4)
    y_ent = np.repeat([0, 1, 2], 20)
    X_ent[y_ent == 1] += 1.5
    X_ent[y_ent == 2] += 3
    mcb = MultipleCoefficientBinning(n_bins=3, strategy='entropy')
    arr_desired = mcb.fit_transform(X_ent, y_ent)
    bin_edges_desired = mcb.bin_edges_

    mcb_scaled = MultipleCoefficientBinning(n_bins=3, strategy='entropy')
    arr_actual = mcb_scaled.fit_transform(X_ent * scale + offset, y_ent)
    np.testing.assert_array_equal(arr_actual, arr_desired)
    np.testing.assert_allclose(
        mcb_scaled.bin_edges_, bin_edges_desired * scale + offset, rtol=1e-12
    )


def test_entropy_bins_are_midpoints():
    """Each 'entropy' bin edge lies halfway between two consecutive values."""
    X_mid = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    y_mid = np.array([0, 0, 0, 1, 1, 1])
    mcb = MultipleCoefficientBinning(n_bins=2, strategy='entropy').fit(X_mid, y_mid)
    np.testing.assert_allclose(mcb.bin_edges_, [[6.0]])


@pytest.mark.parametrize(
    'values',
    [
        1.0 + np.arange(3) * np.spacing(1.0),
        [1.0e308, 1.2e308, 1.4e308],
        [-1.4e308, -1.2e308, -1.0e308],
        [-1.4e308, 0.0, 1.4e308],
    ],
)
def test_entropy_edges_preserve_tree_splits(values):
    """Each right-closed bin must keep the split learned on ranks."""
    X = np.asarray(values)[:, None]
    mcb = MultipleCoefficientBinning(n_bins=3, strategy='entropy', alphabet='ordinal')
    with np.errstate(over='raise'):
        symbols = mcb.fit_transform(X, [0, 1, 2])
    np.testing.assert_array_equal(symbols[:, 0], [0, 1, 2])
    assert np.all(X[:-1, 0] <= mcb.bin_edges_[0])
    assert np.all(mcb.bin_edges_[0] < X[1:, 0])


def test_quantile_edges_equal_to_values():
    """A value that is equal to a quantile is always in the lower bin."""
    X = np.arange(10.0)[:, None]
    mcb = MultipleCoefficientBinning(n_bins=9, strategy='quantile', alphabet='ordinal')
    expected = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    np.testing.assert_array_equal(mcb.fit_transform(X)[:, 0], expected)


def test_quantile_edges_across_large_finite_values():
    """Both interpolated and exact ranks can span more than float64 allows."""
    X = np.array([[-1e308], [-9.5e307], [9.5e307], [1e308]])
    mcb = MultipleCoefficientBinning(n_bins=2, strategy='quantile', alphabet='ordinal')
    with np.errstate(over='raise', invalid='raise'):
        np.testing.assert_array_equal(mcb.fit_transform(X)[:, 0], [0, 0, 1, 1])
        np.testing.assert_array_equal(mcb.bin_edges_, [[0.0]])

        mcb.set_params(n_bins=3)
        np.testing.assert_array_equal(mcb.fit_transform(X)[:, 0], [0, 0, 1, 2])
        np.testing.assert_array_equal(mcb.bin_edges_, [[-9.5e307, 9.5e307]])
