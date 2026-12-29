"""Testing for Discrete Fourier Transform."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re

import numpy as np
import pytest
from sklearn.feature_selection import f_classif

from pyts.approximation import DiscreteFourierTransform

rng = np.random.RandomState(42)
n_samples, n_timestamps = 5, 8
X_even = rng.randn(n_samples, n_timestamps)
X_odd = X_even[:, :-1]
y = rng.randint(2, size=n_samples)


def _compute_expected_results(
    X,
    y=None,
    n_coefs=None,
    drop_sum=False,
    anova=False,
    norm_mean=False,
    norm_std=False,
):
    """Compute the expected results."""
    # A copy, so that the shared test data are not modified in place.
    X = np.array(X, dtype=np.float64)
    n_samples, n_timestamps = X.shape
    if norm_mean:
        X -= X.mean(axis=1)[:, None]
    if norm_std:
        X /= X.std(axis=1)[:, None]
    X_fft = np.fft.rfft(X)
    if norm_mean:
        X_fft[:, 0] = 0
    X_fft = np.vstack([np.real(X_fft), np.imag(X_fft)])
    if n_timestamps % 2 == 0:
        X_fft = X_fft.reshape(n_samples, n_timestamps + 2, order='F')
        X_fft = np.c_[X_fft[:, 0], X_fft[:, 2:-1]]
    else:
        X_fft = X_fft.reshape(n_samples, n_timestamps + 1, order='F')
        X_fft = np.c_[X_fft[:, 0], X_fft[:, 2:]]
    if drop_sum:
        X_fft = X_fft[:, 1:]
    if n_coefs is None:
        return X_fft
    else:
        if anova:
            _, p = f_classif(X_fft, y)
            support = np.argsort(p)[:n_coefs]
            return X_fft[:, support]
        else:
            return X_fft[:, :n_coefs]


@pytest.mark.parametrize(
    'params, X, error, err_msg',
    [
        (
            {'n_coefs': '3'},
            X_even,
            TypeError,
            "'n_coefs' must be None, an integer or a float.",
        ),
        (
            {'n_coefs': 0},
            X_even,
            ValueError,
            "If 'n_coefs' is an integer, it must be greater than or equal to 1 and "
            "lower than or equal to n_timestamps if 'drop_sum=False'.",
        ),
        (
            {'n_coefs': 8, 'drop_sum': True},
            X_even,
            ValueError,
            "If 'n_coefs' is an integer, it must be greater than or equal to 1 and "
            "lower than or equal to (n_timestamps - 1) if 'drop_sum=True'.",
        ),
        (
            {'n_coefs': 2.0},
            X_even,
            ValueError,
            (
                "If 'n_coefs' is a float, it must be greater than 0 and lower than or "
                "equal to 1."
            ),
        ),
        (
            {'anova': True, 'n_coefs': 2},
            np.zeros_like(X_even),
            ValueError,
            (
                "All the Fourier coefficients are constant. Your input data is weirdly "
                "homogeneous."
            ),
        ),
        (
            {'anova': True, 'n_coefs': 2, 'drop_sum': True},
            np.arange(100).reshape(5, 20),
            ValueError,
            (
                "All the Fourier coefficients are constant. Your input data is weirdly "
                "homogeneous."
            ),
        ),
    ],
)
def test_parameter_check(params, X, error, err_msg):
    """Test parameter validation."""
    dft = DiscreteFourierTransform(**params)
    with pytest.raises(error, match=re.escape(err_msg)):
        dft.fit(X, y)


@pytest.mark.parametrize(
    'params, X, n_non_zeros',
    [
        ({'n_coefs': 3}, np.arange(100).reshape(5, 20), 1),
        ({'n_coefs': 4}, np.arange(100).reshape(5, 20), 1),
        ({'n_coefs': 5}, np.arange(100).reshape(5, 20), 1),
    ],
)
def test_parameter_check_anova_warning(params, X, n_non_zeros):
    dft = DiscreteFourierTransform(**params, anova=True)
    msg = (
        "The number of non constant Fourier coefficients \\({}\\) "
        "is lower than the number of coefficients to keep \\({}\\). "
        "The number of coefficients to keep is truncated to {}."
    ).format(n_non_zeros, params['n_coefs'], n_non_zeros)
    with pytest.warns(UserWarning, match=msg):
        dft.fit(X, np.random.randint(2, size=X.shape[0]))


@pytest.mark.parametrize('X', [X_even, X_odd])
@pytest.mark.parametrize(
    'params',
    [
        ({}),
        ({'n_coefs': 3}),
        ({'drop_sum': True}),
        ({'anova': True}),
        ({'norm_mean': True}),
        ({'norm_std': True}),
        ({'norm_mean': True, 'norm_std': True}),
        ({'n_coefs': 2, 'drop_sum': True, 'anova': True}),
    ],
)
def test_actual_results(X, params):
    """Test that the actual results are the expected ones."""
    arr_actual = DiscreteFourierTransform(**params).fit_transform(X, y)
    arr_desired = _compute_expected_results(X, y, **params)
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize('X', [X_even, X_odd])
@pytest.mark.parametrize(
    'params',
    [
        ({}),
        ({'n_coefs': 3}),
        ({'n_coefs': 0.5}),
        ({'n_coefs': 0.5, 'drop_sum': True}),
        ({'drop_sum': True}),
        ({'anova': True}),
        ({'norm_mean': True}),
        ({'norm_std': True}),
        ({'norm_mean': True, 'norm_std': True}),
        ({'n_coefs': 2, 'drop_sum': True, 'anova': True}),
    ],
)
def test_fit_transform(X, params):
    """Test that fit and transform yield the same results as fit_transform."""
    arr_1 = DiscreteFourierTransform(**params).fit(X, y).transform(X)
    arr_2 = DiscreteFourierTransform(**params).fit_transform(X, y)
    np.testing.assert_array_equal(arr_1, arr_2)


@pytest.mark.parametrize('X', [X_even, X_odd])
@pytest.mark.parametrize('anova', [False, True])
def test_norm_mean_first_coefficient_is_zero(X, anova):
    """The sum of a centered series is exactly zero, not rounding noise."""
    X_shifted = 1e3 + np.arange(X.size).reshape(X.shape) ** 1.5
    dft = DiscreteFourierTransform(norm_mean=True, anova=anova)
    if anova:
        # Constant coefficients are discarded even if all are kept.
        with pytest.warns(UserWarning, match="truncated"):
            dft.fit(X_shifted, y)
        assert 0 not in dft.support_
    else:
        X_new = dft.fit_transform(X_shifted, y)
        np.testing.assert_array_equal(X_new[:, 0], 0)
        np.testing.assert_array_equal(dft.transform(X_shifted)[:, 0], 0)


def test_anova_underflow():
    """Select the stronger coefficient even when both p-values round to zero."""
    labels = np.repeat([-1, 1], 512)
    noise = np.tile([-1, 1], 512)
    # The sum and difference are 2 * labels + noise and 4 * labels + noise.
    # With equal within-class variance, the latter has four times the F score.
    X = np.column_stack((3 * labels + noise, -labels))
    dft = DiscreteFourierTransform(n_coefs=1, anova=True)

    dft.fit(X, labels)
    np.testing.assert_array_equal(dft.support_, [1])
    transformed = dft.fit_transform(X, labels)
    np.testing.assert_array_equal(transformed[:, 0], 4 * labels + noise)
