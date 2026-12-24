"""Testing for Dynamic Time Warping and its variants."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re
from math import sqrt

import numpy as np
import pytest
from numba import njit

from pyts.metrics import (
    dtw,
    itakura_parallelogram,
    sakoe_chiba_band,
    show_options,
)
from pyts.metrics._dtw import (
    _absolute,
    _blurred_path_region,
    _check_input_dtw,
    _check_region,
    _dtw_classic,
    _dtw_fast,
    _dtw_itakura,
    _dtw_multiscale,
    _dtw_region,
    _dtw_sakoechiba,
    _fast_region,
    _multiscale_region,
    _return_path,
    _return_results,
    _square,
    accumulated_cost_matrix,
    cost_matrix,
)

x = np.array([0, 1, 2])
y = np.array([2, 0, 1])

x_long = np.array([0, 1, 2, 4, 2, 0])
y_long = np.array([2, 0, 1, 3, 0, 1])

params_return = {
    'return_cost': True,
    'return_accumulated': True,
    'return_path': True,
}


@njit
def power_four(x, y):
    """Power four function with a njit decorator."""
    return (x - y) ** 4


@pytest.mark.parametrize(
    'x, y, scalar_desired', [(1, 2, 1), (1, 3, 4), (3, 1, 4), (5, 2, 9)]
)
def test_square(x, y, scalar_desired):
    """Test that the actual results are the expected ones."""
    assert _square(x, y) == scalar_desired


@pytest.mark.parametrize(
    'x, y, scalar_desired', [(1, 2, 1), (1, 3, 2), (3, 1, 2), (5, 2, 3)]
)
def test_absolute(x, y, scalar_desired):
    """Test that the actual results are the expected ones."""
    assert _absolute(x, y) == scalar_desired


@pytest.mark.parametrize(
    'params, err_msg',
    [
        (
            {
                'x': x[:, None],
                'y': y,
                'precomputed_cost': None,
                'dist': 'squared',
                'method': 'classic',
            },
            "'x' must be a one-dimensional array.",
        ),
        (
            {
                'x': x,
                'y': y[:, None],
                'precomputed_cost': None,
                'dist': 'squared',
                'method': 'classic',
            },
            "'y' must be a one-dimensional array.",
        ),
        (
            {
                'x': x,
                'y': y,
                'precomputed_cost': None,
                'dist': 'precomputed',
                'method': 'fast',
            },
            "cannot be used with a precomputed cost",
        ),
    ],
)
def test_check_input_dtw(params, err_msg):
    """Test parameter validation."""
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        _check_input_dtw(**params)


@pytest.mark.parametrize(
    'params, err_msg',
    [
        (
            {'dist': 'who'},
            "'dist' must be either 'square', 'absolute' or callable (got who).",
        ),
        ({'dist': lambda x: x}, "Calling dist(1, 1) did not work."),
        (
            {'dist': lambda x, y: str(x) + str(y)},
            "Calling dist(1, 1) did not return a float or an integer.",
        ),
        (
            {'region': [[1, 1]]},
            "The shape of 'region' must be equal to (2, n_timestamps_1) (got (1, 2)).",
        ),
    ],
)
def test_parameter_check_cost_matrix(params, err_msg):
    """Test parameter validation."""
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        cost_matrix(x, y, **params)


@pytest.mark.parametrize(
    'params, arr_desired',
    [
        ({}, [[4, 0, 1], [1, 1, 0], [0, 4, 1]]),
        ({'dist': 'absolute'}, [[2, 0, 1], [1, 1, 0], [0, 2, 1]]),
        ({'dist': power_four}, [[16, 0, 1], [1, 1, 0], [0, 16, 1]]),
        (
            {'region': [[0, 0, 1], [2, 3, 3]]},
            [[4, 0, np.inf], [1, 1, 0], [np.inf, 4, 1]],
        ),
    ],
)
def test_actual_results_cost_matrix(params, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = cost_matrix(x, y, **params)
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    'params, err_msg',
    [
        (
            {'cost_mat': np.ones((4, 4)), 'region': [[1, 1]]},
            "The shape of 'region' must be equal to (2, n_timestamps_1) "
            f"(got {(1, 2)})",
        )
    ],
)
def test_parameter_check_accumulated_cost_matrix(params, err_msg):
    """Test parameter validation."""
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        accumulated_cost_matrix(**params)


@pytest.mark.parametrize(
    'params, arr_desired',
    [
        (
            {'cost_mat': [[0, 2, 5], [2, 1, 4], [5, 4, 5]]},
            [[0, 2, 7], [2, 1, 5], [7, 5, 6]],
        ),
        (
            {
                'cost_mat': [[0, 2, 5], [2, 1, 4], [5, 4, 5]],
                'region': [[0, 0, 1], [2, 3, 3]],
            },
            [[0, 2, np.inf], [2, 1, 5], [np.inf, 5, 6]],
        ),
    ],
)
def test_actual_results_accumulated_cost_matrix(params, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = accumulated_cost_matrix(**params)
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    'acc_cost_mat, arr_desired',
    [
        (
            np.asarray([[0, 2, 7], [2, 1, 5], [7, 5, 6]]),
            [[0, 1, 2], [0, 1, 2]],
        ),
        (
            np.asarray([[0, 0, 0], [2, 3, 1], [7, 5, 2]]),
            [[0, 0, 1, 2], [0, 1, 2, 2]],
        ),
        (
            np.asarray([[0, 0, np.inf], [2, 3, 1], [np.inf, 5, 2]]),
            [[0, 0, 1, 2], [0, 1, 2, 2]],
        ),
    ],
)
def test_actual_results_return_path(acc_cost_mat, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = _return_path(acc_cost_mat)
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize(
    'params, res_desired',
    [
        ({}, 2),
        ({'return_cost': True}, (2, [[2]])),
        ({'return_accumulated': True}, (2, [[3]])),
        ({'return_path': True}, (2, [[0], [0]])),
        (
            {'return_cost': True, 'return_accumulated': True},
            (2, [[2]], np.asarray([[3]])),
        ),
        ({'return_cost': True, 'return_path': True}, (2, [[2]], [[0], [0]])),
        (
            {'return_accumulated': True, 'return_path': True},
            (2, np.asarray([[3]]), [[0], [0]]),
        ),
        (
            {
                'return_cost': True,
                'return_accumulated': True,
                'return_path': True,
            },
            (2, [[2]], np.asarray([[3]]), [[0], [0]]),
        ),
    ],
)
def test_actual_results_return_results(params, res_desired):
    """Test that the actual results are the expected ones."""
    res_actual = _return_results(
        dtw_dist=2, cost_mat=[[2]], acc_cost_mat=np.asarray([[3]]), **params
    )
    if isinstance(res_desired, tuple):
        for actual, desired in zip(res_actual, res_desired, strict=False):
            np.testing.assert_allclose(actual, desired)
    else:
        np.testing.assert_allclose(res_actual, res_desired)


@pytest.mark.parametrize(
    'params, res_desired',
    [
        (
            {},
            {
                'cost_mat': [[4, 0, 1], [1, 1, 0], [0, 4, 1]],
                'acc_cost_mat': [[4, 4, 5], [5, 5, 4], [5, 9, 5]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': sqrt(5),
            },
        ),
        (
            {'dist': 'absolute'},
            {
                'cost_mat': [[2, 0, 1], [1, 1, 0], [0, 2, 1]],
                'acc_cost_mat': [[2, 2, 3], [3, 3, 2], [3, 5, 3]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': 3,
            },
        ),
    ],
)
def test_actual_results_dtw_classic(params, res_desired):
    """Test that the actual results are the expected ones."""
    (dtw_actual, cost_mat_actual, acc_cost_mat_actual, path_actual) = _dtw_classic(
        x, y, **params_return, **params
    )
    np.testing.assert_allclose(cost_mat_actual, res_desired['cost_mat'])
    np.testing.assert_allclose(dtw_actual, res_desired['dtw'])
    np.testing.assert_allclose(path_actual, res_desired['path'])
    np.testing.assert_allclose(acc_cost_mat_actual, res_desired['acc_cost_mat'])


@pytest.mark.parametrize(
    'params, err_msg',
    [
        (
            {'region': [[1, 1]]},
            "The shape of 'region' must be equal to (2, n_timestamps_1)",
        )
    ],
)
def test_parameter_check_dtw_region(params, err_msg):
    """Test parameter validation."""
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        _dtw_region(x, y, **params)


@pytest.mark.parametrize(
    'params, res_desired',
    [
        (
            {},
            {
                'cost_mat': [[4, 0, 1], [1, 1, 0], [0, 4, 1]],
                'acc_cost_mat': [[4, 4, 5], [5, 5, 4], [5, 9, 5]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': sqrt(5),
            },
        ),
        (
            {'dist': 'absolute'},
            {
                'cost_mat': [[2, 0, 1], [1, 1, 0], [0, 2, 1]],
                'acc_cost_mat': [[2, 2, 3], [3, 3, 2], [3, 5, 3]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': 3,
            },
        ),
        (
            {'region': [[0, 0, 1], [2, 3, 3]]},
            {
                'cost_mat': [[4, 0, np.inf], [1, 1, 0], [np.inf, 4, 1]],
                'acc_cost_mat': [[4, 4, np.inf], [5, 5, 4], [np.inf, 9, 5]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': sqrt(5),
            },
        ),
        (
            {'dist': 'absolute', 'region': [[0, 0, 1], [2, 3, 3]]},
            {
                'cost_mat': [[2, 0, np.inf], [1, 1, 0], [np.inf, 2, 1]],
                'acc_cost_mat': [[2, 2, np.inf], [3, 3, 2], [np.inf, 5, 3]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': 3,
            },
        ),
    ],
)
def test_actual_results_dtw_region(params, res_desired):
    """Test that the actual results are the expected ones."""
    (dtw_actual, cost_mat_actual, acc_cost_mat_actual, path_actual) = _dtw_region(
        x, y, **params_return, **params
    )
    np.testing.assert_allclose(cost_mat_actual, res_desired['cost_mat'])
    np.testing.assert_allclose(dtw_actual, res_desired['dtw'])
    np.testing.assert_allclose(path_actual, res_desired['path'])
    np.testing.assert_allclose(acc_cost_mat_actual, res_desired['acc_cost_mat'])


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        (
            {'n_timestamps_1': '3.'},
            TypeError,
            "'n_timestamps_1' must be an integer.",
        ),
        (
            {'n_timestamps_1': 3, 'window_size': '0.5'},
            TypeError,
            "'window_size' must be an integer or a float.",
        ),
        (
            {'n_timestamps_1': 1},
            ValueError,
            "'n_timestamps_1' must be an integer greater than or equal to 2.",
        ),
        (
            {'n_timestamps_1': 10, 'window_size': 3.0},
            ValueError,
            "The given 'window_size' is a float, "
            "it must be between "
            "0. and 1. To set the size of the sakoe-chiba "
            "manually, 'window_size' must be an integer.",
        ),
        (
            {'n_timestamps_1': 10, 'window_size': 20},
            ValueError,
            "The given 'window_size' is an integer, it must "
            "be greater "
            "than or equal to 0 and lower than max('n_timestamps_1', "
            "'n_timestamps_2').",
        ),
        (
            {'n_timestamps_1': 10, 'window_size': "a"},
            TypeError,
            "'window_size' must be an integer or a float.",
        ),
    ],
)
def test_parameter_check_sakoe_chiba_band(params, error, err_msg):
    """Test parameter validation."""
    with pytest.raises(error, match=re.escape(err_msg)):
        sakoe_chiba_band(**params)


@pytest.mark.parametrize(
    'params, arr_desired',
    [
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 4, 'window_size': 2},
            [[0, 0, 0, 1], [3, 4, 4, 4]],
        ),
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 4, 'window_size': 0.5},
            [[0, 0, 0, 1], [3, 4, 4, 4]],
        ),
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 4, 'window_size': 3},
            [[0, 0, 0, 0], [4, 4, 4, 4]],
        ),
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 4, 'window_size': 1},
            [[0, 0, 1, 2], [2, 3, 4, 4]],
        ),
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 4, 'window_size': 0},
            [[0, 1, 2, 3], [1, 2, 3, 4]],
        ),
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 5, 'window_size': 2},
            [[0, 0, 1, 2], [3, 4, 5, 5]],
        ),
        (
            {'n_timestamps_1': 5, 'n_timestamps_2': 4, 'window_size': 2},
            [[0, 0, 0, 1, 2], [2, 3, 4, 4, 4]],
        ),
    ],
)
def test_actual_results_sakoe_chiba_band(params, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = sakoe_chiba_band(**params)
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    'params, res_desired',
    [
        (
            {'window_size': 2},
            {
                'cost_mat': [[4, 0, 1], [1, 1, 0], [0, 4, 1]],
                'acc_cost_mat': [[4, 4, 5], [5, 5, 4], [5, 9, 5]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': sqrt(5),
            },
        ),
        (
            {'window_size': 2, 'dist': 'absolute'},
            {
                'cost_mat': [[2, 0, 1], [1, 1, 0], [0, 2, 1]],
                'acc_cost_mat': [[2, 2, 3], [3, 3, 2], [3, 5, 3]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': 3,
            },
        ),
        (
            {'window_size': 1},
            {
                'cost_mat': [[4, 0, np.inf], [1, 1, 0], [np.inf, 4, 1]],
                'acc_cost_mat': [[4, 4, np.inf], [5, 5, 4], [np.inf, 9, 5]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': sqrt(5),
            },
        ),
        (
            {'window_size': 1, 'dist': 'absolute'},
            {
                'cost_mat': [[2, 0, np.inf], [1, 1, 0], [np.inf, 2, 1]],
                'acc_cost_mat': [[2, 2, np.inf], [3, 3, 2], [np.inf, 5, 3]],
                'path': [[0, 0, 1, 2], [0, 1, 2, 2]],
                'dtw': 3,
            },
        ),
        (
            {'window_size': 0},
            {
                'cost_mat': [
                    [4, np.inf, np.inf],
                    [np.inf, 1, np.inf],
                    [np.inf, np.inf, 1],
                ],
                'acc_cost_mat': [
                    [4, np.inf, np.inf],
                    [np.inf, 5, np.inf],
                    [np.inf, np.inf, 6],
                ],
                'path': [[0, 1, 2], [0, 1, 2]],
                'dtw': sqrt(6),
            },
        ),
    ],
)
def test_actual_results_dtw_sakoechiba(params, res_desired):
    """Test that the actual results are the expected ones."""
    (dtw_actual, cost_mat_actual, acc_cost_mat_actual, path_actual) = _dtw_sakoechiba(
        x, y, **params_return, **params
    )
    np.testing.assert_allclose(cost_mat_actual, res_desired['cost_mat'])
    np.testing.assert_allclose(dtw_actual, res_desired['dtw'])
    np.testing.assert_allclose(path_actual, res_desired['path'])
    np.testing.assert_allclose(acc_cost_mat_actual, res_desired['acc_cost_mat'])


def _band_from_mask(mask):
    """Return the first and last (excluded) valid columns of each row."""
    return np.array([mask.argmax(axis=1), mask.shape[1] - mask[:, ::-1].argmax(axis=1)])


@pytest.mark.parametrize('n_timestamps_1, n_timestamps_2', [(203, 408), (408, 203)])
def test_sakoe_chiba_band_exact(n_timestamps_1, n_timestamps_2):
    """Test that the bounds are exact for long time series.

    The condition is checked with integers only, after multiplying it by the
    size of the shorter time series minus one.
    """
    window_size = 20
    i, j = np.ogrid[:n_timestamps_1, :n_timestamps_2]
    shortest = min(n_timestamps_1, n_timestamps_2) - 1
    gap = np.abs(i * (n_timestamps_2 - 1) - j * (n_timestamps_1 - 1))
    arr_desired = _band_from_mask(gap <= window_size * shortest)
    arr_actual = sakoe_chiba_band(n_timestamps_1, n_timestamps_2, window_size)
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize('n_timestamps', [23, 110, 150])
@pytest.mark.parametrize('max_slope', [1.6, 1.9, 2.0, 2.8])
def test_itakura_parallelogram_symmetric(n_timestamps, max_slope):
    """Test that both time series play the same role when they have equal lengths."""
    start, end = itakura_parallelogram(n_timestamps, max_slope=max_slope)
    j = np.arange(n_timestamps)
    mask = (start[:, None] <= j) & (j < end[:, None])
    np.testing.assert_array_equal(mask, mask.T)


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        (
            {'n_timestamps_1': '3'},
            TypeError,
            "'n_timestamps_1' must be an integer.",
        ),
        (
            {'n_timestamps_1': 10, 'n_timestamps_2': 10, 'max_slope': '3'},
            TypeError,
            "'max_slope' must be an integer or a float.",
        ),
        (
            {'n_timestamps_1': 1},
            ValueError,
            "'n_timestamps_1' must be an integer greater than or equal to 2.",
        ),
        (
            {'n_timestamps_1': 10, 'max_slope': 0.5},
            ValueError,
            "'max_slope' must be a number greater than or equal to 1.",
        ),
    ],
)
def test_parameter_check_itakura_parallelogram(params, error, err_msg):
    """Test parameter validation."""
    with pytest.raises(error, match=re.escape(err_msg)):
        itakura_parallelogram(**params)


@pytest.mark.parametrize(
    'params, arr_desired',
    [
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 4, 'max_slope': 2},
            [[0, 1, 1, 3], [1, 3, 3, 4]],
        ),
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 4, 'max_slope': 8},
            [[0, 1, 1, 3], [1, 3, 3, 4]],
        ),
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 4, 'max_slope': 1},
            [[0, 1, 2, 3], [1, 2, 3, 4]],
        ),
        (
            {'n_timestamps_1': 6, 'n_timestamps_2': 3, 'max_slope': 1},
            [[0, 1, 1, 1, 1, 2], [1, 2, 2, 2, 2, 3]],
        ),
        (
            {'n_timestamps_1': 4, 'n_timestamps_2': 6, 'max_slope': 1},
            [[0, 1, 3, 5], [1, 3, 5, 6]],
        ),
    ],
)
def test_actual_results_itakura_parallelogram(params, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = itakura_parallelogram(**params)
    np.testing.assert_allclose(arr_actual, arr_desired, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    'params, res_desired',
    [
        (
            {},
            {
                'cost_mat': [
                    [4, np.inf, np.inf],
                    [np.inf, 1, np.inf],
                    [np.inf, np.inf, 1],
                ],
                'acc_cost_mat': [
                    [4, np.inf, np.inf],
                    [np.inf, 5, np.inf],
                    [np.inf, np.inf, 6],
                ],
                'path': [[0, 1, 2], [0, 1, 2]],
                'dtw': sqrt(6),
            },
        ),
        (
            {'max_slope': 1, 'dist': 'absolute'},
            {
                'cost_mat': [
                    [2, np.inf, np.inf],
                    [np.inf, 1, np.inf],
                    [np.inf, np.inf, 1],
                ],
                'acc_cost_mat': [
                    [2, np.inf, np.inf],
                    [np.inf, 3, np.inf],
                    [np.inf, np.inf, 4],
                ],
                'path': [[0, 1, 2], [0, 1, 2]],
                'dtw': 4,
            },
        ),
        (
            {'max_slope': 8},
            {
                'cost_mat': [
                    [4, np.inf, np.inf],
                    [np.inf, 1, np.inf],
                    [np.inf, np.inf, 1],
                ],
                'acc_cost_mat': [
                    [4, np.inf, np.inf],
                    [np.inf, 5, np.inf],
                    [np.inf, np.inf, 6],
                ],
                'path': [[0, 1, 2], [0, 1, 2]],
                'dtw': sqrt(6),
            },
        ),
        (
            {'max_slope': 8, 'dist': 'absolute'},
            {
                'cost_mat': [
                    [2, np.inf, np.inf],
                    [np.inf, 1, np.inf],
                    [np.inf, np.inf, 1],
                ],
                'acc_cost_mat': [
                    [2, np.inf, np.inf],
                    [np.inf, 3, np.inf],
                    [np.inf, np.inf, 4],
                ],
                'path': [[0, 1, 2], [0, 1, 2]],
                'dtw': 4,
            },
        ),
    ],
)
def test_actual_results_dtw_itakura(params, res_desired):
    """Test that the actual results are the expected ones."""
    (dtw_actual, cost_mat_actual, acc_cost_mat_actual, path_actual) = _dtw_itakura(
        x, y, **params_return, **params
    )
    np.testing.assert_allclose(cost_mat_actual, res_desired['cost_mat'])
    np.testing.assert_allclose(dtw_actual, res_desired['dtw'])
    np.testing.assert_allclose(path_actual, res_desired['path'])
    np.testing.assert_allclose(acc_cost_mat_actual, res_desired['acc_cost_mat'])


@pytest.mark.parametrize(
    'params, arr_desired',
    [
        (
            {
                'n_timestamps_1': 6,
                'n_timestamps_2': 6,
                'resolution_level': 2,
                'n_timestamps_reduced_1': 3,
                'n_timestamps_reduced_2': 3,
                'path': np.asarray([[0, 0, 1, 2], [0, 1, 2, 2]]),
                'radius': 0,
            },
            [[0, 0, 4, 4, 4, 4], [4, 4, 6, 6, 6, 6]],
        ),
        (
            {
                'n_timestamps_1': 6,
                'n_timestamps_2': 6,
                'resolution_level': 2,
                'n_timestamps_reduced_1': 3,
                'n_timestamps_reduced_2': 3,
                'path': np.asarray([[0, 0, 1, 2], [0, 1, 2, 2]]),
                'radius': 1,
            },
            [[0, 0, 0, 0, 2, 2], [6, 6, 6, 6, 6, 6]],
        ),
        (
            {
                'n_timestamps_1': 6,
                'n_timestamps_2': 4,
                'resolution_level': 2,
                'n_timestamps_reduced_1': 2,
                'n_timestamps_reduced_2': 2,
                'path': np.asarray([[0, 0, 1, 2], [0, 1, 2, 2]]),
                'radius': 1,
            },
            [[0, 0, 0, 0], [4, 4, 4, 4]],
        ),
    ],
)
def test_actual_results_blurred_path_region(params, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = _blurred_path_region(**params)
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        ({'resolution': '3'}, TypeError, "'resolution' must be an integer."),
        ({'radius': '3'}, TypeError, "'radius' must be an integer."),
        (
            {'resolution': 0},
            ValueError,
            "'resolution' must be a positive integer.",
        ),
        (
            {'radius': -3},
            ValueError,
            "'radius' must be a non-negative integer.",
        ),
    ],
)
def test_parameter_check_dtw_multiscale(params, error, err_msg):
    """Test parameter validation."""
    with pytest.raises(error, match=re.escape(err_msg)):
        _dtw_multiscale(x, y, **params)


@pytest.mark.parametrize(
    'params, res_desired',
    [
        (
            {},
            {
                'cost_mat': [
                    [1, 4, np.inf, np.inf],
                    [0, 1, np.inf, np.inf],
                    [np.inf, np.inf, 1, 4],
                    [np.inf, np.inf, 0, 1],
                ],
                'acc_cost_mat': [
                    [1, 5, np.inf, np.inf],
                    [1, 2, np.inf, np.inf],
                    [np.inf, np.inf, 3, 7],
                    [np.inf, np.inf, 3, 4],
                ],
                'path': [[0, 1, 2, 3], [0, 1, 2, 3]],
                'dtw': 2,
            },
        ),
        (
            {'radius': 1},
            {
                'cost_mat': [
                    [1, 4, 9, 16],
                    [0, 1, 4, 9],
                    [1, 0, 1, 4],
                    [4, 1, 0, 1],
                ],
                'acc_cost_mat': [
                    [1, 5, 14, 30],
                    [1, 2, 6, 15],
                    [2, 1, 2, 6],
                    [6, 2, 1, 2],
                ],
                'path': [[0, 1, 2, 3, 3], [0, 0, 1, 2, 3]],
                'dtw': sqrt(2),
            },
        ),
        (
            {'radius': 2},
            {
                'cost_mat': [
                    [1, 4, 9, 16],
                    [0, 1, 4, 9],
                    [1, 0, 1, 4],
                    [4, 1, 0, 1],
                ],
                'acc_cost_mat': [
                    [1, 5, 14, 30],
                    [1, 2, 6, 15],
                    [2, 1, 2, 6],
                    [6, 2, 1, 2],
                ],
                'path': [[0, 1, 2, 3, 3], [0, 0, 1, 2, 3]],
                'dtw': sqrt(2),
            },
        ),
    ],
)
def test_actual_results_dtw_multiscale(params, res_desired):
    """Test that the actual results are the expected ones."""
    x = np.arange(4)
    y = np.arange(1, 5)

    (dtw_actual, cost_mat_actual, acc_cost_mat_actual, path_actual) = _dtw_multiscale(
        x, y, **params_return, **params
    )
    np.testing.assert_allclose(cost_mat_actual, res_desired['cost_mat'])
    np.testing.assert_allclose(dtw_actual, res_desired['dtw'])
    np.testing.assert_allclose(path_actual, res_desired['path'])
    np.testing.assert_allclose(acc_cost_mat_actual, res_desired['acc_cost_mat'])


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        ({'radius': '3'}, TypeError, "'radius' must be an integer."),
        (
            {'radius': -3},
            ValueError,
            "'radius' must be a non-negative integer.",
        ),
    ],
)
def test_parameter_check_dtw_fast(params, error, err_msg):
    """Test parameter validation."""
    with pytest.raises(error, match=re.escape(err_msg)):
        _dtw_fast(x, y, **params)


@pytest.mark.parametrize(
    'params, res_desired',
    [
        (
            {},
            {
                'cost_mat': [
                    [1, 4, np.inf, np.inf],
                    [0, 1, np.inf, np.inf],
                    [np.inf, np.inf, 1, 4],
                    [np.inf, np.inf, 0, 1],
                ],
                'acc_cost_mat': [
                    [1, 5, np.inf, np.inf],
                    [1, 2, np.inf, np.inf],
                    [np.inf, np.inf, 3, 7],
                    [np.inf, np.inf, 3, 4],
                ],
                'path': [[0, 1, 2, 3], [0, 1, 2, 3]],
                'dtw': 2,
            },
        ),
        (
            {'radius': 1},
            {
                'cost_mat': [
                    [1, 4, 9, 16],
                    [0, 1, 4, 9],
                    [1, 0, 1, 4],
                    [4, 1, 0, 1],
                ],
                'acc_cost_mat': [
                    [1, 5, 14, 30],
                    [1, 2, 6, 15],
                    [2, 1, 2, 6],
                    [6, 2, 1, 2],
                ],
                'path': [[0, 1, 2, 3, 3], [0, 0, 1, 2, 3]],
                'dtw': sqrt(2),
            },
        ),
        (
            {'radius': 2},
            {
                'cost_mat': [
                    [1, 4, 9, 16],
                    [0, 1, 4, 9],
                    [1, 0, 1, 4],
                    [4, 1, 0, 1],
                ],
                'acc_cost_mat': [
                    [1, 5, 14, 30],
                    [1, 2, 6, 15],
                    [2, 1, 2, 6],
                    [6, 2, 1, 2],
                ],
                'path': [[0, 1, 2, 3, 3], [0, 0, 1, 2, 3]],
                'dtw': sqrt(2),
            },
        ),
    ],
)
def test_actual_results_dtw_fast(params, res_desired):
    """Test that the actual results are the expected ones."""
    x = np.arange(4)
    y = np.arange(1, 5)

    (dtw_actual, cost_mat_actual, acc_cost_mat_actual, path_actual) = _dtw_fast(
        x, y, **params_return, **params
    )
    np.testing.assert_allclose(cost_mat_actual, res_desired['cost_mat'])
    np.testing.assert_allclose(dtw_actual, res_desired['dtw'])
    np.testing.assert_allclose(path_actual, res_desired['path'])
    np.testing.assert_allclose(acc_cost_mat_actual, res_desired['acc_cost_mat'])


@pytest.mark.parametrize(
    'params, err_msg',
    [
        (
            {'method': 'loop'},
            "'method' must be either 'classic', 'sakoechiba', 'itakura', "
            "'region', 'multiscale' or 'fast'.",
        )
    ],
)
def test_parameter_check_dtw(params, err_msg):
    """Test parameter validation."""
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        dtw(x, y, **params)


@pytest.mark.parametrize(
    'params, res_desired',
    [
        ({}, _dtw_classic(x, y, **params_return)),
        ({'method': 'sakoechiba'}, _dtw_sakoechiba(x, y, **params_return)),
        (
            {'method': 'sakoechiba', 'options': {'window_size': 0.5}},
            _dtw_sakoechiba(x, y, **params_return),
        ),
        ({'method': 'itakura'}, _dtw_itakura(x, y, **params_return)),
        (
            {'method': 'itakura', 'options': {'max_slope': 8}},
            _dtw_itakura(x, y, max_slope=8, **params_return),
        ),
        ({'method': 'multiscale'}, _dtw_multiscale(x, y, **params_return)),
        (
            {'method': 'multiscale', 'options': {'resolution': 1}},
            _dtw_multiscale(x, y, resolution=1, **params_return),
        ),
        (
            {'method': 'multiscale', 'options': {'radius': 2}},
            _dtw_multiscale(x, y, radius=2, **params_return),
        ),
        ({'method': 'fast'}, _dtw_fast(x, y, **params_return)),
        (
            {'method': 'fast', 'options': {'radius': 1}},
            _dtw_fast(x, y, radius=1, **params_return),
        ),
    ],
)
def test_actual_results_dtw(params, res_desired):
    """Test that the actual results are the expected ones."""
    (dtw_actual, cost_mat_actual, acc_cost_mat_actual, path_actual) = dtw(
        x, y, **params_return, **params
    )
    np.testing.assert_allclose(dtw_actual, res_desired[0])
    np.testing.assert_allclose(cost_mat_actual, res_desired[1])
    np.testing.assert_allclose(acc_cost_mat_actual, res_desired[2])
    np.testing.assert_allclose(path_actual, res_desired[3])


@pytest.mark.parametrize(
    'params, res_desired',
    [
        ({}, _dtw_classic(x_long, y, **params_return)),
        ({}, _dtw_classic(x_long, y, **params_return)),
        (
            {'method': 'sakoechiba'},
            _dtw_sakoechiba(x_long, y, **params_return),
        ),
        (
            {'method': 'sakoechiba', 'options': {'window_size': 0.5}},
            _dtw_sakoechiba(x_long, y, window_size=0.5, **params_return),
        ),
        ({'method': 'itakura'}, _dtw_itakura(x_long, y, **params_return)),
        (
            {'method': 'itakura', 'options': {'max_slope': 8}},
            _dtw_itakura(x_long, y, max_slope=8, **params_return),
        ),
        (
            {'method': 'multiscale'},
            _dtw_multiscale(x_long, y, **params_return),
        ),
        (
            {'method': 'multiscale', 'options': {'resolution': 1}},
            _dtw_multiscale(x_long, y, resolution=1, **params_return),
        ),
        (
            {'method': 'multiscale', 'options': {'radius': 2}},
            _dtw_multiscale(x_long, y, radius=2, **params_return),
        ),
        ({'method': 'fast'}, _dtw_fast(x_long, y, **params_return)),
        (
            {'method': 'fast', 'options': {'radius': 1}},
            _dtw_fast(x_long, y, radius=1, **params_return),
        ),
    ],
)
def test_actual_results_dtw_diff_lengths(params, res_desired):
    """Test that the actual results are the expected ones."""
    (dtw_actual, cost_mat_actual, acc_cost_mat_actual, path_actual) = dtw(
        x_long, y, **params_return, **params
    )
    np.testing.assert_allclose(dtw_actual, res_desired[0])
    np.testing.assert_allclose(cost_mat_actual, res_desired[1])
    np.testing.assert_allclose(acc_cost_mat_actual, res_desired[2])
    np.testing.assert_allclose(path_actual, res_desired[3])


@pytest.mark.parametrize(
    "region, n_timestamps_1, n_timestamps_2",
    [
        (np.array([[-3, 0, 1, 2, 10, 30], [0, 2, 4, 5, 10, 50]]), 4, 10),
        (np.array([[-3, 0, 1, 2, 10, 30], [0, 2, 4, 5, 10, 50]]), 6, 3),
    ],
)
def test_check_region(region, n_timestamps_1, n_timestamps_2):
    region = _check_region(region, n_timestamps_1, n_timestamps_2)
    assert region.min() >= 0
    assert region.max() <= n_timestamps_2
    assert region.shape[1] == n_timestamps_1


@pytest.mark.parametrize('method', ['classic', 'sakoechiba', 'itakura'])
@pytest.mark.parametrize('n_timestamps_1, n_timestamps_2', [[4, 10], [4, 10]])
def test_precomputed_cost(method, n_timestamps_1, n_timestamps_2):
    rng = np.random.RandomState(42)
    x = rng.randn(n_timestamps_1)
    y = rng.randn(n_timestamps_2)
    squared_cost = (x[:, None] - y[None, :]) ** 2
    dtw_desired = dtw(x, y, method=method, dist="square")
    dtw_desired **= 2
    dtw_precomputed = dtw(
        method=method, dist="precomputed", precomputed_cost=squared_cost
    )
    np.testing.assert_allclose(dtw_desired, dtw_precomputed)


@pytest.mark.parametrize("method", ["fast", "multiscale"])
def test_precomputed_cost_error(method):
    error_match = "cannot be used with a precomputed cost"
    with pytest.raises(ValueError, match=error_match):
        dtw(method=method, dist="precomputed")


@pytest.mark.parametrize(
    "method, dtw_func",
    [
        ("classic", _dtw_classic),
        ("multiscale", _dtw_multiscale),
        ("itakura", _dtw_itakura),
        ("sakoechiba", _dtw_sakoechiba),
        ("fast", _dtw_fast),
    ],
)
def test_dtw_methods(method, dtw_func):
    value_specific = dtw_func(x, y)
    value_generic = dtw(x, y, method=method)
    assert value_specific == value_generic


@pytest.mark.parametrize('params', [{'method': 'whoops'}, {'method': 'sakoe'}])
def test_parameter_check_show_options(params):
    """Test parameter validation."""
    err_msg = (
        "'method' must be either None, 'classic', 'sakoechiba', "
        "'itakura', 'region', 'multiscale' or 'fast'."
    )
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        show_options(**params)


@pytest.mark.parametrize(
    'params',
    [
        {},
        {'disp': False},
        {'method': 'classic'},
        {'method': 'classic', 'disp': False},
        {'method': 'sakoechiba'},
        {'method': 'sakoechiba', 'disp': False},
        {'method': 'itakura'},
        {'method': 'itakura', 'disp': False},
        {'method': 'region'},
        {'method': 'region', 'disp': False},
        {'method': 'multiscale'},
        {'method': 'multiscale', 'disp': False},
        {'method': 'fast'},
        {'method': 'fast', 'disp': False},
    ],
)
def test_actual_results_show_options(params):
    """Test that the actual results are the expected ones."""
    res_actual = show_options(**params)
    if ('disp' in params.keys()) and (not params['disp']):
        assert isinstance(res_actual, str)
    else:
        assert res_actual is None


@pytest.mark.parametrize('region_dtype', [np.int16, np.int32, np.uint32, np.float64])
def test_cost_matrix_region_dtypes(region_dtype):
    """Integer-valued regions of any numeric dtype match the int64 result."""
    region = np.array([[0, 0, 1], [2, 3, 3]])
    expected = cost_matrix(x, y, region=region.astype(np.int64))
    actual = cost_matrix(x, y, region=region.astype(region_dtype))
    np.testing.assert_array_equal(actual, expected)


def _reference_region_dtw(x, y, region):
    """Brute-force DTW restricted to a region, for comparison."""
    n_timestamps_1, n_timestamps_2 = len(x), len(y)
    acc = np.full((n_timestamps_1, n_timestamps_2), np.inf)
    for i in range(n_timestamps_1):
        for j in range(region[0, i], region[1, i]):
            cost = (x[i] - y[j]) ** 2
            if i == 0 and j == 0:
                acc[i, j] = cost
                continue
            previous = [acc[i - 1, j]] if i > 0 else []
            previous += [acc[i, j - 1]] if j > 0 else []
            previous += [acc[i - 1, j - 1]] if i > 0 and j > 0 else []
            acc[i, j] = cost + min(previous)
    return sqrt(acc[-1, -1])


@pytest.mark.parametrize('seed', range(15))
@pytest.mark.parametrize('method', ['sakoechiba', 'itakura', 'multiscale', 'fast'])
def test_constrained_dtw_matches_reference(method, seed):
    """Constrained DTW equals a brute-force DP over the same region.

    The first series is longer than the second, which is where the first
    column of the accumulated cost matrix used to be filled incorrectly.
    """
    rng = np.random.RandomState(seed)
    n_timestamps_1 = rng.randint(12, 25)
    n_timestamps_2 = rng.randint(4, n_timestamps_1 // 2)
    x, y = rng.randn(n_timestamps_1), rng.randn(n_timestamps_2)
    if method == 'sakoechiba':
        region = sakoe_chiba_band(n_timestamps_1, n_timestamps_2, window_size=0.2)
        options = {'window_size': 0.2}
    elif method == 'itakura':
        region = itakura_parallelogram(n_timestamps_1, n_timestamps_2)
        options = {}
    elif method == 'multiscale':
        region = _multiscale_region(x, y, 'square')
        options = {}
    else:
        region = _fast_region(x, y, 'square')
        options = {}
    expected = _reference_region_dtw(x, y, region)
    assert np.isfinite(expected)
    np.testing.assert_allclose(dtw(x, y, method=method, options=options), expected)


def test_constrained_dtw_long_first_series():
    """The first column of the region is not limited by the first row."""
    x, y = np.arange(10.0), np.array([0.0, 4.5, 9.0])
    options = {'window_size': 0.2}
    np.testing.assert_allclose(
        dtw(x, y, method='sakoechiba', options=options),
        dtw(y, x, method='sakoechiba', options=options),
    )
    assert np.isfinite(dtw(x, y, method='sakoechiba', options=options))


def test_accumulated_cost_matrix_ignores_cells_outside_region():
    """Cells outside the region stay infinite even if the cost is finite."""
    region = np.array([[0, 1, 1], [2, 3, 3]])
    acc = accumulated_cost_matrix(cost_matrix(x, y), region=region)
    assert np.isinf(acc[1, 0]) and np.isinf(acc[2, 0])
    np.testing.assert_allclose(sqrt(acc[-1, -1]), _reference_region_dtw(x, y, region))
