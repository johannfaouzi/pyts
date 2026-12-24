"""Testing for 'segmentation' function."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re

import numpy as np
import pytest

from pyts.utils import segmentation
from pyts.utils._utils import _integer_linspace


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        (
            {'ts_size': None, 'window_size': 3},
            TypeError,
            "'ts_size' must be an integer.",
        ),
        (
            {'ts_size': 4, 'window_size': None},
            TypeError,
            "'window_size' must be an integer.",
        ),
        (
            {'ts_size': 4, 'window_size': 3, 'n_segments': "3"},
            TypeError,
            "'n_segments' must be None or an integer.",
        ),
        (
            {'ts_size': 1, 'window_size': 2},
            ValueError,
            "'ts_size' must be an integer greater than or equal to 2 (got 1).",
        ),
        (
            {'ts_size': 10, 'window_size': 0},
            ValueError,
            "'window_size' must be an integer greater than or equal to 1 (got 0).",
        ),
        (
            {'ts_size': 10, 'window_size': 15},
            ValueError,
            "'window_size' must be lower than or equal to 'ts_size' (15 > 10).",
        ),
        (
            {'ts_size': 10, 'window_size': 3, 'n_segments': 0},
            ValueError,
            "If 'n_segments' is an integer, it must be greater than or equal to 1 "
            "(got 0).",
        ),
        (
            {'ts_size': 10, 'window_size': 3, 'n_segments': 12},
            ValueError,
            "If 'n_segments' is an integer, it must be lower than or equal to "
            "'ts_size' (12 > 10).",
        ),
    ],
)
def test_parameter_check(params, error, err_msg):
    """Test parameter validation."""
    with pytest.raises(error, match=re.escape(err_msg)):
        segmentation(**params)


@pytest.mark.parametrize(
    ('params, start_desired, end_desired, size_desired'),
    [
        (
            {'ts_size': 20, 'window_size': 4, 'overlapping': False},
            [0, 4, 8, 12, 16],
            [4, 8, 12, 16, 20],
            5,
        ),
        (
            {'ts_size': 20, 'window_size': 8, 'overlapping': True},
            [0, 6, 12],
            [8, 14, 20],
            3,
        ),
        # The windows do not cover the whole time series
        (
            {'ts_size': 20, 'window_size': 3, 'overlapping': True, 'n_segments': 4},
            [0, 5, 11, 17],
            [3, 8, 14, 20],
            4,
        ),
    ],
)
def test_accurate_results(params, start_desired, end_desired, size_desired):
    """Test that the actual results are the expected ones."""
    start_actual, end_actual, size_actual = segmentation(**params)
    np.testing.assert_array_equal(start_actual, start_desired)
    np.testing.assert_array_equal(end_actual, end_desired)
    np.testing.assert_equal(size_actual, size_desired)


@pytest.mark.parametrize('overlapping', [False, True])
def test_exact_bounds(overlapping):
    """Test that the bounds are not affected by floating-point errors."""
    for ts_size in range(2, 101):
        for n_segments in range(1, ts_size + 1):
            window_size = -(-ts_size // n_segments)
            start, end, _ = segmentation(ts_size, window_size, overlapping, n_segments)
            if overlapping:
                overlap = n_segments * window_size - ts_size
                start_desired = [
                    i * window_size - i * overlap // max(n_segments - 1, 1)
                    for i in range(n_segments)
                ]
                end_desired = [i + window_size for i in start_desired]
            else:
                bounds = [i * ts_size // n_segments for i in range(n_segments + 1)]
                start_desired, end_desired = bounds[:-1], bounds[1:]
            np.testing.assert_array_equal(start, start_desired)
            np.testing.assert_array_equal(end, end_desired)


def test_integer_linspace_arrays():
    """Test that arrays give one row for each pair of start and stop."""
    actual = _integer_linspace([0, 5, 7], [60, 65, 9], 23)
    desired = [
        [start + i * (stop - start) // 22 for i in range(23)]
        for start, stop in [(0, 60), (5, 65), (7, 9)]
    ]
    np.testing.assert_array_equal(actual, desired)
