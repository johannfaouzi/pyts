"""Testing for Bag-of-Words."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import re

import numpy as np
import pytest

from pyts.bag_of_words import BagOfWords, WordExtractor

# ######################### Tests for WordExtractor #########################

X_word = [
    ['a', 'a', 'a', 'b', 'a'],
    ['a', 'a', 'b', 'b', 'a'],
    ['b', 'b', 'b', 'b', 'a'],
]


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        (
            {'window_size': '4'},
            TypeError,
            "'window_size' must be an integer or a float.",
        ),
        (
            {'window_step': [0, 1]},
            TypeError,
            "'window_step' must be an integer or a float.",
        ),
        (
            {'window_size': 0},
            ValueError,
            "If 'window_size' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to n_timestamps (got 0).",
        ),
        (
            {'window_size': 2.0},
            ValueError,
            "If 'window_size' is a float, it must be greater than 0 and lower "
            f"than or equal to 1 (got {2.0}).",
        ),
        (
            {'window_step': 0},
            ValueError,
            "If 'window_step' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to n_timestamps (got 0).",
        ),
        (
            {'window_step': 2.0},
            ValueError,
            "If 'window_step' is a float, it must be greater than 0 and lower "
            f"than or equal to 1 (got {2.0}).",
        ),
    ],
)
def test_parameter_check_word_extractor(params, error, err_msg):
    """Test parameter validation."""
    bow = WordExtractor(**params)
    with pytest.raises(error, match=re.escape(err_msg)):
        bow.transform(X_word)


@pytest.mark.parametrize(
    'params, arr_desired',
    [
        ({}, ['a b a', 'a b a', 'b a']),
        (
            {'numerosity_reduction': False},
            ['a a a b a', 'a a b b a', 'b b b b a'],
        ),
        (
            {'window_size': 1, 'numerosity_reduction': False},
            ['a a a b a', 'a a b b a', 'b b b b a'],
        ),
        (
            {'window_size': 2, 'numerosity_reduction': False},
            ['aa aa ab ba', 'aa ab bb ba', 'bb bb bb ba'],
        ),
        (
            {
                'window_size': 0.4,
                'window_step': 0.2,
                'numerosity_reduction': False,
            },
            ['aa aa ab ba', 'aa ab bb ba', 'bb bb bb ba'],
        ),
        (
            {'window_size': 2, 'window_step': 1, 'numerosity_reduction': True},
            ['aa ab ba', 'aa ab bb ba', 'bb ba'],
        ),
        (
            {
                'window_size': 3,
                'window_step': 2,
                'numerosity_reduction': False,
            },
            ['aaa aba', 'aab bba', 'bbb bba'],
        ),
        (
            {'window_size': 3, 'window_step': 2, 'numerosity_reduction': True},
            ['aaa aba', 'aab bba', 'bbb bba'],
        ),
    ],
)
def test_actual_results_word_extractor(params, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = WordExtractor(**params).fit_transform(X_word)
    np.testing.assert_array_equal(arr_actual, arr_desired)


# ######################### Tests for BagOfWords #########################

X_bow = np.arange(30).reshape(3, 10)
X_bow[2, :8] = 20


@pytest.mark.parametrize(
    'params, error, err_msg',
    [
        (
            {'window_size': '4'},
            TypeError,
            "'window_size' must be an integer or a float.",
        ),
        (
            {'window_size': 0},
            ValueError,
            "If 'window_size' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to n_timestamps (got 0).",
        ),
        (
            {'window_size': 2.0},
            ValueError,
            "If 'window_size' is a float, it must be greater than 0 and lower "
            f"than or equal to 1 (got {2.0}).",
        ),
        (
            {'word_size': []},
            TypeError,
            "'word_size' must be an integer or a float.",
        ),
        (
            {'word_size': 0},
            ValueError,
            "If 'word_size' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to window_size (got 0).",
        ),
        (
            {'window_size': 4, 'word_size': 5},
            ValueError,
            "If 'word_size' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to window_size (got 5).",
        ),
        (
            {'word_size': 2.0},
            ValueError,
            "If 'word_size' is a float, it must be greater than 0 and lower "
            f"than or equal to 1 (got {2.0}).",
        ),
        ({'n_bins': '3'}, TypeError, "'n_bins' must be an integer."),
        (
            {'n_bins': 1},
            ValueError,
            "'n_bins' must be greater than or equal to 2 and lower than "
            "or equal to 26 (got 1).",
        ),
        (
            {'n_bins': 27},
            ValueError,
            "'n_bins' must be greater than or equal to 2 and lower than "
            "or equal to 26 (got 27).",
        ),
        (
            {
                'window_size': 6,
                'word_size': 4,
                'n_bins': 2,
                'strategy': 'whoops',
            },
            ValueError,
            "'strategy' must be either 'uniform', 'quantile', 'normal' or 'kmeans' "
            "(got {})".format('whoops'),
        ),
        (
            {
                'window_size': 6,
                'word_size': 4,
                'n_bins': 2,
                'window_step': [0, 1],
            },
            TypeError,
            "'window_step' must be an integer or a float.",
        ),
        (
            {'window_size': 6, 'word_size': 4, 'n_bins': 2, 'window_step': 0},
            ValueError,
            "If 'window_step' is an integer, it must be greater than or equal to 1 "
            "and lower than or equal to n_timestamps (got 0).",
        ),
        (
            {
                'window_size': 6,
                'word_size': 4,
                'n_bins': 2,
                'window_step': 2.0,
            },
            ValueError,
            "If 'window_step' is a float, it must be greater than 0 and lower "
            f"than or equal to 1 (got {2.0}).",
        ),
        (
            {
                'window_size': 6,
                'word_size': 4,
                'n_bins': 2,
                'threshold_std': '[-1]',
            },
            TypeError,
            "'threshold_std' must be an integer, a float or None.",
        ),
        (
            {
                'window_size': 6,
                'word_size': 4,
                'n_bins': 2,
                'threshold_std': -1.0,
            },
            ValueError,
            "If 'threshold_std' is an integer or a float, it must be non-negative "
            "(got -1.0).",
        ),
        (
            {
                'window_size': 6,
                'word_size': 4,
                'n_bins': 2,
                'alphabet': 'whoops',
            },
            TypeError,
            "'alphabet' must be None or array-like with shape (n_bins,) "
            "(got {}).".format('whoops'),
        ),
        (
            {
                'window_size': 6,
                'word_size': 4,
                'n_bins': 2,
                'alphabet': ['a', 'b', 'c'],
            },
            ValueError,
            "If 'alphabet' is array-like, its shape must be equal to (n_bins,).",
        ),
    ],
)
def test_parameter_check_bag_of_words(params, error, err_msg):
    """Test parameter validation."""
    bow = BagOfWords(**params)
    with pytest.raises(error, match=re.escape(err_msg)):
        bow.transform(X_bow)


@pytest.mark.parametrize(
    'params, X, arr_desired',
    [
        (
            {'window_size': 8, 'word_size': 4},
            X_bow,
            ['abcd', 'abcd', 'bbbb bbbd'],
        ),
        (
            {'window_size': 8, 'word_size': 4, 'numerosity_reduction': False},
            X_bow,
            ['abcd abcd abcd', 'abcd abcd abcd', 'bbbb bbbd bbbd'],
        ),
        (
            {'window_size': 8, 'word_size': 4, 'strategy': 'uniform'},
            X_bow,
            ['abcd', 'abcd', 'aaaa aaad'],
        ),
        (
            {'window_size': 8, 'word_size': 4, 'strategy': 'quantile'},
            X_bow,
            ['abcd', 'abcd', 'aaaa aaac'],
        ),
        (
            {
                'window_size': 8,
                'word_size': 4,
                'strategy': 'uniform',
                'threshold_std': np.inf,
            },
            X_bow,
            ['abbc abcd bbcd', 'abbc abcd bbcd', 'aaaa aaab aaad'],
        ),
        (
            {
                'window_size': 8,
                'word_size': 4,
                'strategy': 'quantile',
                'threshold_std': np.inf,
            },
            X_bow,
            ['abbc abcd bbcd', 'abbc abcd bbcd', 'aaaa aaab'],
        ),
        (
            {
                'window_size': 8,
                'word_size': 4,
                'strategy': 'uniform',
                'threshold_std': None,
            },
            X_bow,
            ['abcd', 'abcd', 'aaaa aaad'],
        ),
        (
            {
                'window_size': 8,
                'word_size': 4,
                'strategy': 'quantile',
                'threshold_std': None,
            },
            X_bow,
            ['abcd', 'abcd', 'aaaa aaac'],
        ),
        (
            {
                'window_size': 8,
                'word_size': 4,
                'strategy': 'uniform',
                'threshold_std': 2.4,
            },
            X_bow,
            ['abbc abcd bbcd', 'abbc abcd bbcd', 'aaaa aaad'],
        ),
        (
            {
                'window_size': 8,
                'word_size': 4,
                'strategy': 'quantile',
                'threshold_std': 2.4,
            },
            X_bow,
            ['abbc abcd bbcd', 'abbc abcd bbcd', 'aaaa aaac'],
        ),
        (
            {
                'window_size': 8,
                'word_size': 4,
                'alphabet': ['y', 'o', 'l', 'o'],
            },
            X_bow,
            ['yolo', 'yolo', 'oooo'],
        ),
        ({'window_size': 0.5, 'word_size': 4}, X_bow[:2], ['abcd', 'abcd']),
        (
            {
                'window_size': 4,
                'word_size': 1.0,
                'numerosity_reduction': False,
            },
            X_bow[:2],
            [
                'abcd abcd abcd abcd abcd abcd abcd',
                'abcd abcd abcd abcd abcd abcd abcd',
            ],
        ),
        (
            {
                'window_size': 4,
                'word_size': 4,
                'window_step': 2,
                'numerosity_reduction': False,
            },
            X_bow[:2],
            ['abcd abcd abcd abcd', 'abcd abcd abcd abcd'],
        ),
        (
            {
                'window_size': 4,
                'word_size': 4,
                'window_step': 0.2,
                'numerosity_reduction': False,
            },
            X_bow[:2],
            ['abcd abcd abcd abcd', 'abcd abcd abcd abcd'],
        ),
        (
            {'window_size': 4, 'word_size': 4, 'window_step': 0.5},
            X_bow[:2],
            ['abcd', 'abcd'],
        ),
    ],
)
def test_actual_results_bag_of_words(params, X, arr_desired):
    """Test that the actual results are the expected ones."""
    arr_actual = BagOfWords(**params).fit_transform(X)
    np.testing.assert_array_equal(arr_actual, arr_desired)


@pytest.mark.parametrize('value', ['False', 'bad', None, 0, 1])
def test_numerosity_reduction_must_be_bool(value):
    """A non-bool must not be silently treated as True/False by truthiness.

    In particular, the string 'False' used to enable numerosity reduction.
    """
    err_msg = f"'numerosity_reduction' must be a bool (got {value!r})."
    with pytest.raises(TypeError, match=re.escape(err_msg)):
        WordExtractor(numerosity_reduction=value).fit_transform(X_word)
    with pytest.raises(TypeError, match=re.escape(err_msg)):
        BagOfWords(numerosity_reduction=value).fit_transform(
            np.random.RandomState(0).randn(3, 20)
        )


def test_alphabet_larger_than_word_with_overlapping_windows():
    X = [[0, 0, 1, 2, 0, 1]]
    bow = BagOfWords(
        window_size=3,
        word_size=2,
        n_bins=5,
        window_step=2,
        strategy='normal',
        numerosity_reduction=False,
    )
    np.testing.assert_array_equal(bow.transform(X), ['bd dc'])
