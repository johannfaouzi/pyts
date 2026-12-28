"""Testing for Bag-of-Patterns."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import numpy as np
import pytest

from pyts.transformation import BagOfPatterns

X = [
    [0, 2, 1, 3, 4, 2, 1, 0, 3, 1, 2, 0],
    [2, 0, 1, 3, 2, 4, 1, 2, 0, 1, 3, 2],
]


@pytest.mark.parametrize(
    'params, vocab_desired, arr_desired',
    [
        (
            {'window_size': 4, 'word_size': 4, 'sparse': False},
            {
                0: 'abdc',
                1: 'acbd',
                2: 'acdb',
                3: 'adbc',
                4: 'bacd',
                5: 'badb',
                6: 'bdab',
                7: 'cabd',
                8: 'cbad',
                9: 'cbda',
                10: 'cdba',
                11: 'dbca',
                12: 'dcba',
            },
            [
                [0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1],
                [2, 1, 0, 0, 0, 0, 2, 2, 0, 1, 0, 1, 0],
            ],
        ),
        (
            {'window_size': 4, 'n_bins': 2, 'word_size': 4},
            {
                0: 'aaba',
                1: 'aabb',
                2: 'abaa',
                3: 'abab',
                4: 'abba',
                5: 'baab',
                6: 'baba',
                7: 'bbaa',
            },
            [[1, 1, 0, 2, 1, 1, 1, 1], [0, 2, 2, 1, 0, 2, 2, 0]],
        ),
        (
            {'window_size': 6, 'n_bins': 2, 'word_size': 2},
            {0: 'ab', 1: 'ba'},
            [[2, 2], [2, 1]],
        ),
        (
            {
                'window_size': 6,
                'n_bins': 2,
                'word_size': 2,
                'numerosity_reduction': False,
            },
            {0: 'ab', 1: 'ba'},
            [[3, 4], [4, 3]],
        ),
    ],
)
def test_actual_results(params, vocab_desired, arr_desired):
    """Test that the actual results are the expected ones."""
    bop = BagOfPatterns(**params)
    arr_actual = bop.fit_transform(X)
    assert bop.vocabulary_ == vocab_desired
    if isinstance(arr_actual, np.ndarray):
        np.testing.assert_array_equal(arr_actual, arr_desired)
    else:
        np.testing.assert_array_equal(arr_actual.toarray(), arr_desired)


@pytest.mark.parametrize(
    'params',
    [
        {'window_size': 4, 'word_size': 4},
        {'window_size': 4, 'word_size': 4, 'sparse': False},
        {'window_size': 4, 'word_size': 4, 'n_bins': 2},
        {'window_size': 4, 'word_size': 4, 'numerosity_reduction': False},
        {
            'window_size': 4,
            'word_size': 4,
            'norm_mean': True,
            'norm_std': True,
        },
        {'window_size': 4, 'word_size': 4, 'overlapping': False},
        {'window_size': 4, 'word_size': 4, 'strategy': 'normal'},
        {'window_size': 4, 'word_size': 4, 'window_step': 2},
        {'window_size': 4, 'word_size': 4, 'alphabet': ['d', 'c', 'b', 'a']},
    ],
)
def test_fit_transform(params):
    """Test that fit_transform and fit then transform yield same results."""
    bop_1, bop_2 = BagOfPatterns(**params), BagOfPatterns(**params)
    arr_1 = bop_1.fit_transform(X)
    arr_2 = bop_2.fit(X).transform(X)
    assert bop_1.vocabulary_ == bop_2.vocabulary_
    if isinstance(arr_1, np.ndarray):
        np.testing.assert_array_equal(arr_1, arr_2)
    else:
        np.testing.assert_array_equal(arr_1.toarray(), arr_2.toarray())


def test_float_sizes_resolved_with_training_series():
    """Float sizes are resolved in ``fit`` and reused for other lengths."""
    rng = np.random.RandomState(0)
    bop = BagOfPatterns(
        window_size=0.25, word_size=0.5, numerosity_reduction=False, sparse=False
    )
    X_fit = rng.randn(10, 60)
    bop.fit(X_fit)
    params = bop._bow.get_params()
    assert (params['window_size'], params['word_size']) == (15, 8)
    # A shorter series gives words of the same size as the training series.
    words = ' '.join(bop._bow.transform(X_fit[:, :40])).split()
    assert {len(word) for word in words} == {8}
    assert bop.transform(X_fit[:, :40]).shape == (10, len(bop.vocabulary_))


def test_alphabet_larger_than_window():
    X = [[0, 0, 1, 2, 0, 1], [2, 1, 0, 0, 2, 1]]
    bop = BagOfPatterns(
        window_size=3,
        word_size=2,
        n_bins=5,
        strategy='normal',
        sparse=False,
        numerosity_reduction=False,
    )
    counts = bop.fit_transform(X)
    np.testing.assert_array_equal(counts.sum(axis=1), [4, 4])
    assert all(len(word) == 2 for word in bop.vocabulary_.values())
