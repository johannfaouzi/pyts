"""Testing for the sizes computed from fractions."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import numpy as np
import pytest

from pyts.utils._utils import _ceil_size, _ceil_sizes


@pytest.mark.parametrize(
    'fraction, size, size_desired',
    [(0.07, 100, 7), (0.55, 100, 55), (0.14, 50, 7), (0.5, 7, 4), (0.071, 100, 8)],
)
def test_ceil_size(fraction, size, size_desired):
    """Sizes computed from fractions ignore floating-point errors.

    ``0.07 * 100`` gives ``7.000000000000001``, which ``ceil`` rounds up to 8.
    """
    assert _ceil_size(fraction * size) == size_desired
    np.testing.assert_array_equal(
        _ceil_sizes(np.array([fraction]) * size), [size_desired]
    )


def test_fraction_sizes_in_estimators():
    """Float parameters give the documented ``ceil(fraction * n_timestamps)``."""
    from pyts.approximation import PiecewiseAggregateApproximation
    from pyts.image import GramianAngularField

    X = np.random.RandomState(0).randn(2, 100)
    paa = PiecewiseAggregateApproximation(window_size=0.07)
    assert paa.fit_transform(X).shape == (2, 15)  # windows of 7 timestamps
    gaf = GramianAngularField(image_size=0.07)
    assert gaf.fit_transform(X).shape == (2, 7, 7)
