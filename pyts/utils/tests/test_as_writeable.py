"""Testing for the private ``_as_writeable`` helper."""

# License: BSD-3-Clause

import numpy as np
import pytest

from pyts.utils._utils import _as_writeable


@pytest.mark.parametrize('order', ['C', 'F'])
def test_as_writeable(order):
    """Only read-only arrays are copied, and the copy keeps the memory layout."""
    X = np.arange(6.0).reshape((2, 3), order=order)
    assert _as_writeable(X) is X
    X.setflags(write=False)
    X_new = _as_writeable(X)
    np.testing.assert_array_equal(X_new, X)
    assert X_new.flags.writeable
    assert X_new.flags[f'{order}_CONTIGUOUS']
    assert not X.flags.writeable
