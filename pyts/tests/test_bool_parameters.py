"""Testing that the boolean parameters only accept booleans."""

# Author: Johann Faouzi <johann.faouzi@gmail.com>
# License: BSD-3-Clause

import importlib
import inspect
import re

import numpy as np
import pytest

from pyts.approximation import PiecewiseAggregateApproximation
from pyts.utils._utils import _check_bools

MODULES = [
    'approximation',
    'bag_of_words',
    'classification',
    'datasets',
    'decomposition',
    'image',
    'metrics',
    'multivariate.classification',
    'multivariate.image',
    'multivariate.transformation',
    'multivariate.utils',
    'preprocessing',
    'transformation',
    'utils',
]

# Parameters validated by the scikit-learn estimator they are passed to
VALIDATED_BY_SCIKIT_LEARN = {'use_idf', 'smooth_idf', 'sublinear_tf'}

# Required arguments
CLASS_ARGS = {
    'MultivariateTransformer': {'estimator': PiecewiseAggregateApproximation()}
}
FUNCTION_ARGS = {
    'dtw': {'x': np.arange(5.0), 'y': np.arange(5.0)},
    'fetch_ucr_dataset': {'dataset': 'GunPoint'},
    'fetch_uea_dataset': {'dataset': 'BasicMotions'},
    'segmentation': {'ts_size': 20, 'window_size': 5},
    'markov_transition_matrix': {'X': [[0, 1, 0, 1]]},
}


def _boolean_parameters():
    """Boolean parameters of the public classes and functions."""
    cases = []
    for module_name in MODULES:
        module = importlib.import_module(f'pyts.{module_name}')
        for name in module.__all__:
            obj = getattr(module, name)
            target = obj.__init__ if inspect.isclass(obj) else obj
            try:
                parameters = inspect.signature(target).parameters
            except (TypeError, ValueError):  # pragma: no cover
                continue
            for param, value in parameters.items():
                if isinstance(value.default, bool):
                    cases.append(pytest.param(obj, param, id=f'{name}-{param}'))
    return cases


def _call(obj, **params):
    """Call the function, or fit the estimator, with the given parameters."""
    X = np.random.RandomState(0).randn(8, 3, 20)
    y = np.array([0, 1] * 4)
    if not inspect.isclass(obj):
        return obj(**FUNCTION_ARGS.get(obj.__name__, {}), **params)
    estimator = obj(**CLASS_ARGS.get(obj.__name__, {}), **params)
    if obj.__name__ not in ('MultivariateTransformer', 'WEASELMUSE'):
        X = X[:, 0]
    if hasattr(estimator, 'fit_transform'):
        return estimator.fit_transform(X, y)
    return estimator.fit(X, y)


@pytest.mark.parametrize('obj, param', _boolean_parameters())
@pytest.mark.parametrize('value', ['False', None, 0, 1, np.array([True])])
def test_non_boolean_values_are_rejected(obj, param, value):
    """A non-boolean value raises an error instead of being used as a boolean.

    For instance, the string 'False' would otherwise be used as True.
    """
    if param in VALIDATED_BY_SCIKIT_LEARN:
        match = f"'{param}'"
    else:
        match = re.escape(f"'{param}' must be a bool (got {value!r}).")
    with pytest.raises(TypeError, match=match):
        _call(obj, **{param: value})


def test_boolean_parameters_are_found():
    """The boolean parameters are discovered."""
    ids = {case.id for case in _boolean_parameters()}
    assert {
        'BOSS-numerosity_reduction',
        'dtw-return_path',
        'markov_transition_matrix-normalize',
        'StandardScaler-with_mean',
    } <= ids
    assert len(ids) > 70


@pytest.mark.parametrize('value', [True, False, np.True_, np.False_])
def test_check_bools_accepts_booleans(value):
    """Python and NumPy booleans are accepted."""
    _check_bools(param=value, other=True)


def test_check_bools_names_the_parameter():
    """The error names the first non-boolean parameter."""
    msg = "'second' must be a bool (got 'yes')."
    with pytest.raises(TypeError, match=re.escape(msg)):
        _check_bools(first=True, second='yes', third=1)
