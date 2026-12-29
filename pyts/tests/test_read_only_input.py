"""Testing that read-only input arrays and fitted attributes are accepted.

Read-only arrays are returned by ``DataFrame.to_numpy()`` (pandas 3), by
``numpy.load(..., mmap_mode='r')`` and are given to the workers by joblib.
Fitted attributes are read-only after ``joblib.load(..., mmap_mode='r')``.
"""

# License: BSD-3-Clause

import importlib
import inspect

import joblib
import numpy as np
import pytest
from joblib import parallel_config
from sklearn.base import BaseEstimator, clone
from sklearn.pipeline import FeatureUnion

from pyts import metrics
from pyts.approximation import (
    MultipleCoefficientBinning,
    PiecewiseAggregateApproximation,
)
from pyts.bag_of_words import BagOfWords
from pyts.classification import (
    SAXVSM,
    TSBF,
    KNeighborsClassifier,
    LearningShapelets,
    TimeSeriesForest,
)
from pyts.metrics import itakura_parallelogram, sakoe_chiba_band
from pyts.multivariate.classification import MultivariateClassifier
from pyts.transformation import ROCKET, BagOfPatterns, ShapeletTransform

MODULES = [
    'approximation',
    'bag_of_words',
    'classification',
    'decomposition',
    'image',
    'multivariate.classification',
    'multivariate.image',
    'multivariate.transformation',
    'preprocessing',
    'transformation',
]

# Parameters that make each estimator fit the small data below
PARAMS = {
    'PiecewiseAggregateApproximation': {'window_size': 4},
    'GramianAngularField': {'image_size': 6},
    'MarkovTransitionField': {'image_size': 6, 'n_bins': 3},
    'RecurrencePlot': {'dimension': 2},
    'ShapeletTransform': {'n_shapelets': 2, 'window_sizes': [4]},
    'LearningShapelets': {'max_iter': 3, 'min_shapelet_length': 4},
    'SingularSpectrumAnalysis': {'window_size': 5},
    'BOSS': {'word_size': 2, 'n_bins': 2, 'window_size': 8},
    'WEASEL': {'word_size': 2, 'n_bins': 2, 'window_sizes': [8]},
    'WEASELMUSE': {'word_size': 2, 'n_bins': 2, 'window_sizes': [8]},
    'BOSSVS': {'word_size': 2, 'n_bins': 2, 'window_size': 8},
    'SAXVSM': {'window_size': 8, 'word_size': 4},
    'BagOfPatterns': {'window_size': 8, 'word_size': 4},
    'ROCKET': {'n_kernels': 20, 'kernel_sizes': (5,)},
    'TSBF': {'n_estimators': 30},
    'TimeSeriesForest': {'n_estimators': 3},
    'KNeighborsClassifier': {'metric': 'dtw'},
    'DiscreteFourierTransform': {'n_coefs': 4},
    'SymbolicFourierApproximation': {'n_coefs': 4},
    'MultivariateClassifier': {
        'estimator': TimeSeriesForest(n_estimators=3, random_state=0)
    },
    'MultivariateTransformer': {'estimator': PiecewiseAggregateApproximation(4)},
    'QuantileTransformer': {'n_quantiles': 24},
}

# Estimators whose input is not an array of floats
NOT_NUMERIC = {'WordExtractor'}

rng = np.random.RandomState(0)
X_UNI = rng.randn(40, 24)
X_MULTI = rng.randn(40, 3, 24)
Y = np.repeat([0, 1], 20)
MULTIVARIATE = {
    'MultivariateClassifier',
    'JointRecurrencePlot',
    'FuzzyJointRecurrencePlot',
}
MULTIVARIATE |= {'WEASELMUSE', 'MultivariateTransformer'}


def _estimators():
    """Public estimators."""
    cases = []
    for module_name in MODULES:
        module = importlib.import_module(f'pyts.{module_name}')
        for name in module.__all__:
            obj = getattr(module, name)
            if (
                inspect.isclass(obj)
                and issubclass(obj, BaseEstimator)
                and name not in NOT_NUMERIC
            ):
                cases.append(pytest.param(obj, id=name))
    return cases


def _make_estimator(estimator_class):
    """Create an estimator that fits the small data."""
    params = PARAMS.get(estimator_class.__name__, {})
    if 'random_state' in inspect.signature(estimator_class).parameters:
        params = {**params, 'random_state': 0}
    return estimator_class(**params)


def _read_only(X):
    X = X.copy()
    X.setflags(write=False)
    return X


def _results(estimator, X, y=Y):
    """Fit the estimator and return its transformations or its predictions."""
    estimator.fit(X, y)
    if hasattr(estimator, 'transform'):
        results = [estimator.transform(X), clone(estimator).fit_transform(X, y)]
    else:
        results = [estimator.predict(X)]
    return [res.toarray() if hasattr(res, 'toarray') else res for res in results]


@pytest.mark.filterwarnings('ignore::sklearn.exceptions.ConvergenceWarning')
@pytest.mark.parametrize('estimator_class', _estimators())
def test_estimators_accept_read_only_arrays(estimator_class):
    """The result for a read-only array equals the result for a copy."""
    X = X_MULTI if estimator_class.__name__ in MULTIVARIATE else X_UNI
    X_ro = _read_only(X)
    expected = _results(_make_estimator(estimator_class), X.copy())
    actual = _results(_make_estimator(estimator_class), X_ro)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(X_ro, X)
    assert not X_ro.flags.writeable


@pytest.mark.filterwarnings('ignore::sklearn.exceptions.ConvergenceWarning')
@pytest.mark.parametrize(
    'estimator, y',
    [
        pytest.param(
            ShapeletTransform(n_shapelets=2, window_sizes=[4], random_state=0),
            Y,
            id='ShapeletTransform',
        ),
        # The one-vs-rest binary classifiers are fitted in parallel.
        pytest.param(
            LearningShapelets(
                max_iter=3, min_shapelet_length=4, multi_class='ovr', random_state=0
            ),
            np.arange(40) % 3,
            id='LearningShapelets-ovr',
        ),
        # The workers get the fitted attributes of the transformers.
        pytest.param(
            FeatureUnion([('mcb', MultipleCoefficientBinning(3, alphabet='ordinal'))]),
            Y,
            id='FeatureUnion',
        ),
    ],
)
def test_parallel_workers_accept_memory_maps(estimator, y):
    """The result with two workers equals the result without workers.

    joblib gives arrays above 1 MiB (``max_nbytes='1M'``) to the workers as
    read-only memory maps. ``max_nbytes=1`` does this for the small arrays of
    this test.
    """
    expected = _results(clone(estimator), X_UNI, y)
    with parallel_config(max_nbytes=1):
        actual = _results(clone(estimator).set_params(n_jobs=2), X_UNI, y)
    np.testing.assert_array_equal(actual, expected)


def _fitted_cases():
    """Public estimators, and parameters for which other attributes are used."""
    cases = [
        pytest.param(_make_estimator(*case.values), id=case.id)
        for case in _estimators()
    ]
    return [
        *cases,
        pytest.param(
            MultipleCoefficientBinning(n_bins=3, strategy='normal'),
            id='MultipleCoefficientBinning-normal',
        ),
        pytest.param(
            KNeighborsClassifier(metric='dtw_sakoechiba'),
            id='KNeighborsClassifier-dtw_sakoechiba',
        ),
        pytest.param(
            KNeighborsClassifier(metric='dtw_itakura'),
            id='KNeighborsClassifier-dtw_itakura',
        ),
        pytest.param(
            TSBF(n_estimators=30, bins=[0.0, 0.2, 0.5, 1.0], random_state=0),
            id='TSBF-bins',
        ),
        pytest.param(
            MultivariateClassifier(KNeighborsClassifier(), weights=[0.2, 0.3, 0.5]),
            id='MultivariateClassifier-weights',
        ),
    ]


@pytest.mark.filterwarnings('ignore::sklearn.exceptions.ConvergenceWarning')
@pytest.mark.parametrize('estimator', _fitted_cases())
def test_estimators_accept_read_only_fitted_attributes(estimator, tmp_path):
    """The result with memory-mapped attributes equals the original result."""
    X = X_MULTI if type(estimator).__name__ in MULTIVARIATE else X_UNI
    estimator = clone(estimator).fit(X, Y)
    joblib.dump(estimator, tmp_path / 'estimator.joblib')
    loaded = joblib.load(tmp_path / 'estimator.joblib', mmap_mode='r')
    method = 'transform' if hasattr(estimator, 'transform') else 'predict'
    expected, actual = (getattr(est, method)(X) for est in (estimator, loaded))
    if hasattr(expected, 'toarray'):
        expected, actual = expected.toarray(), actual.toarray()
    np.testing.assert_array_equal(actual, expected)


def _parameter_cases():
    """Estimators with a read-only array parameter, and the same with a copy."""
    return [
        pytest.param(
            lambda p: MultivariateClassifier(KNeighborsClassifier(), weights=p),
            np.array([0.2, 0.3, 0.5]),
            X_MULTI,
            id='MultivariateClassifier-weights',
        ),
        pytest.param(
            lambda p: TSBF(n_estimators=30, bins=p, random_state=0),
            np.linspace(0, 1, 6),
            X_UNI,
            id='TSBF-bins',
        ),
        pytest.param(
            lambda p: ShapeletTransform(2, window_sizes=p, random_state=0),
            np.array([4, 6]),
            X_UNI,
            id='ShapeletTransform-window_sizes',
        ),
        pytest.param(
            lambda p: ShapeletTransform(
                2, window_sizes=[4, 6], window_steps=p, random_state=0
            ),
            np.array([1, 2]),
            X_UNI,
            id='ShapeletTransform-window_steps',
        ),
        pytest.param(
            lambda p: ROCKET(20, kernel_sizes=p, random_state=0),
            np.array([5, 7]),
            X_UNI,
            id='ROCKET-kernel_sizes',
        ),
    ]


@pytest.mark.parametrize('make_estimator, param, X', _parameter_cases())
def test_estimators_accept_read_only_array_parameters(make_estimator, param, X):
    """The result for a read-only parameter equals the result for a copy."""
    param_ro = _read_only(param)
    expected = _results(make_estimator(param.copy()), X)
    actual = _results(make_estimator(param_ro), X)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(param_ro, param)
    assert not param_ro.flags.writeable


def _metric_cases():
    region = sakoe_chiba_band(24, window_size=3)
    region_it = itakura_parallelogram(24)
    return [
        ('dtw', {}),
        ('dtw', {'method': 'sakoechiba', 'options': {'window_size': 3}}),
        ('dtw', {'method': 'itakura'}),
        ('dtw', {'method': 'multiscale'}),
        ('dtw', {'method': 'fast'}),
        ('boss', {}),
        ('lower_bound_keogh', {'region': region}),
        ('lower_bound_improved', {'region': region}),
        ('lower_bound_improved', {'region': region_it}),
        ('lower_bound_kim', {}),
        ('lower_bound_yi', {}),
    ]


@pytest.mark.parametrize('name, kwargs', _metric_cases())
def test_metrics_accept_read_only_arrays(name, kwargs):
    """The result for read-only arrays equals the result for copies."""
    func = getattr(metrics, name)
    if name.startswith('lower_bound'):
        args = (X_UNI[:20], X_UNI[20:])
    else:
        args = (X_UNI[0], X_UNI[1])
    args_ro = tuple(_read_only(arg) for arg in args)
    expected = func(*(arg.copy() for arg in args), **kwargs)
    actual = func(*args_ro, **kwargs)
    np.testing.assert_array_equal(actual, expected)
    for arg_ro, arg in zip(args_ro, args, strict=True):
        np.testing.assert_array_equal(arg_ro, arg)


@pytest.mark.parametrize('method', ['classic', 'sakoechiba', 'itakura'])
def test_dtw_accepts_read_only_precomputed_cost(method):
    """The result for a read-only cost matrix equals the result for a copy."""
    cost = _read_only(np.abs(X_UNI[0][:, None] - X_UNI[1][None, :]))
    expected, actual = (
        metrics.dtw(precomputed_cost=c, dist='precomputed', method=method)
        for c in (cost.copy(), cost)
    )
    assert actual == expected


def test_read_only_region():
    """The result for a read-only region equals the result for a copy."""
    region = _read_only(sakoe_chiba_band(24, window_size=3))
    cost = np.abs(X_UNI[0][:, None] - X_UNI[1][None, :])
    functions = [
        lambda r: metrics.dtw(
            X_UNI[0], X_UNI[1], method='region', options={'region': r}
        ),
        lambda r: metrics.dtw(
            precomputed_cost=cost,
            dist='precomputed',
            method='region',
            options={'region': r},
        ),
        lambda r: metrics.lower_bound_keogh(X_UNI[:20], X_UNI[20:], r),
        lambda r: metrics.lower_bound_improved(X_UNI[:20], X_UNI[20:], r),
    ]
    for function in functions:
        np.testing.assert_array_equal(function(region), function(region.copy()))


@pytest.mark.parametrize('strategy', ['uniform', 'quantile', 'normal', 'kmeans'])
@pytest.mark.parametrize('estimator_class', [BagOfWords, BagOfPatterns, SAXVSM])
def test_flat_windows_of_read_only_arrays(estimator_class, strategy):
    """Windows below ``threshold_std`` are binned in a separate code path."""
    X = X_UNI.copy()
    X[:, :10] = 0.0
    params = {'window_size': 6, 'word_size': 3, 'strategy': strategy}
    expected = _results(estimator_class(**params), X)
    actual = _results(estimator_class(**params), _read_only(X))
    np.testing.assert_array_equal(actual, expected)
