# -*- coding: utf-8 -*-
import numpy as np
from ensemble_scorer.normalize import (orient_features, ZScorer, RobustZScorer,
                                     make_scaler)


def test_orient_flips_sign():
    X = np.array([[1.0], [2.0], [3.0]])
    # higher_is_better=False -> should be negated
    Xo = orient_features(X, [False])
    assert np.allclose(Xo, [[-1], [-2], [-3]])


def test_zscore_nan_safe_all_missing_column():
    X = np.array([[np.nan, 1.0], [np.nan, 2.0], [np.nan, 3.0]])
    s = ZScorer().fit(X)
    Z = s.transform(X)
    # all-NaN column -> constant 0 after scaling (no NaN, no crash)
    assert not np.isnan(Z).any()
    assert np.allclose(Z[:, 0], 0.0)


def test_zscore_partial_impute():
    X = np.array([[np.nan, 1.0], [2.0, 2.0], [3.0, 3.0]])
    s = ZScorer().fit(X)
    Z = s.transform(X)
    assert not np.isnan(Z).any()
    # imputed value (median=2.5) becomes 0 after z-scoring
    assert abs(Z[0, 0]) < 1e-9


def test_robust_median_mad():
    X = np.array([[1.0], [2.0], [3.0], [100.0]])  # outlier
    s = RobustZScorer().fit(X)
    # center = median = 2.5
    assert abs(s.center[0] - 2.5) < 1e-9
    Z = s.transform(X)
    assert not np.isnan(Z).any()


def test_make_scaler_factory():
    assert isinstance(make_scaler("zscore"), ZScorer)
    assert isinstance(make_scaler("robust"), RobustZScorer)
    assert isinstance(make_scaler("unknown"), ZScorer)
