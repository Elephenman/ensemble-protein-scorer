# -*- coding: utf-8 -*-
import numpy as np
from ensemble_scorer.model import EnsembleScorerNet, fit_temperature


def test_linear_layer_recovers_weights():
    rng = np.random.default_rng(0)
    d = 5
    net = EnsembleScorerNet(d, hidden=0, seed=1)
    w = rng.normal(size=d)
    net.params["W2"] = w.reshape(1, d)
    net.params["b2"] = np.array([0.0])
    X = rng.normal(size=(200, d))
    y = X @ w + 0.01 * rng.normal(size=200)
    net.train(X, y, lr=0.05, epochs=4000, weight_decay=1e-4, batch=64,
              patience=1000, verbose=False)
    pred = net.predict_score(X)
    r = np.corrcoef(pred, y)[0, 1]
    assert r > 0.98, f"linear net should fit, got r={r:.3f}"


def test_two_layer_overfits_small():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 6))
    w = rng.normal(size=6)
    y = np.tanh(X @ w) + 0.05 * rng.normal(size=120)
    net = EnsembleScorerNet(6, hidden=16, act="tanh", seed=3)
    net.train(X, y, lr=0.03, epochs=5000, weight_decay=1e-3, batch=32,
              patience=2000, verbose=False)
    pred = net.predict_score(X)
    assert np.corrcoef(pred, y)[0, 1] > 0.9


def test_bce_separates():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    net = EnsembleScorerNet(4, hidden=8, act="tanh", seed=5)
    net.train(X, y, loss="bce", lr=0.05, epochs=4000, weight_decay=1e-3,
              batch=32, patience=1000, verbose=False)
    p = net.predict_prob(X)
    # positives should score higher on average than negatives
    assert p[y == 1].mean() > p[y == 0].mean() + 0.1


def test_temperature_scaling_runs():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(100, 3))
    y = (X[:, 0] > 0).astype(float)
    net = EnsembleScorerNet(3, hidden=8, seed=7)
    net.train(X, y, loss="bce", lr=0.05, epochs=2000, verbose=False)
    T = fit_temperature(net, X, y)
    assert T > 0


def test_export_roundtrip():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(80, 5))
    y = X[:, 0] - X[:, 1]
    net = EnsembleScorerNet(5, hidden=10, seed=9)
    net.train(X, y, epochs=1500, verbose=False)
    w = net.export_weights()
    net2 = EnsembleScorerNet.from_weights(w, 10, "tanh")
    np.testing.assert_allclose(net.predict_score(X), net2.predict_score(X), atol=1e-6)
