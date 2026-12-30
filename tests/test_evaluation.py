"""Tests for textrep.evaluation on small separable data."""

import numpy as np
from scipy import sparse

from textrep.evaluation import evaluate_representation, save_json


def make_data(seed=0, n=200, dim=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, dim))
    y = (X[:, 0] + 0.1 * rng.normal(size=n) > 0).astype(int)
    return X, y


def test_dense_features_are_learned():
    X, y = make_data()
    r = evaluate_representation(X[:120], y[:120], X[120:160], y[120:160], X[160:], y[160:])
    assert r["test_accuracy"] > 0.85
    assert r["dimensions"] == 5 and len(r["test_pred"]) == 40


def test_sparse_features_work():
    X, y = make_data(1)
    Xs = sparse.csr_matrix(np.maximum(X, 0))
    r = evaluate_representation(Xs[:120], y[:120], Xs[120:160], y[120:160], Xs[160:], y[160:],
                                Cs=(1, 4))
    assert r["C"] in (1, 4) and 0 <= r["test_accuracy"] <= 1


def test_save_json(tmp_path):
    path = tmp_path / "sub" / "r.json"
    save_json({"a": 1, "ü": "ok"}, path)
    assert "ü" in path.read_text(encoding="utf-8")
