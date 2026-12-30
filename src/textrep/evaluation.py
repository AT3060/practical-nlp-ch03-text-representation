"""
evaluation.py - compare text representations on ONE downstream task.

The book (Chapter 3) closes with the point that the best representation
depends on the task. So we keep the task fixed - IMDB sentiment, the same
splits as the Chapter 1 and 2 projects - keep the classifier fixed (Logistic
Regression with C tuned on the validation set), and change only the
representation.

McNemar's significance test is reused from my Chapter 2 package `textprep`.
"""

import inspect
import json
import time

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from textprep.experiments import mcnemar_test  # noqa: F401  (re-exported for the notebooks)


def make_logreg(C: float, max_iter: int = 3000) -> LogisticRegression:
    """
    Logistic Regression with inverse regularization strength C.

    scikit-learn 1.10 renamed C to alpha = 1 / C (C still works but warns).
    This helper uses whichever the installed version expects, with the same result.
    """
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1 / C, max_iter=max_iter)
    return LogisticRegression(C=C, max_iter=max_iter)


def evaluate_representation(X_train, y_train, X_val, y_val, X_test, y_test,
                            Cs=(0.01, 0.1, 1, 4, 16), max_iter: int = 3000) -> dict:
    """
    Train Logistic Regression on one representation, pick C on validation,
    evaluate once on test.

    Dense features (embeddings) are standardized first (mean 0, variance 1 per
    dimension, fitted on train only): their dimensions have very different
    scales, which slows down and biases the optimizer. Sparse BoW/TF-IDF
    features are used as they are.

    Returns accuracies, the chosen C, the number of dimensions, the training
    time and the test predictions (for McNemar's test).
    """
    y_train, y_val, y_test = map(np.asarray, (y_train, y_val, y_test))
    if not sparse.issparse(X_train):
        scaler = StandardScaler().fit(X_train)
        X_train, X_val, X_test = (scaler.transform(X) for X in (X_train, X_val, X_test))

    start = time.perf_counter()
    best = None
    for C in Cs:
        model = make_logreg(C, max_iter).fit(X_train, y_train)
        val_acc = float((model.predict(X_val) == y_val).mean())
        if best is None or val_acc > best[1]:
            best = (C, val_acc, model)
    C, val_acc, model = best
    test_pred = model.predict(X_test)
    return {
        "C": C,
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(float((test_pred == y_test).mean()), 4),
        "dimensions": int(X_train.shape[1]),
        "train_seconds": round(time.perf_counter() - start, 1),
        "test_pred": test_pred.tolist(),
    }


def save_json(obj, path) -> None:
    """Write obj as pretty-printed UTF-8 JSON (creating the folder if needed)."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
