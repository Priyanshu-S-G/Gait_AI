"""
Shared classifier prediction & probability extraction helpers for Experiments 1-10.
Safely handles binary, 3-class, single-class, and empty-subset edge cases.
"""

from typing import Tuple
import numpy as np


def extract_class_probabilities(
    clf,
    X: np.ndarray,
    *,
    positive_class: int = 1,
) -> np.ndarray:
    """
    Return P(y == positive_class) from a fitted classifier by inspecting ``clf.classes_``
    rather than assuming fixed column index 1.
    """
    if len(X) == 0:
        return np.empty(0, dtype=float)
    classes = list(getattr(clf, "classes_", []))
    probs = clf.predict_proba(X)
    if positive_class in classes:
        col_idx = classes.index(positive_class)
        return np.asarray(probs[:, col_idx], dtype=float)
    return np.zeros(len(X), dtype=float)


def predict_positive_and_prob(
    clf,
    X: np.ndarray,
    *,
    positive_class: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return binary ``(y_pred == positive_class, P(y == positive_class))`` safely."""
    if len(X) == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    pred_bin = (clf.predict(X) == positive_class).astype(int)
    prob_pos = extract_class_probabilities(clf, X, positive_class=positive_class)
    return pred_bin, prob_pos


class SingleClassFallback:
    """Deterministic fallback predictor when a training subset contains <= 1 class."""

    def __init__(self, constant_class: int = 0):
        self.constant_class = int(constant_class)
        self.classes_ = np.array([self.constant_class], dtype=int)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.constant_class, dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.ones((len(X), 1), dtype=float)
