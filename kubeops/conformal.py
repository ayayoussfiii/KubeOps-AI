"""Conformal prediction sets for root-cause candidates, using MAPIE."""
import numpy as np
from mapie.classification import SplitConformalClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class Precomputed(ClassifierMixin, BaseEstimator):
    """Exposes GNN probabilities (passed as X) to MAPIE."""

    def __init__(self, n_classes=5):
        self.n_classes = n_classes

    def fit(self, X, y=None):
        self.classes_ = np.arange(self.n_classes)
        self.n_features_in_ = self.n_classes
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        total = X.sum(1, keepdims=True)
        # MAPIE probes the estimator with an all-zero row: return it unchanged
        return np.divide(X, total, out=X.copy(), where=total > 0)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def calibrate(probs, y, confidence=0.9):
    mapie = SplitConformalClassifier(estimator=Precomputed(probs.shape[1]).fit(probs),
                                     confidence_level=confidence, prefit=True)
    return mapie.conformalize(probs, y)


def prediction_sets(mapie, probs):
    """Boolean matrix (n, classes). The top class is always kept, so no set is empty."""
    _, sets = mapie.predict_set(probs)
    sets = np.asarray(sets)[:, :, 0].astype(bool)
    sets[np.arange(len(probs)), probs.argmax(1)] = True
    return sets
