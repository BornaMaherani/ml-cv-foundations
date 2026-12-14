"""From-scratch NumPy K-Nearest Neighbors classifier compatible with scikit-learn."""

from __future__ import annotations

from collections import Counter
from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class KNNClassifier(BaseEstimator, ClassifierMixin):
    """K-Nearest Neighbors classifier implemented from scratch with NumPy.

    Fully compatible with scikit-learn Pipelines, KFold, and GridSearchCV.

    Args:
        n_neighbors: Number of nearest neighbors used for voting.
        metric: Distance metric ('euclidean' or 'manhattan').
        weighted: If True, weight neighbor votes by inverse distance 1 / (d + eps).
    """

    def __init__(
        self,
        n_neighbors: int = 3,
        metric: Literal["euclidean", "manhattan"] = "euclidean",
        weighted: bool = False,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weighted = weighted

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if self.n_neighbors < 1 or self.n_neighbors > X_arr.shape[0]:
            raise ValueError("n_neighbors must satisfy 1 <= n_neighbors <= n_samples.")

        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self.classes_ = np.unique(y_arr)
        return self

    def _pairwise_distances(self, X: np.ndarray) -> np.ndarray:
        """Compute distance matrix of shape (n_query, n_train)."""
        diff = X[:, np.newaxis, :] - self.X_train_[np.newaxis, :, :]
        if self.metric == "euclidean":
            return np.sqrt(np.sum(diff**2, axis=2))
        if self.metric == "manhattan":
            return np.sum(np.abs(diff), axis=2)
        raise ValueError(f"Unsupported metric '{self.metric}'. Use 'euclidean' or 'manhattan'.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "X_train_"):
            raise RuntimeError("KNNClassifier must be fitted before calling predict().")

        X_arr = np.asarray(X, dtype=np.float64)
        dist_matrix = self._pairwise_distances(X_arr)
        nn_indices = np.argsort(dist_matrix, axis=1)[:, : self.n_neighbors]

        predictions = []
        eps = 1e-10
        for row_idx, k_idx in enumerate(nn_indices):
            k_labels = self.y_train_[k_idx]
            if not self.weighted:
                most_common = Counter(k_labels).most_common(1)[0][0]
                predictions.append(most_common)
            else:
                k_dists = dist_matrix[row_idx, k_idx]
                weights = 1.0 / (k_dists + eps)
                scores: dict = {}
                for label, w in zip(k_labels, weights):
                    scores[label] = scores.get(label, 0.0) + float(w)
                predictions.append(max(scores, key=scores.get))

        return np.asarray(predictions)
