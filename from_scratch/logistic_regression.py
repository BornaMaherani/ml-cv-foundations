"""From-scratch NumPy Logistic Regression with class-weighted cross-entropy and L2."""

from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class WeightedLogisticRegression(BaseEstimator, ClassifierMixin):
    """Binary Logistic Regression trained via batch Gradient Descent.

    Supports class-imbalance handling via sample weighting and optional L2 penalty.

    Args:
        learning_rate: Step size for gradient descent updates.
        epochs: Number of full-batch gradient iterations.
        l2_reg: L2 regularization strength (0.0 disables regularization).
        class_weight: None, 'balanced', or explicit dict {0: w0, 1: w1}.
        threshold: Decision threshold on predicted positive probability.
    """

    def __init__(
        self,
        learning_rate: float = 0.05,
        epochs: int = 2000,
        l2_reg: float = 0.0,
        class_weight: Optional[Union[str, Dict[int, float]]] = None,
        threshold: float = 0.5,
    ) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_reg = l2_reg
        self.class_weight = class_weight
        self.threshold = threshold

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def _compute_sample_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight is None:
            return np.ones(len(y), dtype=np.float64)
        if self.class_weight == "balanced":
            n = len(y)
            n0 = max(1, int(np.sum(y == 0)))
            n1 = max(1, int(np.sum(y == 1)))
            weights_map = {0: n / (2.0 * n0), 1: n / (2.0 * n1)}
        elif isinstance(self.class_weight, dict):
            weights_map = self.class_weight
        else:
            raise ValueError("class_weight must be None, 'balanced', or a dict {0: w0, 1: w1}.")
        return np.array([weights_map[int(label)] for label in y], dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WeightedLogisticRegression":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0
        self.classes_ = np.array([0, 1])
        self.loss_history_: list[float] = []

        sample_weights = self._compute_sample_weights(y_arr)
        eps = 1e-15

        for _ in range(self.epochs):
            logits = X_arr @ self.weights_ + self.bias_
            probs = self._sigmoid(logits)

            weighted_err = sample_weights * (probs - y_arr)
            dw = (X_arr.T @ weighted_err) / n_samples + self.l2_reg * self.weights_
            db = float(np.sum(weighted_err) / n_samples)

            self.weights_ -= self.learning_rate * dw
            self.bias_ -= self.learning_rate * db

            p_safe = np.clip(probs, eps, 1.0 - eps)
            ce = -np.mean(
                sample_weights * (y_arr * np.log(p_safe) + (1.0 - y_arr) * np.log(1.0 - p_safe))
            )
            reg_term = 0.5 * self.l2_reg * float(np.sum(self.weights_**2))
            self.loss_history_.append(float(ce + reg_term))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "weights_"):
            raise RuntimeError("Model must be fitted before calling predict_proba().")
        X_arr = np.asarray(X, dtype=np.float64)
        p1 = self._sigmoid(X_arr @ self.weights_ + self.bias_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)
