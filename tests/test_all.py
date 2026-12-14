"""Unit tests for CIFAR-10 models, Grad-CAM, and from-scratch ML estimators."""

from __future__ import annotations

import unittest

import numpy as np
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import GridSearchCV
import torch

from from_scratch.knn import KNNClassifier
from from_scratch.logistic_regression import WeightedLogisticRegression
from vision_cifar10.gradcam import GradCAM
from vision_cifar10.models import CustomCNN, ResNetCustom, build_resnet18_transfer


class TestVisionModules(unittest.TestCase):
    def test_custom_cnn_and_resnet_shapes(self) -> None:
        x = torch.randn(2, 3, 32, 32)
        self.assertEqual(CustomCNN(num_classes=10)(x).shape, (2, 10))
        self.assertEqual(ResNetCustom(num_classes=10)(x).shape, (2, 10))

        resnet18 = build_resnet18_transfer(num_classes=10, pretrained=False)
        x_large = torch.randn(2, 3, 224, 224)
        self.assertEqual(resnet18(x_large).shape, (2, 10))

    def test_gradcam_output_shape_and_bounds(self) -> None:
        model = ResNetCustom(num_classes=10)
        grad_cam = GradCAM(model, model.layer3[-1])
        x = torch.randn(1, 3, 32, 32)
        heatmap, pred_idx = grad_cam(x)
        grad_cam.remove_hooks()

        self.assertEqual(heatmap.shape, (32, 32))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)
        self.assertIn(pred_idx, range(10))


class TestFromScratchEstimators(unittest.TestCase):
    def test_knn_gridsearch_compatibility(self) -> None:
        iris = load_iris()
        gs = GridSearchCV(
            KNNClassifier(),
            param_grid={
                "n_neighbors": [3, 5],
                "metric": ["euclidean", "manhattan"],
                "weighted": [False, True],
            },
            cv=3,
        )
        gs.fit(iris.data, iris.target)
        self.assertGreater(gs.best_score_, 0.90)

    def test_weighted_logistic_regression_convergence(self) -> None:
        from sklearn.linear_model import LogisticRegression

        X, y = make_classification(
            n_samples=400,
            n_features=6,
            n_informative=4,
            n_clusters_per_class=1,
            class_sep=1.8,
            weights=[0.8, 0.2],
            random_state=0,
        )
        model = WeightedLogisticRegression(
            learning_rate=0.1, epochs=800, l2_reg=1e-3, class_weight="balanced"
        ).fit(X, y)
        sk_model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)

        self.assertLess(model.loss_history_[-1], model.loss_history_[0])
        probs = model.predict_proba(X)
        self.assertEqual(probs.shape, (400, 2))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        acc = float(np.mean(model.predict(X) == y))
        sk_acc = float(np.mean(sk_model.predict(X) == y))
        self.assertGreater(acc, 0.80)
        self.assertAlmostEqual(acc, sk_acc, delta=0.03)


if __name__ == "__main__":
    unittest.main()
