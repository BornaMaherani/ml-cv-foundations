"""Reproducible benchmarks comparing from-scratch estimators against scikit-learn."""

from __future__ import annotations

from sklearn.datasets import load_iris, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from from_scratch.knn import KNNClassifier
from from_scratch.logistic_regression import WeightedLogisticRegression


def benchmark_knn() -> None:
    print("=== 1. From-Scratch KNN vs scikit-learn (Iris Dataset) ===")
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    param_grid = {
        "n_neighbors": [3, 5, 7, 9, 11],
        "metric": ["euclidean", "manhattan"],
        "weighted": [False, True],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(KNNClassifier(), param_grid=param_grid, cv=cv, scoring="accuracy")
    gs.fit(X_train_s, y_train)

    custom_acc = accuracy_score(y_test, gs.best_estimator_.predict(X_test_s))
    sk_knn = KNeighborsClassifier(
        n_neighbors=gs.best_params_["n_neighbors"],
        metric=gs.best_params_["metric"],
        weights="distance" if gs.best_params_["weighted"] else "uniform",
    ).fit(X_train_s, y_train)
    sk_acc = accuracy_score(y_test, sk_knn.predict(X_test_s))

    print(f"Best CV params       : {gs.best_params_} (CV Acc: {gs.best_score_:.4f})")
    print(f"Custom KNN Test Acc  : {custom_acc:.4f}")
    print(f"Sklearn KNN Test Acc : {sk_acc:.4f}\n")


def benchmark_logistic_regression() -> None:
    print("=== 2. From-Scratch Class-Weighted Logistic Regression vs scikit-learn ===")
    X, y = make_classification(
        n_samples=2000,
        n_features=12,
        n_informative=8,
        weights=[0.85, 0.15],
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    custom_lr = WeightedLogisticRegression(
        learning_rate=0.05, epochs=2000, l2_reg=1e-3, class_weight="balanced"
    ).fit(X_train_s, y_train)
    sk_lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42).fit(
        X_train_s, y_train
    )

    y_custom = custom_lr.predict(X_test_s)
    y_sk = sk_lr.predict(X_test_s)

    print(
        f"Custom LR  -> Acc: {accuracy_score(y_test, y_custom):.4f} | "
        f"Macro-F1: {f1_score(y_test, y_custom, average='macro'):.4f}"
    )
    print(
        f"Sklearn LR -> Acc: {accuracy_score(y_test, y_sk):.4f} | "
        f"Macro-F1: {f1_score(y_test, y_sk, average='macro'):.4f}\n"
    )


if __name__ == "__main__":
    benchmark_knn()
    benchmark_logistic_regression()
