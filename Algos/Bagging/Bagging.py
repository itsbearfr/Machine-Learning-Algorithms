"""Bagging from scratch with NumPy."""

import numpy as np


if __package__:
    from ..Decision_Tree.Decision_Tree import DecisionTree
else:
    # Direct execution places only this script's folder on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from Algos.Decision_Tree.Decision_Tree import DecisionTree


class Bagging:
    def __init__(self, n_trees=40, max_depth=6, seed=42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X)
        self.classes, labels = np.unique(y, return_inverse=True)
        if len(self.classes) != 2:
            raise ValueError("This example requires two classes")
        features = X.shape[1]
        rng = np.random.default_rng(self.seed)
        self.trees = []
        for _ in range(self.n_trees):
            sample = rng.integers(len(X), size=len(X))
            tree = DecisionTree(self.max_depth, features, seed=rng)
            self.trees.append(tree.fit(X[sample], labels[sample]))
        return self

    def predict(self, X):
        # A bootstrap sample may contain just one class.
        scores = np.zeros(len(X))
        for tree in self.trees:
            if len(tree.classes) == 1:
                scores += tree.classes[0]
            else:
                scores += tree.predict_proba(X)[:, 1]
        return self.classes[(scores / len(self.trees) > 0.5).astype(int)]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.ensemble import BaggingClassifier as SklearnModel
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    X, y = make_moons(n_samples=400, noise=0.21, random_state=7)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    model = Bagging().fit(X_train, y_train)
    reference = SklearnModel(
        estimator=DecisionTreeClassifier(max_depth=6), n_estimators=40, random_state=42
    ).fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    agreement = np.mean(pred == expected)
    print(f"NumPy accuracy = {np.mean(pred == y_test):.1%}")
    print(f"scikit-learn accuracy = {np.mean(expected == y_test):.1%}")
    print(f"Prediction agreement = {agreement:.1%}")
    assert agreement >= 0.90

    # Color the decision regions and overlay the true labels of the test points.
    u, v = np.meshgrid(np.linspace(-2.8, 2.8, 125), np.linspace(-2.8, 2.8, 125))
    labels = model.predict(np.column_stack([u.ravel(), v.ravel()]))
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.contourf(u, v, labels.reshape(u.shape), levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.24)
    ax.scatter(*X_test.T, c=y_test, cmap="coolwarm", edgecolor="white", s=36)
    ax.set(title="Bagging", xlabel="Feature 1", ylabel="Feature 2")
    plt.show()
