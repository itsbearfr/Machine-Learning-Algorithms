"""Decision tree from scratch with NumPy."""

import numpy as np


def gini(p):
    return 2 * p * (1 - p)


def grow(X, y, depth, rng, features):
    n = len(y)
    leaf = float(y.mean())
    if depth == 0 or y.min() == y.max():
        return leaf
    best = None
    best_cost = gini(y.mean())
    # Sort each candidate feature and count positives on each side of the split.
    sizes = np.arange(1, n)
    columns = rng.choice(X.shape[1], features, replace=False)
    for j in columns:
        order = X[:, j].argsort()
        values = X[order, j]
        left = np.cumsum(y[order])[:-1]
        right = y.sum() - left
        cost = (sizes * gini(left / sizes) + (n - sizes) * gini(right / (n - sizes))) / n
        cost[values[:-1] == values[1:]] = np.inf
        i = cost.argmin()
        if cost[i] < best_cost:
            best_cost = cost[i]
            best = j, (values[i] + values[i + 1]) / 2
    if best is None:
        return leaf
    j, threshold = best
    mask = X[:, j] <= threshold
    return (j, threshold, grow(X[mask], y[mask], depth - 1, rng, features),
            grow(X[~mask], y[~mask], depth - 1, rng, features))


def predict_tree(tree, X):
    if isinstance(tree, float):
        return np.full(len(X), tree)
    j, threshold, left, right = tree
    mask = X[:, j] <= threshold
    labels = np.empty(len(X), dtype=float)
    labels[mask] = predict_tree(left, X[mask])
    labels[~mask] = predict_tree(right, X[~mask])
    return labels


class DecisionTree:
    def __init__(self, max_depth=3, max_features=None, seed=42):
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes, labels = np.unique(y, return_inverse=True)
        if len(self.classes) > 2:
            raise ValueError("This tree supports binary classification")
        features = self.max_features or X.shape[1]
        rng = np.random.default_rng(self.seed)
        self.root = grow(X, labels, self.max_depth, rng, features)
        return self

    def predict_proba(self, X):
        if len(self.classes) == 1:
            return np.ones((len(X), 1))
        p = predict_tree(self.root, np.asarray(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes[self.predict_proba(X).argmax(axis=1)]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.tree import DecisionTreeClassifier as SklearnModel
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = make_moons(n_samples=400, noise=0.21, random_state=7)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    model = DecisionTree(max_depth=3).fit(X_train, y_train)
    reference = SklearnModel(max_depth=3, random_state=42).fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    agreement = np.mean(pred == expected)
    print(f"NumPy accuracy = {np.mean(pred == y_test):.1%}")
    print(f"scikit-learn accuracy = {np.mean(expected == y_test):.1%}")
    print(f"Prediction agreement = {agreement:.1%}")
    assert agreement >= 0.95
    assert model.root[0] == reference.tree_.feature[0]
    np.testing.assert_allclose(model.root[1], reference.tree_.threshold[0], atol=1e-6)

    # Color the decision regions and overlay the true labels of the test points.
    u, v = np.meshgrid(np.linspace(-2.8, 2.8, 125), np.linspace(-2.8, 2.8, 125))
    labels = model.predict(np.column_stack([u.ravel(), v.ravel()]))
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.contourf(u, v, labels.reshape(u.shape), levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.24)
    ax.scatter(*X_test.T, c=y_test, cmap="coolwarm", edgecolor="white", s=36)
    ax.set(title="Decision tree", xlabel="Feature 1", ylabel="Feature 2")
    plt.show()
