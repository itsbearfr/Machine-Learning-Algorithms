"""Logistic regression from scratch with NumPy."""

import numpy as np


class LogisticRegression:
    def __init__(self, lr=0.5, n_iters=1500, C=1.0):
        self.lr = lr
        self.n_iters = n_iters
        self.C = C

    def fit(self, X, y):
        X = np.asarray(X)
        self.classes, labels = np.unique(y, return_inverse=True)
        if len(self.classes) != 2:
            raise ValueError("This example requires two classes")
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        for _ in range(self.n_iters):
            error = self.predict_proba(X)[:, 1] - labels
            # Apply L2 regularization to weights only.
            gradient = (X.T @ error + self.weights / self.C) / len(X)
            self.weights -= self.lr * gradient
            self.bias -= self.lr * error.mean()
        return self

    def predict_proba(self, X):
        scores = np.asarray(X) @ self.weights + self.bias
        p = np.exp(-np.logaddexp(0, -scores))
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        positive = self.predict_proba(X)[:, 1] >= threshold
        return self.classes[positive.astype(int)]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression as SklearnModel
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

    model = LogisticRegression().fit(X_train, y_train)
    reference = SklearnModel(tol=1e-10).fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    agreement = np.mean(pred == expected)
    print(f"NumPy accuracy = {np.mean(pred == y_test):.1%}")
    print(f"scikit-learn accuracy = {np.mean(expected == y_test):.1%}")
    print(f"Prediction agreement = {agreement:.1%}")
    assert agreement == 1.0
    np.testing.assert_allclose(model.predict_proba(X_test), reference.predict_proba(X_test), atol=1e-5)

    # Color the decision regions and overlay the true labels of the test points.
    u, v = np.meshgrid(np.linspace(-2.8, 2.8, 125), np.linspace(-2.8, 2.8, 125))
    labels = model.predict(np.column_stack([u.ravel(), v.ravel()]))
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.contourf(u, v, labels.reshape(u.shape), levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.24)
    ax.scatter(*X_test.T, c=y_test, cmap="coolwarm", edgecolor="white", s=36)
    ax.set(title="Logistic regression", xlabel="Feature 1", ylabel="Feature 2")
    plt.show()
