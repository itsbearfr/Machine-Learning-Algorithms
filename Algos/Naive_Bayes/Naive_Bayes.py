"""Gaussian Naive Bayes from scratch with NumPy."""

import numpy as np


class NaiveBayes:
    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes, counts = np.unique(y, return_counts=True)
        self.means = np.array([X[y == c].mean(axis=0) for c in self.classes])
        self.variances = np.array([X[y == c].var(axis=0) for c in self.classes])
        self.variances += max(1e-9 * X.var(axis=0).max(), 1e-15)
        self.log_prior = np.log(counts / counts.sum())
        return self

    def predict_proba(self, X):
        diff = np.asarray(X)[:, None, :] - self.means
        terms = np.log(2 * np.pi * self.variances) + diff**2 / self.variances
        scores = self.log_prior - 0.5 * terms.sum(axis=2)
        # A common offset cancels during normalization and prevents overflow.
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[self.predict_proba(X).argmax(axis=1)]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.naive_bayes import GaussianNB as SklearnModel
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

    model = NaiveBayes().fit(X_train, y_train)
    reference = SklearnModel().fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    agreement = np.mean(pred == expected)
    print(f"NumPy accuracy = {np.mean(pred == y_test):.1%}")
    print(f"scikit-learn accuracy = {np.mean(expected == y_test):.1%}")
    print(f"Prediction agreement = {agreement:.1%}")
    assert agreement == 1.0
    np.testing.assert_allclose(model.predict_proba(X_test), reference.predict_proba(X_test), atol=1e-9)

    # Color the decision regions and overlay the true labels of the test points.
    u, v = np.meshgrid(np.linspace(-2.8, 2.8, 125), np.linspace(-2.8, 2.8, 125))
    labels = model.predict(np.column_stack([u.ravel(), v.ravel()]))
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.contourf(u, v, labels.reshape(u.shape), levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.24)
    ax.scatter(*X_test.T, c=y_test, cmap="coolwarm", edgecolor="white", s=36)
    ax.set(title="Gaussian Naive Bayes", xlabel="Feature 1", ylabel="Feature 2")
    plt.show()
