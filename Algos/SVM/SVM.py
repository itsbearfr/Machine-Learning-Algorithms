"""Support vector machines from scratch with NumPy."""

import numpy as np


def linear(X, Z):
    return X @ Z.T


def rbf(X, Z, gamma=1.0):
    distance = np.sum((X[:, None, :] - Z[None, :, :])**2, axis=2)
    return np.exp(-gamma * distance)


def fit_svm(X, y, kernel, C=1.0, tol=1e-6):
    t = 2.0 * y - 1
    K = kernel(X, X)
    # Signed dual weights beta = label * alpha, where 0 <= alpha <= C.
    lower, upper = np.minimum(0, C * t), np.maximum(0, C * t)
    beta = np.zeros(len(y))
    grad = t.copy()
    for _ in range(50000):
        i = np.argmax(np.where(beta < upper - 1e-10, grad, -np.inf))
        j = np.argmin(np.where(beta > lower + 1e-10, grad, np.inf))
        gap = grad[i] - grad[j]
        if gap <= tol:
            return beta, (grad[i] + grad[j]) / 2
        # Increase one coefficient and decrease another to keep their sum zero.
        curvature = K[i, i] + K[j, j] - 2 * K[i, j]
        step = min(gap / max(curvature, 1e-12), upper[i] - beta[i], beta[j] - lower[j])
        beta[i] += step
        beta[j] -= step
        grad -= step * (K[:, i] - K[:, j])
    raise RuntimeError("Pair updates did not converge")


class SVM:
    def __init__(self, kernel="rbf", C=1.0, gamma=1.0):
        if kernel not in ("linear", "rbf") or C <= 0 or gamma <= 0:
            raise ValueError("Use a linear or rbf kernel with positive C and gamma")
        self.kernel = kernel
        self.C = C
        self.gamma = gamma

    def similarity(self, X, Z):
        if self.kernel == "linear":
            return linear(X, Z)
        return rbf(X, Z, self.gamma)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes, labels = np.unique(y, return_inverse=True)
        if len(self.classes) != 2:
            raise ValueError("This example requires two classes")
        beta, self.bias = fit_svm(X, labels, self.similarity, self.C)
        keep = np.abs(beta) > 1e-9
        self.support_vectors = X[keep]
        self.coefficients = beta[keep]
        return self

    def predict(self, X):
        K = self.similarity(np.asarray(X), self.support_vectors)
        scores = K @ self.coefficients + self.bias
        return self.classes[(scores >= 0).astype(int)]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score
    from sklearn.svm import SVC

    X, y = make_moons(n_samples=400, noise=0.21, random_state=7)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)
    u, v = np.meshgrid(np.linspace(-2.8, 2.8, 125), np.linspace(-2.8, 2.8, 125))
    grid = np.column_stack([u.ravel(), v.ravel()])

    def boundary(ax, predict, title):
        labels = predict(grid).reshape(u.shape)
        ax.contourf(u, v, labels, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.24)
        ax.scatter(*X_test.T, c=y_test, cmap="coolwarm", edgecolor="white", s=32)
        ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2", xticks=[], yticks=[])

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    for ax, kernel in zip(axes, ["linear", "rbf"]):
        model = SVM(kernel=kernel).fit(X_train, y_train)
        ref = SVC(kernel=kernel, gamma=1.0, tol=1e-6).fit(X_train, y_train)
        pred = model.predict(X_test)
        expected = ref.predict(X_test)
        np.testing.assert_array_equal(pred, expected)
        print(f"{kernel} | NumPy {accuracy_score(y_test, pred):.1%} | sklearn {ref.score(X_test, y_test):.1%}")
        boundary(ax, model.predict, kernel.upper())
    plt.show()
