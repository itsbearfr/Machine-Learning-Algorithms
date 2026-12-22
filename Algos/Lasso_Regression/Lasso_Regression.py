"""Lasso regression from scratch with NumPy."""

import numpy as np


def fit_lasso(X, y, alpha, tol=1e-9):
    Z = X - X.mean(axis=0)
    target = y - y.mean()
    w = np.zeros(Z.shape[1])
    for _ in range(20000):
        old = w.copy()
        for j, x in enumerate(Z.T):
            if not x.any():
                continue
            partial = target - Z @ w + w[j] * x
            score = x @ partial / len(x)
            w[j] = np.sign(score) * max(abs(score) - alpha, 0) / np.mean(x**2)
        if np.max(abs(w - old)) < tol:
            return w, y.mean() - X.mean(axis=0) @ w
    raise RuntimeError("Coordinate descent did not converge")


class LassoRegression:
    def __init__(self, alpha=0.15):
        if alpha < 0:
            raise ValueError("alpha must be nonnegative")
        self.alpha = alpha

    def fit(self, X, y):
        self.weights, self.bias = fit_lasso(np.asarray(X), np.asarray(y), self.alpha)
        return self

    def predict(self, X):
        return np.asarray(X) @ self.weights + self.bias


if __name__ == "__main__":
    from sklearn.linear_model import Lasso as SklearnModel
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import root_mean_squared_error

    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LassoRegression().fit(X_train, y_train)
    reference = SklearnModel(alpha=0.15, tol=1e-10, max_iter=20000).fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    print(f"NumPy RMSE = {root_mean_squared_error(y_test, pred):.3f}")
    print(f"scikit-learn RMSE = {root_mean_squared_error(y_test, expected):.3f}")
    np.testing.assert_allclose(pred, expected, atol=0.0001)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.scatter(y_test, pred, color="#127c84", alpha=0.75)
    limits = [y_test.min(), y_test.max()]
    ax.plot(limits, limits, "--", color="#b45309", label="Perfect prediction")
    ax.set(title="Lasso regression", xlabel="Observed target", ylabel="Predicted target")
    ax.legend()
    plt.show()
