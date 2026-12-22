"""Ridge regression from scratch with NumPy."""

import numpy as np


def fit_ridge(X, y, alpha):
    centered = X - X.mean(axis=0)
    if alpha == 0:
        w = np.linalg.lstsq(centered, y - y.mean(), rcond=None)[0]
        return w, y.mean() - X.mean(axis=0) @ w
    left = centered.T @ centered + alpha * np.eye(X.shape[1])
    w = np.linalg.solve(left, centered.T @ (y - y.mean()))
    return w, y.mean() - X.mean(axis=0) @ w


class RidgeRegression:
    def __init__(self, alpha=5):
        if alpha < 0:
            raise ValueError("alpha must be nonnegative")
        self.alpha = alpha

    def fit(self, X, y):
        self.weights, self.bias = fit_ridge(np.asarray(X), np.asarray(y), self.alpha)
        return self

    def predict(self, X):
        return np.asarray(X) @ self.weights + self.bias


if __name__ == "__main__":
    from sklearn.linear_model import Ridge as SklearnModel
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

    model = RidgeRegression().fit(X_train, y_train)
    reference = SklearnModel(alpha=5).fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    print(f"NumPy RMSE = {root_mean_squared_error(y_test, pred):.3f}")
    print(f"scikit-learn RMSE = {root_mean_squared_error(y_test, expected):.3f}")
    np.testing.assert_allclose(pred, expected, atol=0.0001)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.scatter(y_test, pred, color="#127c84", alpha=0.75)
    limits = [y_test.min(), y_test.max()]
    ax.plot(limits, limits, "--", color="#b45309", label="Perfect prediction")
    ax.set(title="Ridge regression", xlabel="Observed target", ylabel="Predicted target")
    ax.legend()
    plt.show()
