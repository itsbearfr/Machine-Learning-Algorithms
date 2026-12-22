"""Linear regression from scratch with NumPy."""

import numpy as np


class LinearRegression:
    def __init__(self, lr=0.2, n_iters=6000):
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.weights = np.zeros(X.shape[1])
        self.bias = y.mean()
        for _ in range(self.n_iters):
            # Gradient of half the mean squared error.
            residual = X @ self.weights + self.bias - y
            self.weights -= self.lr * (X.T @ residual) / len(X)
            self.bias -= self.lr * residual.mean()
        return self

    def predict(self, X):
        return np.asarray(X) @ self.weights + self.bias


if __name__ == "__main__":
    from sklearn.linear_model import LinearRegression as SklearnModel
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

    model = LinearRegression().fit(X_train, y_train)
    reference = SklearnModel().fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    print(f"NumPy RMSE = {root_mean_squared_error(y_test, pred):.3f}")
    print(f"scikit-learn RMSE = {root_mean_squared_error(y_test, expected):.3f}")
    np.testing.assert_allclose(pred, expected, atol=0.001)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.scatter(y_test, pred, color="#127c84", alpha=0.75)
    limits = [y_test.min(), y_test.max()]
    ax.plot(limits, limits, "--", color="#b45309", label="Perfect prediction")
    ax.set(title="Linear regression", xlabel="Observed target", ylabel="Predicted target")
    ax.legend()
    plt.show()
