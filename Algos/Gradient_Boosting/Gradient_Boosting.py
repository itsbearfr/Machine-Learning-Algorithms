"""Gradient boosting from scratch with NumPy."""

import numpy as np


def regression_stump(X, residual):
    n = len(residual)
    sizes = np.arange(1, n)
    best = -np.inf
    rule = (0, 0, residual.mean(), residual.mean())
    for j in range(X.shape[1]):
        order = X[:, j].argsort()
        sorted_x = X[order, j]
        left = residual[order].cumsum()[:-1]
        right = residual.sum() - left
        score = left**2 / sizes + right**2 / (n - sizes)
        score[sorted_x[1:] == sorted_x[:-1]] = -np.inf
        i = score.argmax()
        if score[i] > best:
            best = score[i]
            split = sorted_x[i:i + 2].mean()
            rule = j, split, left[i] / sizes[i], right[i] / (n - sizes[i])
    return rule


def correction(X, rule):
    j, split, left, right = rule
    return np.where(X[:, j] <= split, left, right)


class GradientBoosting:
    def __init__(self, n_estimators=100, lr=0.1):
        self.n_estimators = n_estimators
        self.lr = lr

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.base = y.mean()
        prediction = np.full(len(y), self.base)
        self.rules = []
        for _ in range(self.n_estimators):
            # The negative gradient for squared loss is the residual.
            rule = regression_stump(X, y - prediction)
            prediction += self.lr * correction(X, rule)
            self.rules.append(rule)
        return self

    def predict(self, X):
        X = np.asarray(X)
        prediction = np.full(len(X), self.base)
        for rule in self.rules:
            prediction += self.lr * correction(X, rule)
        return prediction


if __name__ == "__main__":
    from sklearn.ensemble import GradientBoostingRegressor as SklearnModel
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

    model = GradientBoosting().fit(X_train, y_train)
    reference = SklearnModel(max_depth=1, random_state=42).fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    print(f"NumPy RMSE = {root_mean_squared_error(y_test, pred):.3f}")
    print(f"scikit-learn RMSE = {root_mean_squared_error(y_test, expected):.3f}")
    np.testing.assert_allclose(pred, expected, atol=0.0001)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.scatter(y_test, pred, color="#127c84", alpha=0.75)
    limits = [y_test.min(), y_test.max()]
    ax.plot(limits, limits, "--", color="#b45309", label="Perfect prediction")
    ax.set(title="Gradient boosting", xlabel="Observed target", ylabel="Predicted target")
    ax.legend()
    plt.show()
