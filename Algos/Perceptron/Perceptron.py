"""Perceptron from scratch with NumPy."""

import numpy as np


class Perceptron:
    def __init__(self, lr=1.0, epochs=20):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        X = np.asarray(X)
        self.classes, labels = np.unique(y, return_inverse=True)
        if len(self.classes) != 2:
            raise ValueError("This example requires two classes")
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        for _ in range(self.epochs):
            mistakes = 0
            for x, target in zip(X, 2 * labels - 1):
                if target * (x @ self.weights + self.bias) <= 0:
                    self.weights += self.lr * target * x
                    self.bias += self.lr * target
                    mistakes += 1
            if not mistakes:
                break
        return self

    def predict(self, X):
        scores = np.asarray(X) @ self.weights + self.bias
        return self.classes[(scores > 0).astype(int)]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.linear_model import Perceptron as SklearnModel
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

    model = Perceptron().fit(X_train, y_train)
    reference = SklearnModel(max_iter=20, shuffle=False, tol=None).fit(X_train, y_train)
    pred = model.predict(X_test)
    expected = reference.predict(X_test)
    agreement = np.mean(pred == expected)
    print(f"NumPy accuracy = {np.mean(pred == y_test):.1%}")
    print(f"scikit-learn accuracy = {np.mean(expected == y_test):.1%}")
    print(f"Prediction agreement = {agreement:.1%}")
    assert agreement == 1.0

    # Color the decision regions and overlay the true labels of the test points.
    u, v = np.meshgrid(np.linspace(-2.8, 2.8, 125), np.linspace(-2.8, 2.8, 125))
    labels = model.predict(np.column_stack([u.ravel(), v.ravel()]))
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.contourf(u, v, labels.reshape(u.shape), levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.24)
    ax.scatter(*X_test.T, c=y_test, cmap="coolwarm", edgecolor="white", s=36)
    ax.set(title="Perceptron", xlabel="Feature 1", ylabel="Feature 2")
    plt.show()
