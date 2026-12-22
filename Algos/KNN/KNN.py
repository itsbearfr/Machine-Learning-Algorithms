"""K-nearest neighbors from scratch with NumPy."""

import numpy as np


class KNN:
    def __init__(self, k=7):
        self.k = k

    def fit(self, X, y):
        if not 1 <= self.k <= len(X):
            raise ValueError("k must be between 1 and the training size")
        self.X_train = np.asarray(X, dtype=float)
        self.classes, self.labels = np.unique(y, return_inverse=True)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        predictions = []
        # Batch the distance calculations to limit memory use.
        for start in range(0, len(X), 256):
            delta = X[start:start + 256, None, :] - self.X_train
            distances = np.sum(delta**2, axis=2)
            nearest = np.argpartition(distances, self.k - 1, axis=1)[:, :self.k]
            for neighbors in nearest:
                votes = np.bincount(self.labels[neighbors])
                predictions.append(self.classes[votes.argmax()])
        return np.asarray(predictions)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.neighbors import KNeighborsClassifier as SklearnModel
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

    model = KNN(k=7).fit(X_train, y_train)
    reference = SklearnModel(n_neighbors=7).fit(X_train, y_train)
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
    ax.set(title="K-nearest neighbors", xlabel="Feature 1", ylabel="Feature 2")
    plt.show()
