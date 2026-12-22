"""K-means from scratch with NumPy."""

import numpy as np


def assign(X, centers):
    d2 = np.sum((X[:, None, :] - centers[None, :, :])**2, axis=2)
    return d2.argmin(axis=1), d2.min(axis=1).sum()


def kmeans(X, initial, max_steps=100):
    centers = initial.copy()
    history = []
    for _ in range(max_steps):
        labels, inertia = assign(X, centers)
        history.append(inertia)
        updated = centers.copy()
        for j in range(len(centers)):
            members = X[labels == j]
            if len(members):
                updated[j] = members.mean(axis=0)
        if np.allclose(updated, centers):
            labels, inertia = assign(X, updated)
            return updated, labels, history + [inertia]
        centers = updated
    raise RuntimeError("K-means did not converge")


class KMeans:
    def __init__(self, k=3, max_steps=100, seed=42):
        self.k = k
        self.max_steps = max_steps
        self.seed = seed

    def fit(self, X, initial=None):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.k <= len(X):
            raise ValueError("k must be between 1 and the number of points")
        if initial is None:
            rng = np.random.default_rng(self.seed)
            initial = X[rng.choice(len(X), self.k, replace=False)]
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (self.k, X.shape[1]):
            raise ValueError("Give one initial center per cluster")
        self.centers, self.labels, self.history = kmeans(X, initial, self.max_steps)
        return self

    def predict(self, X):
        return assign(np.asarray(X), self.centers)[0]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_blobs
    from sklearn.cluster import KMeans as SklearnKMeans

    X, _ = make_blobs(n_samples=300, centers=[(-3, -2), (0, 3), (4, -1)],
                      cluster_std=0.95, random_state=42)
    initial = np.array([[-2., 2.], [0., 0.], [2., 1.]])
    print("Initial centers", initial, sep="\n")
    model = KMeans(k=3).fit(X, initial)
    centers, labels, history = model.centers, model.labels, model.history
    assert np.all(np.diff(history) <= 1e-8)
    print(f"NumPy inertia = {history[-1]:.2f}")
    from sklearn.metrics import adjusted_rand_score

    ref = SklearnKMeans(n_clusters=3, init=initial, n_init=1, tol=0).fit(X)
    np.testing.assert_allclose(history[-1], ref.inertia_)
    assert adjusted_rand_score(labels, ref.labels_) == 1
    print(f"scikit-learn inertia = {ref.inertia_:.2f}")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for ax, current, name in zip(axes, [initial, centers], ["Initial", "Converged"]):
        groups, _ = assign(X, current)
        ax.scatter(*X.T, c=groups, cmap="viridis", s=15, alpha=0.7)
        ax.scatter(*current.T, marker="X", c="black", edgecolor="white", s=135)
        ax.set(title=name, aspect="equal")
    plt.show()
