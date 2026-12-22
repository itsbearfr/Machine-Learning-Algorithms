"""DBSCAN from scratch with NumPy."""

import numpy as np


def dbscan(D, eps, min_samples):
    neighbors = D <= eps
    core = neighbors.sum(axis=1) >= min_samples
    labels = np.full(len(D), -1)
    group = 0
    for seed in np.flatnonzero(core):
        if labels[seed] != -1:
            continue
        stack = [seed]
        labels[seed] = group
        while stack:
            current = stack.pop()
            new = np.flatnonzero(neighbors[current] & (labels == -1))
            labels[new] = group
            stack.extend(new[core[new]])
        group += 1
    return labels


class DBSCAN:
    def __init__(self, eps=0.2, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X):
        if self.eps <= 0 or self.min_samples < 1:
            raise ValueError("Use positive eps and min_samples")
        X = np.asarray(X, dtype=float)
        distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        self.labels = dbscan(distances, self.eps, self.min_samples)
        return self

    def fit_predict(self, X):
        return self.fit(X).labels


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.cluster import DBSCAN as SklearnModel
    from sklearn.datasets import make_moons
    from sklearn.metrics import adjusted_rand_score

    X, _ = make_moons(n_samples=200, noise=0.045, random_state=42)
    X = np.vstack([X, [[-1.4, -0.65], [0.5, 1.5], [2.35, 1.1]]])
    labels = DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
    reference = SklearnModel(eps=0.2, min_samples=5).fit_predict(X)
    score = adjusted_rand_score(reference, labels)
    print(f"Adjusted Rand index against scikit-learn = {score:.3f}")
    assert score == 1
    np.testing.assert_array_equal(labels == -1, reference == -1)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for group in np.unique(labels):
        points = X[labels == group]
        if group == -1:
            ax.scatter(*points.T, marker="x", color="black", label="Noise")
        else:
            ax.scatter(*points.T, s=18, label=f"Group {group + 1}")
    ax.set(title="DBSCAN", aspect="equal")
    ax.legend(fontsize=8)
    plt.show()
