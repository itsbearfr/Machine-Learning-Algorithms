"""Agglomerative clustering from scratch with NumPy."""

import numpy as np


def single_linkage(D, k):
    labels = np.arange(len(D))
    rows, cols = np.triu_indices(len(D), 1)
    remaining = len(D)
    for index in np.argsort(D[rows, cols]):
        if remaining == k:
            break
        a, b = labels[rows[index]], labels[cols[index]]
        if a != b:
            labels[labels == b] = a
            remaining -= 1
    return np.unique(labels, return_inverse=True)[1]


class AgglomerativeClustering:
    def __init__(self, n_clusters=2):
        self.n_clusters = n_clusters

    def fit(self, X):
        if not 1 <= self.n_clusters <= len(X):
            raise ValueError("Invalid number of clusters")
        X = np.asarray(X, dtype=float)
        distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        self.labels = single_linkage(distances, self.n_clusters)
        return self

    def fit_predict(self, X):
        return self.fit(X).labels


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.cluster import AgglomerativeClustering as SklearnModel
    from sklearn.datasets import make_moons
    from sklearn.metrics import adjusted_rand_score

    X, _ = make_moons(n_samples=200, noise=0.045, random_state=42)
    X = np.vstack([X, [[-1.4, -0.65], [0.5, 1.5], [2.35, 1.1]]])
    labels = AgglomerativeClustering(n_clusters=2).fit_predict(X)
    reference = SklearnModel(n_clusters=2, linkage="single").fit_predict(X)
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
    ax.set(title="Agglomerative clustering", aspect="equal")
    ax.legend(fontsize=8)
    plt.show()
