"""Principal component analysis from scratch with NumPy."""

import numpy as np


class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if len(X) < 2 or not 1 <= self.n_components <= X.shape[1]:
            raise ValueError("Check the sample and component counts")
        self.mean = X.mean(axis=0)
        centered = X - self.mean
        covariance = centered.T @ centered / (len(X) - 1)
        values, vectors = np.linalg.eigh(covariance)
        order = values.argsort()[::-1]
        if values.sum() <= 0:
            raise ValueError("The data must have nonzero variance")
        self.components = vectors[:, order[:self.n_components]].T
        self.variance_ratio = values[order[:self.n_components]] / values.sum()
        return self

    def transform(self, X):
        return (np.asarray(X) - self.mean) @ self.components.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_wine
    from sklearn.decomposition import PCA as SklearnPCA
    from sklearn.preprocessing import StandardScaler

    X, y = load_wine(return_X_y=True)
    Z = StandardScaler().fit_transform(X)
    print("Standardized data shape =", Z.shape)
    model = PCA(2).fit(Z)
    projected = model.transform(Z)
    axes = model.components.T
    ratio = PCA(Z.shape[1]).fit(Z).variance_ratio
    print(f"NumPy variance retained = {model.variance_ratio.sum():.1%}")
    ref = SklearnPCA(n_components=2, svd_solver="full").fit(Z)
    print(f"scikit-learn variance retained = {ref.explained_variance_ratio_.sum():.1%}")
    np.testing.assert_allclose(model.variance_ratio, ref.explained_variance_ratio_)
    np.testing.assert_allclose(axes @ axes.T, ref.components_.T @ ref.components_, atol=1e-10)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for c in np.unique(y):
        ax[0].scatter(*projected[y == c].T, label=f"Class {c}", alpha=0.75, s=20)
    ax[0].set(xlabel="PC1", ylabel="PC2", title="Wine samples")
    ax[0].legend(fontsize=8)
    ax[1].plot(np.arange(1, len(ratio) + 1), ratio.cumsum(), "o-", color="#087e83")
    ax[1].axhline(0.9, color="#c05b31", linestyle="--")
    ax[1].set(xlabel="Components retained", ylabel="Cumulative variance fraction",
              title="Variance retained", ylim=(0, 1.05))
    plt.show()
