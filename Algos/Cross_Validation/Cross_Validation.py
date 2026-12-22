"""Cross-validation from scratch with NumPy."""

import numpy as np


if __package__:
    from ..KNN.KNN import KNN
else:
    # Direct execution places only this script's folder on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from Algos.KNN.KNN import KNN


def standardize(train, other):
    center, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1
    return (train - center) / scale, (other - center) / scale


def evaluate(X, y, candidates, folds):
    scores = np.empty((len(candidates), len(folds)))
    for col, (train, valid) in enumerate(folds):
        # Compute scaling statistics separately in each training fold.
        A, B = standardize(X[train], X[valid])
        for row, k in enumerate(candidates):
            predictions = KNN(k).fit(A, y[train]).predict(B)
            scores[row, col] = np.mean(predictions == y[valid])
    return scores


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_circles
    from sklearn.model_selection import train_test_split, StratifiedKFold

    X, y = make_circles(n_samples=600, factor=0.45, noise=0.16, random_state=21)
    X[:, 0] *= 25
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_train, y_train))
    candidates = [1, 3, 5, 7, 11, 15, 21, 31, 51]
    print("Training rows per fold =", len(folds[0][0]))
    scores = evaluate(X_train, y_train, candidates, folds)
    means = scores.mean(axis=1)
    best_k = candidates[means.argmax()]
    print(f"Selected k = {best_k}, mean validation accuracy = {means.max():.1%}")
    from sklearn.model_selection import GridSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = make_pipeline(StandardScaler(), KNeighborsClassifier())
    search = GridSearchCV(pipeline, {"kneighborsclassifier__n_neighbors": candidates},
                          cv=folds, scoring="accuracy").fit(X_train, y_train)
    for i in range(len(folds)):
        np.testing.assert_allclose(scores[:, i], search.cv_results_[f"split{i}_test_score"])
    assert search.best_params_["kneighborsclassifier__n_neighbors"] == best_k
    plt.figure(figsize=(7, 3))
    plt.errorbar(candidates, means, yerr=scores.std(axis=1), fmt="o-", capsize=4, color="#087e83")
    plt.xlabel("Number of neighbors")
    plt.ylabel("Validation accuracy")

    A, B = standardize(X_train, X_test)
    pred = KNN(best_k).fit(A, y_train).predict(B)
    np.testing.assert_array_equal(pred, search.predict(X_test))
    print(f"Held-out accuracy = {np.mean(pred == y_test):.1%}")
    plt.show()
