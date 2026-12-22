"""AdaBoost from scratch with NumPy."""

import numpy as np


def stump(X, t, weights):
    best = np.inf
    majority = 1 if weights[t == 1].sum() > 0.5 else -1
    result = (0, 0, majority, majority)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j])
        values = X[order, j]
        mass = weights[order].cumsum()[:-1]
        positives = (weights[order] * (t[order] == 1)).cumsum()[:-1]
        rest = weights.sum() - mass
        remaining = weights[t == 1].sum() - positives
        cost = positives * (1 - positives / mass) + remaining * (1 - remaining / rest)
        cost[values[1:] == values[:-1]] = np.inf
        i = cost.argmin()
        if cost[i] < best:
            best = cost[i]
            threshold = values[i:i + 2].mean()
            left = 1 if positives[i] > mass[i] / 2 else -1
            right = 1 if remaining[i] > rest[i] / 2 else -1
            result = j, threshold, left, right
    return result


def vote(rule, X):
    j, threshold, left, right = rule
    return np.where(X[:, j] <= threshold, left, right)


def adaboost(X, y, rounds=30):
    t = 2 * y - 1
    weights = np.full(len(t), 1 / len(t))
    rules = []
    for _ in range(rounds):
        rule = stump(X, t, weights)
        labels = vote(rule, X)
        error = weights[labels != t].sum()
        if error >= 0.5:
            break
        a = 0.5 * np.log((1 - error) / max(error, 1e-15))
        rules.append((a, rule))
        if error == 0:
            break
        # Increase the relative weight of each misclassified point.
        weights *= np.exp(-a * t * labels)
        weights /= weights.sum()
    return rules


class AdaBoost:
    def __init__(self, rounds=30):
        self.rounds = rounds

    def fit(self, X, y):
        self.classes, labels = np.unique(y, return_inverse=True)
        if len(self.classes) != 2:
            raise ValueError("This example requires two classes")
        self.rules = adaboost(np.asarray(X), labels, self.rounds)
        if not self.rules:
            raise ValueError("No stump improved on a random guess")
        return self

    def predict(self, X):
        X = np.asarray(X)
        score = sum(a * vote(rule, X) for a, rule in self.rules)
        return self.classes[(score > 0).astype(int)]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.ensemble import AdaBoostClassifier as SklearnModel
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

    model = AdaBoost().fit(X_train, y_train)
    reference = SklearnModel(n_estimators=30, random_state=42).fit(X_train, y_train)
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
    ax.set(title="AdaBoost", xlabel="Feature 1", ylabel="Feature 2")
    plt.show()
