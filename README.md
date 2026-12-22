# Machine Learning Algorithms

Classical machine learning algorithms implemented from scratch in Python and NumPy. Each folder in [Algos](Algos) contains a runnable Python file and a preview of its output.

## Run an example

```bash
git clone https://github.com/itsbearfr/Machine-Learning-Algorithms.git
cd Machine-Learning-Algorithms
python -m pip install -r requirements.txt
python Algos/KNN/KNN.py
```

The script prints metrics for both implementations and opens a plot. The examples use built-in or generated datasets, so they run offline after installation.

## Implementations

| Topic | Python source | Output |
| --- | --- | --- |
| Regression | [Linear regression](Algos/Linear_Regression/Linear_Regression.py) | [Preview](Algos/Linear_Regression/preview.md) |
| Regression | [Ridge regression](Algos/Ridge_Regression/Ridge_Regression.py) | [Preview](Algos/Ridge_Regression/preview.md) |
| Regression | [Lasso regression](Algos/Lasso_Regression/Lasso_Regression.py) | [Preview](Algos/Lasso_Regression/preview.md) |
| Regression | [Gradient boosting](Algos/Gradient_Boosting/Gradient_Boosting.py) | [Preview](Algos/Gradient_Boosting/preview.md) |
| Classification | [Logistic regression](Algos/Logistic_Regression/Logistic_Regression.py) | [Preview](Algos/Logistic_Regression/preview.md) |
| Classification | [K-nearest neighbors](Algos/KNN/KNN.py) | [Preview](Algos/KNN/preview.md) |
| Classification | [Gaussian Naive Bayes](Algos/Naive_Bayes/Naive_Bayes.py) | [Preview](Algos/Naive_Bayes/preview.md) |
| Classification | [Perceptron](Algos/Perceptron/Perceptron.py) | [Preview](Algos/Perceptron/preview.md) |
| Classification | [Decision tree](Algos/Decision_Tree/Decision_Tree.py) | [Preview](Algos/Decision_Tree/preview.md) |
| Classification | [Bagging](Algos/Bagging/Bagging.py) | [Preview](Algos/Bagging/preview.md) |
| Classification | [Random forest](Algos/Random_Forest/Random_Forest.py) | [Preview](Algos/Random_Forest/preview.md) |
| Classification | [AdaBoost](Algos/AdaBoost/AdaBoost.py) | [Preview](Algos/AdaBoost/preview.md) |
| Classification | [Support vector machines](Algos/SVM/SVM.py) | [Preview](Algos/SVM/preview.md) |
| Unsupervised | [K-means](Algos/K_Means/K_Means.py) | [Preview](Algos/K_Means/preview.md) |
| Unsupervised | [Principal component analysis](Algos/PCA/PCA.py) | [Preview](Algos/PCA/preview.md) |
| Unsupervised | [DBSCAN](Algos/DBSCAN/DBSCAN.py) | [Preview](Algos/DBSCAN/preview.md) |
| Unsupervised | [Agglomerative clustering](Algos/Agglomerative_Clustering/Agglomerative_Clustering.py) | [Preview](Algos/Agglomerative_Clustering/preview.md) |
| Evaluation | [Cross-validation](Algos/Cross_Validation/Cross_Validation.py) | [Preview](Algos/Cross_Validation/preview.md) |

## Use a class in your own code

```python
from Algos.KNN.KNN import KNN

X = [[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]]
y = ["A", "A", "A", "B", "B", "B"]

model = KNN(k=3).fit(X, y)
print(model.predict([[1, 1], [6, 6]]))  # ['A' 'B']
```

## Check all examples

```bash
python check_algorithms.py
```

The checker runs each script in a separate process with plot windows disabled. The demos compare NumPy results with scikit-learn on fixed datasets. Some check numerical agreement, while randomized ensembles compare predicted labels and clustering examples compare group membership.

The examples focus on small datasets and mostly binary classification. Bagging and Random Forest reuse the decision tree implementation. Cross-validation reuses KNN. Keep the directory structure intact when running those examples.

Tested with Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0 and Matplotlib 3.10.8.

Folder layout inspired by [gyash8424/ML-Algos](https://github.com/gyash8424/ML-Algos/tree/main/Algos).
