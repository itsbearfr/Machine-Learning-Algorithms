# Machine Learning Algorithms

Learn classical machine learning by building each algorithm in **NumPy**, checking it against **scikit-learn**, and changing one assumption at a time. These 14 standalone notebooks include the math, runnable code, saved plots and a short experiment to try.

**Start with [linear regression](01_regression/01_linear_regression.ipynb)** to see how a gradient step changes a prediction. For a visual introduction, try [support vector machines](02_classification/05_support_vector_machines.ipynb).

![Linear and RBF SVM decision regions on the same two-moons test set](assets/svm-boundaries.png)

On the same 100 test points, the linear SVM gets 80 right and the RBF SVM gets 96 right. Both use the same NumPy solver. Changing the kernel lets the boundary curve around the moons. The dots show true labels and the background shows predictions.

## Notebook guide

| Topic | Notebook | Question to explore |
| --- | --- | --- |
| Regression | [Linear regression](01_regression/01_linear_regression.ipynb) | Can gradient descent reach the direct least-squares solution? |
| | [Ridge and Lasso](01_regression/02_ridge_and_lasso.ipynb) | Which weights shrink or vanish when features overlap? |
| | [Gradient boosting](01_regression/03_gradient_boosting.ipynb) | How does fitting residuals improve a prediction? |
| Classification | [Logistic regression](02_classification/01_logistic_regression.ipynb) | What happens to precision and recall when the threshold moves? |
| | [K-nearest neighbors](02_classification/02_knn.ipynb) | How does neighborhood size affect a curved boundary? |
| | [Decision tree](02_classification/03_decision_tree.ipynb) | Which question gives the purest split? |
| | [Gaussian Naive Bayes](02_classification/04_gaussian_naive_bayes.ipynb) | How does a conditional independence assumption affect probabilities? |
| | [Linear and RBF SVMs](02_classification/05_support_vector_machines.ipynb) | How can one optimizer learn two boundary shapes? |
| | [Bagging and Random Forest](02_classification/06_bagging_and_random_forest.ipynb) | What changes when trees sample features at each split? |
| | [AdaBoost](02_classification/07_adaboost.ipynb) | How do mistakes change the next stump? |
| Unsupervised learning | [K-means](03_unsupervised/01_kmeans.ipynb) | Why does inertia fall as centroids move? |
| | [Principal component analysis](03_unsupervised/02_pca.ipynb) | How much variance survives in two dimensions? |
| | [DBSCAN and single-link agglomerative clustering](03_unsupervised/03_density_and_hierarchy.ipynb) | What can three isolated points do to a clustering? |
| Evaluation | [Five-fold cross-validation](04_evaluation/01_cross_validation.ipynb) | How can we select k without leaking test information? |

## Run locally

Use Python 3.12 and a terminal. The notebooks use datasets bundled with scikit-learn or generated from fixed seeds. Once the dependencies are installed, they run offline.

```bash
git clone https://github.com/itsbearfr/Machine-Learning-Algorithms.git
cd Machine-Learning-Algorithms
python -m venv .venv
```

Activate the environment in your shell.

| Shell | Command |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open any notebook and run all cells in order. Each one includes its own data and helpers.

## Check the implementations

Run the entire collection from the repository root, or pass a single notebook path.

```bash
python check_notebooks.py
python check_notebooks.py 02_classification/02_knn.ipynb
```

The checker runs plain Python cells in fresh processes with a non-interactive plotting backend. It leaves the saved outputs untouched. Only run notebooks you trust.

- **Numerical checks** compare predictions, probabilities or objectives within a tolerance. PCA compares projection matrices because flipping an eigenvector preserves its direction as an axis.
- **Clustering checks** compare partitions using adjusted Rand index. DBSCAN also checks the noise mask.
- **Tree checks** account for tied splits and randomness. The decision tree checks the root split. Bagging and Random Forest check prediction agreement on the fixed dataset.
- **Evaluation checks** compare all 45 validation scores with GridSearchCV and check the final held-out predictions.

Tested with Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0 and Matplotlib 3.10.8. Library defaults and tie-breaking can vary by version.

## Scope

The NumPy code implements model fitting and prediction. Scikit-learn supplies datasets, splitting, some preprocessing, metrics and reference estimators. Classification examples use binary labels. The kernel SVM and distance-based clustering examples store pairwise matrices and are intended for small datasets. Scores illustrate specific datasets and splits.

## Ideas for further experiments

- Add elastic net by combining L1 and L2 penalties in the coordinate descent notebook.
- Extend binary logistic regression to multiclass softmax and compare class probabilities.
- Implement a Gaussian mixture model with expectation-maximization and compare its soft assignments with K-means.
