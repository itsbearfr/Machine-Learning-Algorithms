# Gradient boosting

Each new regression stump fits the residual left by the current ensemble. The learning rate controls the size of its correction. Both models use 100 stumps on the same split.

![Gradient boosting example](preview.png)

Run from the repository root with

```bash
python Algos/Gradient_Boosting/Gradient_Boosting.py
```
