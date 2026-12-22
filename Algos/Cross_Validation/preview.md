# Cross-validation

A manual five-fold loop checks all 45 scores against GridSearchCV. The scaler learns its parameters inside each training fold. Error bars show the standard deviation across folds. The test set is reserved for the final comparison.

![Cross-validation example](preview.png)

Run from the repository root with

```bash
python Algos/Cross_Validation/Cross_Validation.py
```
