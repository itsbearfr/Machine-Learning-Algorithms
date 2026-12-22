# Random forest

Every tree trains on a bootstrap sample. At each split it considers a random subset of features. Averaging the leaf probabilities smooths out individual trees. The random draws differ across implementations, so the demo checks for at least 90% prediction agreement on this split.

![Random forest example](preview.png)

Run from the repository root with

```bash
python Algos/Random_Forest/Random_Forest.py
```
