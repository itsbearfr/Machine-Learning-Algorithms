# Agglomerative clustering

Single linkage merges the closest pair of groups until two remain. Notice how a single outlier gets an entire group. Try removing the three isolated points and comparing the partitions again. The implementation stores pairwise distances and is intended for small datasets.

![Agglomerative clustering example](preview.png)

Run from the repository root with

```bash
python Algos/Agglomerative_Clustering/Agglomerative_Clustering.py
```
