# Classifier Comparison Report (Wine Dataset)

## Overview
Evaluated three classifiers (**LogisticRegression**, **SVM**, and **KNN**) on the scikit-learn Wine dataset (178 samples, 13 features, 3 classes) using **5-fold StratifiedKFold** cross-validation (`shuffle=True`, `random_state=42`). Each model is paired with `StandardScaler` inside a `Pipeline` to prevent data leakage.

## Cross-Validation Results

| Classifier | Mean Accuracy | Std Deviation | Fold Accuracies |
| --- | ---: | ---: | --- |
| LogisticRegression | 0.9833 | 0.0136 | 0.9722, 0.9722, 0.9722, 1.0000, 1.0000 |
| SVM | 0.9833 | 0.0222 | 0.9444, 1.0000, 0.9722, 1.0000, 1.0000 |
| KNN | 0.9717 | 0.0181 | 0.9722, 0.9722, 1.0000, 0.9429, 0.9714 |

## Summary
- **Best performing model:** LogisticRegression (0.9833 ± 0.0136).
- Feature standardization via `StandardScaler` ensures fair distance and margin calculations across all three classifiers.
