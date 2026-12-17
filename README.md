# Wine Classifier Cross-Validation Benchmark

A Python and scikit-learn project that compares three classification models (**LogisticRegression**, **SVM**, and **KNN**) on the Wine dataset using 5-fold `StratifiedKFold` cross-validation and generates a Markdown comparison report.

## Project Structure

- `compare_classifiers.py` — Loads the Wine dataset, builds `StandardScaler` + classifier pipelines, runs 5-fold `StratifiedKFold` cross-validation, aggregates mean accuracy and standard deviation, and writes `comparison_report.md`.
- `comparison_report.md` — Generated Markdown report containing the cross-validation results table and summary.
- `requirements.txt` — Python dependencies.

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the comparison script:
   ```bash
   python compare_classifiers.py
   ```

3. View the generated report in `comparison_report.md`.

## Results Summary

Evaluated on the scikit-learn Wine dataset (178 samples, 13 features, 3 classes) using 5-fold `StratifiedKFold` (`shuffle=True`, `random_state=42`) with `StandardScaler` inside each pipeline:

| Classifier | Mean Accuracy | Std Deviation |
| --- | ---: | ---: |
| LogisticRegression | 0.9833 | 0.0136 |
| SVM | 0.9833 | 0.0222 |
| KNN | 0.9717 | 0.0181 |
