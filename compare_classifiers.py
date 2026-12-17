"""Compare LogisticRegression, SVM, and KNN on the Wine dataset using StratifiedKFold."""

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_classifiers() -> dict[str, Pipeline]:
    """Return the three classifiers wrapped with StandardScaler pipelines."""
    models: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(kernel="rbf", random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }
    return {
        name: Pipeline([("scaler", StandardScaler()), ("classifier", clf)])
        for name, clf in models.items()
    }


def evaluate_classifiers(
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], tuple[int, int], int]:
    """Load Wine dataset and evaluate each classifier with StratifiedKFold."""
    wine = load_wine()
    X, y = wine.data, wine.target

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    classifiers = build_classifiers()

    results: list[dict[str, Any]] = []
    for name, pipeline in classifiers.items():
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
        results.append(
            {
                "name": name,
                "scores": scores,
                "mean_accuracy": float(np.mean(scores)),
                "std_accuracy": float(np.std(scores)),
            }
        )

    results.sort(key=lambda r: r["mean_accuracy"], reverse=True)
    return results, X.shape, len(wine.target_names)


def format_markdown_report(
    results: list[dict[str, Any]],
    data_shape: tuple[int, int],
    n_classes: int,
    n_splits: int = 5,
) -> str:
    """Format the cross-validation comparison results as a Markdown report."""
    n_samples, n_features = data_shape
    best = results[0]

    lines = [
        "# Classifier Comparison Report (Wine Dataset)",
        "",
        "## Overview",
        (
            f"Evaluated three classifiers (**LogisticRegression**, **SVM**, and **KNN**) "
            f"on the scikit-learn Wine dataset ({n_samples} samples, {n_features} features, "
            f"{n_classes} classes) using **{n_splits}-fold StratifiedKFold** cross-validation "
            f"(`shuffle=True`, `random_state=42`). Each model is paired with `StandardScaler` "
            f"inside a `Pipeline` to prevent data leakage."
        ),
        "",
        "## Cross-Validation Results",
        "",
        "| Classifier | Mean Accuracy | Std Deviation | Fold Accuracies |",
        "| --- | ---: | ---: | --- |",
    ]

    for row in results:
        fold_str = ", ".join(f"{s:.4f}" for s in row["scores"])
        lines.append(
            f"| {row['name']} | {row['mean_accuracy']:.4f} | {row['std_accuracy']:.4f} | {fold_str} |"
        )

    lines.extend(
        [
            "",
            "## Summary",
            (
                f"- **Best performing model:** {best['name']} "
                f"({best['mean_accuracy']:.4f} ± {best['std_accuracy']:.4f})."
            ),
            "- Feature standardization via `StandardScaler` ensures fair distance and margin calculations across all three classifiers.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    """Run the classifier comparison and write the markdown report."""
    n_splits = 5
    results, data_shape, n_classes = evaluate_classifiers(n_splits=n_splits)
    report = format_markdown_report(results, data_shape, n_classes, n_splits=n_splits)

    report_path = Path(__file__).parent / "comparison_report.md"
    report_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
