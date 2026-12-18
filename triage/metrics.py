"""Classification metrics, written out explicitly so they are easy to check."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> pd.DataFrame:
    """Rows are true labels, columns are predicted labels."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[index[t], index[p]] += 1
    return pd.DataFrame(matrix, index=list(labels), columns=list(labels))


def per_class_report(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> pd.DataFrame:
    """Precision, recall, F1 and support per class, plus macro and weighted averages.

    A class with no predictions has precision 0 (rather than undefined); a class with
    no true examples has recall 0. Both conventions match scikit-learn's zero_division=0.
    """
    cm = confusion_matrix(y_true, y_pred, labels).to_numpy()
    tp = np.diag(cm).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    actual = cm.sum(axis=1).astype(float)

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    report = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": actual.astype(int)},
        index=list(labels),
    )
    total = actual.sum()
    weights = actual / total if total else np.zeros_like(actual)
    report.loc["macro avg"] = [precision.mean(), recall.mean(), f1.mean(), int(total)]
    report.loc["weighted avg"] = [
        (precision * weights).sum(), (recall * weights).sum(), (f1 * weights).sum(), int(total)
    ]
    report["support"] = report["support"].astype(int)
    return report


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(np.mean([t == p for t, p in zip(y_true, y_pred, strict=True)]))
