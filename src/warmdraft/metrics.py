"""Evaluation metrics: macro-F1 and PR-AUC (main), accuracy and recall at 5% FPR (secondary)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_curve


def evaluate(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """`proba` has shape (n, C). Binary tasks treat class 1 as positive."""
    y_true = np.asarray(y_true)
    pred = proba.argmax(1)
    n_classes = proba.shape[1]
    out = {
        "macro_f1": f1_score(y_true, pred, average="macro", labels=list(range(n_classes)), zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
    }
    if n_classes == 2:
        out["pr_auc"] = average_precision_score(y_true, proba[:, 1])
        fpr, tpr, _ = roc_curve(y_true, proba[:, 1])
        out["recall_at_5fpr"] = float(tpr[np.searchsorted(fpr, 0.05, side="right") - 1])
    else:
        onehot = np.eye(n_classes)[y_true]
        out["pr_auc"] = average_precision_score(onehot, proba, average="macro")
    return {k: float(v) for k, v in out.items()}
