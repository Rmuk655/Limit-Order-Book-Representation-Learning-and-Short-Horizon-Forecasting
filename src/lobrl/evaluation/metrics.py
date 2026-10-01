"""Classification metrics. Macro-F1 / MCC are the headline numbers because the
stationary class usually dominates and plain accuracy rewards predicting it."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
    precision_recall_fscore_support,
)

CLASS_NAMES = ("up", "stationary", "down")


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(CLASS_NAMES)
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def class_weights(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """Inverse-frequency weights w_k = N / (K * n_k) for the weighted cross-entropy."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    return len(y) / (n_classes * np.maximum(counts, 1))
