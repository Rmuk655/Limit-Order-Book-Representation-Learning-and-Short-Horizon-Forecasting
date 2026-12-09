"""Evaluation metrics shared by baselines and neural models (progress report §3.1.3)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, matthews_corrcoef, precision_recall_fscore_support


def classification_scores(y, p) -> dict:
    """Accuracy, macro precision/recall/F1, MCC, per-class recall (up, stationary, down) and the confusion
    matrix. Macro-F1 and MCC are the headline numbers: accuracy rewards always predicting "stationary"."""
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], average="macro", zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    return {"accuracy": accuracy_score(y, p), "macro_precision": prec, "macro_recall": rec, "macro_f1": f1,
            "mcc": matthews_corrcoef(y, p), "recall_per_class": (cm.diagonal() / np.maximum(cm.sum(1), 1)).tolist(),
            "confusion": cm.tolist()}
