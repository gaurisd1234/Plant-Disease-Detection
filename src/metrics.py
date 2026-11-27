"""Classification metrics and anomaly checks for Plant Disease Detection."""

import math
from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import CLASS_NAMES


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict:
    """Compute accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix."""
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def detect_training_anomalies(
    train_loss: float,
    val_loss: float,
    train_acc: float,
    val_acc: float,
    epoch: int,
) -> List[str]:
    """Flag suspicious training signals such as NaNs, near-perfect accuracy, or overfitting."""
    flags: List[str] = []
    if not math.isfinite(train_loss) or not math.isfinite(val_loss):
        flags.append(f"Epoch {epoch}: non-finite loss detected (train={train_loss}, val={val_loss}).")
    if val_acc >= 0.99:
        flags.append(
            f"Epoch {epoch}: suspiciously high validation accuracy ({val_acc}); verify no data leakage."
        )
    if (train_acc - val_acc) > 0.25:
        flags.append(
            f"Epoch {epoch}: large train-val accuracy gap (train={train_acc}, val={val_acc})."
        )
    return flags


def format_confusion_matrix(cm: List[List[int]], class_names: Sequence[str] = CLASS_NAMES) -> str:
    """Format confusion matrix with class headers for readable CLI output."""
    header = "true\\pred".ljust(20) + " ".join(name[:14].rjust(15) for name in class_names)
    lines = [header]
    for name, row in zip(class_names, cm):
        line = name[:19].ljust(20) + " ".join(str(v).rjust(15) for v in row)
        lines.append(line)
    return "\n".join(lines)
