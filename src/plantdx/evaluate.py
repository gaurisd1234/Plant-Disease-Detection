"""Test evaluation, confusion matrix plotting, top confused pairs, and multi-seed aggregation."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: Sequence[str],
    criterion: nn.Module = None,
) -> Dict:
    """Evaluate a model once on a DataLoader and return full metrics + predictions."""
    model.eval()
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_confs: List[float] = []
    total_loss = 0.0
    total_samples = 0
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs)
                if criterion is not None:
                    loss = criterion(logits, targets)
                    total_loss += float(loss.item()) * targets.size(0)
            probs = torch.softmax(logits.float(), dim=1)
            confs, preds = probs.max(dim=1)
            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_confs.extend(confs.cpu().tolist())
            total_samples += targets.size(0)

    labels = list(range(len(class_names)))
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, labels=labels, average="macro", zero_division=0))
    prec, rec, f1, supp = precision_recall_fscore_support(
        all_targets, all_preds, labels=labels, zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds, labels=labels)

    per_class = {
        name: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(supp[i]),
        }
        for i, name in enumerate(class_names)
    }

    return {
        "num_samples": int(total_samples),
        "loss": float(total_loss / max(total_samples, 1)) if criterion is not None else None,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "y_true": all_targets,
        "y_pred": all_preds,
        "confidences": all_confs,
    }


def top_confused_pairs(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
    top_k: int = 10,
) -> List[Dict]:
    """Return the top-k off-diagonal (true_class, predicted_class, count) error pairs."""
    arr = np.asarray(cm, dtype=np.int64)
    pairs: List[Tuple[int, str, str]] = []
    n = len(class_names)
    for i in range(n):
        for j in range(n):
            if i != j and arr[i, j] > 0:
                pairs.append((int(arr[i, j]), str(class_names[i]), str(class_names[j])))
    pairs.sort(key=lambda x: x[0], reverse=True)
    return [
        {"true_class": t, "predicted_class": p, "count": c}
        for c, t, p in pairs[:top_k]
    ]


def save_confusion_matrix_figure(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
    out_path: Path,
    title: str = "Test Confusion Matrix",
) -> None:
    """Save a readable row-normalized confusion matrix heatmap for 38 classes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm_arr = arr / row_sums

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(norm_arr, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized recall")

    short_names = [n.replace("___", ": ").replace("_", " ") for n in class_names]
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(short_names, rotation=90, fontsize=6.5)
    ax.set_yticklabels(short_names, fontsize=6.5)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def aggregate_seed_metrics(seed_results: List[Dict]) -> Dict:
    """Compute mean and population/sample std (ddof=1 if len>1) across seeds."""
    accs = [r["accuracy"] for r in seed_results]
    f1s = [r["macro_f1"] for r in seed_results]
    ddof = 1 if len(seed_results) > 1 else 0
    return {
        "num_seeds": len(seed_results),
        "accuracies": accs,
        "macro_f1s": f1s,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=ddof)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s, ddof=ddof)),
    }
