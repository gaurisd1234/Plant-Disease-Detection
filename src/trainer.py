"""Reusable PyTorch training, validation, and checkpointing utilities."""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import CLASS_NAMES
from src.metrics import compute_classification_metrics, detect_training_anomalies


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float = 5.0,
) -> Tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    correct = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)

        if not math.isfinite(float(loss.item())):
            raise FloatingPointError(f"Non-finite training loss encountered: {loss.item()}")

        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())

    avg_loss = total_loss / max(total_samples, 1)
    acc = correct / max(total_samples, 1)
    return avg_loss, acc


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict:
    """Evaluate model on a validation or test DataLoader without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: List[int] = []
    all_preds: List[int] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    metrics = compute_classification_metrics(all_targets, all_preds, class_names=class_names)
    metrics["loss"] = avg_loss
    metrics["num_samples"] = total_samples
    return metrics


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_metrics: Dict,
    metadata: Optional[Dict] = None,
) -> None:
    """Save model weights, optimizer state, and validation metrics to disk."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_metrics": val_metrics,
        "metadata": metadata or {},
    }
    torch.save(payload, checkpoint_path)


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    device: torch.device,
) -> Dict:
    """Load model weights from a saved checkpoint and return full payload."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    return payload


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    device: torch.device,
    epochs: int,
    checkpoint_path: Path,
    history_path: Optional[Path] = None,
    patience: int = 6,
    class_names: Sequence[str] = CLASS_NAMES,
    metadata: Optional[Dict] = None,
) -> Dict:
    """Train model across epochs, saving the checkpoint with best validation macro-F1."""
    best_val_f1 = -1.0
    best_epoch = -1
    best_val_metrics: Dict = {}
    epochs_without_improvement = 0
    history: List[Dict] = []
    all_anomalies: List[str] = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_metrics = evaluate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            class_names=class_names,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        elapsed_s = time.perf_counter() - t0
        anomalies = detect_training_anomalies(
            train_loss=train_loss,
            val_loss=val_metrics["loss"],
            train_acc=train_acc,
            val_acc=val_metrics["accuracy"],
            epoch=epoch,
        )
        all_anomalies.extend(anomalies)

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "elapsed_s": elapsed_s,
        }
        history.append(row)

        improved = val_metrics["macro_f1"] > best_val_f1
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"lr={current_lr:.6f} | "
            f"train_loss={train_loss:.6f} train_acc={train_acc:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} val_acc={val_metrics['accuracy']:.6f} "
            f"val_macro_f1={val_metrics['macro_f1']:.6f} | "
            f"time={elapsed_s:.2f}s{marker}",
            flush=True,
        )

        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_metrics=val_metrics,
                metadata=metadata,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    summary = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_metrics": best_val_metrics,
        "anomalies": all_anomalies,
        "history": history,
        "metadata": metadata or {},
    }

    if history_path is not None:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary
