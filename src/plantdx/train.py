"""Stage 2 PyTorch training loop: AdamW, CosineAnnealingLR, GPU AMP, early stopping, CSV logs."""

import csv
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    use_amp: bool,
    max_grad_norm: float = 5.0,
) -> Tuple[float, float]:
    """Run one training epoch with optional GPU mixed precision."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    correct = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(inputs)
            loss = criterion(logits, targets)

        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Non-finite training loss encountered: {loss_val}")

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if max_grad_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_grad_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()

        bs = targets.size(0)
        total_loss += loss_val * bs
        total_samples += bs
        correct += int((logits.argmax(dim=1) == targets).sum().item())

    return total_loss / max(total_samples, 1), correct / max(total_samples, 1)


def evaluate_val_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    num_classes: int = 38,
) -> Dict[str, float]:
    """Compute validation loss, accuracy, and macro-F1 without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: List[int] = []
    all_preds: List[int] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, targets)
            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())

    val_loss = total_loss / max(total_samples, 1)
    if not math.isfinite(val_loss):
        raise FloatingPointError(f"Non-finite validation loss encountered: {val_loss}")

    correct = sum(int(t == p) for t, p in zip(all_targets, all_preds))
    val_acc = correct / max(total_samples, 1)
    val_macro_f1 = float(
        f1_score(
            all_targets,
            all_preds,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )
    return {"val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_macro_f1}


def fit_phase(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    device: torch.device,
    epochs: int,
    checkpoint_path: Path,
    patience: int = 4,
    phase_name: str = "train",
    num_classes: int = 38,
    epoch_offset: int = 0,
    initial_best_val_loss: float = float("inf"),
) -> Tuple[List[Dict], float, int]:
    """Run training epochs with early stopping on validation loss and best-checkpoint saving."""
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_val_loss = initial_best_val_loss
    best_epoch = -1
    no_improve = 0
    history: List[Dict] = []

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        global_ep = epoch_offset + ep
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp
        )
        val_metrics = evaluate_val_epoch(
            model, val_loader, criterion, device, use_amp, num_classes=num_classes
        )
        lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()
        elapsed_s = time.perf_counter() - t0

        improved = val_metrics["val_loss"] < best_val_loss
        marker = " *" if improved else ""
        print(
            f"[{phase_name}] Epoch {global_ep:02d} | lr={lr:.6f} | "
            f"train_loss={train_loss:.6f} train_acc={train_acc:.6f} | "
            f"val_loss={val_metrics['val_loss']:.6f} val_acc={val_metrics['val_acc']:.6f} "
            f"val_macro_f1={val_metrics['val_macro_f1']:.6f} | {elapsed_s:.2f}s{marker}",
            flush=True,
        )

        row = {
            "epoch": global_ep,
            "phase": phase_name,
            "lr": lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics["val_loss"],
            "val_acc": val_metrics["val_acc"],
            "val_macro_f1": val_metrics["val_macro_f1"],
            "elapsed_s": elapsed_s,
        }
        history.append(row)

        if improved:
            best_val_loss = val_metrics["val_loss"]
            best_epoch = global_ep
            no_improve = 0
            torch.save(
                {
                    "epoch": global_ep,
                    "phase": phase_name,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                },
                checkpoint_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"[{phase_name}] Early stopping at epoch {global_ep} (patience={patience}).",
                    flush=True,
                )
                break

    return history, best_val_loss, best_epoch


def save_history_csv(history: List[Dict], csv_path: Path) -> None:
    """Save per-epoch training metrics to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    fieldnames = list(history[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def plot_training_curves(
    histories_by_label: Dict[str, List[Dict]],
    out_path: Path,
) -> None:
    """Plot train/val loss and accuracy curves across models on one figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for label, hist in histories_by_label.items():
        epochs = [r["epoch"] for r in hist]
        axes[0].plot(epochs, [r["train_loss"] for r in hist], linestyle="--", label=f"{label} train")
        axes[0].plot(epochs, [r["val_loss"] for r in hist], marker="o", markersize=3, label=f"{label} val")
        axes[1].plot(epochs, [r["train_acc"] for r in hist], linestyle="--", label=f"{label} train")
        axes[1].plot(epochs, [r["val_acc"] for r in hist], marker="o", markersize=3, label=f"{label} val")

    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
