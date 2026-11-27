"""Tests for Stage 4: metrics, anomaly detection, training loop, and checkpointing."""

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import compute_classification_metrics, detect_training_anomalies
from src.models.custom_cnn import PlantDiseaseCNN
from src.seed import set_seed
from src.trainer import fit, load_checkpoint


def test_compute_classification_metrics_exact() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 2]
    metrics = compute_classification_metrics(
        y_true, y_pred, class_names=["angular_leaf_spot", "bean_rust", "healthy"]
    )
    # 5 out of 6 correct
    assert metrics["accuracy"] == 5 / 6
    assert metrics["confusion_matrix"] == [
        [1, 1, 0],
        [0, 2, 0],
        [0, 0, 2],
    ]
    assert metrics["per_class"]["healthy"]["f1"] == 1.0
    assert metrics["per_class"]["angular_leaf_spot"]["recall"] == 0.5


def test_detect_training_anomalies_flags_nan_and_high_acc() -> None:
    flags = detect_training_anomalies(
        train_loss=float("nan"),
        val_loss=0.1,
        train_acc=0.99,
        val_acc=0.995,
        epoch=1,
    )
    assert any("non-finite" in f for f in flags)
    assert any("suspiciously high" in f for f in flags)


def test_fit_saves_best_checkpoint_and_history(tmp_path: Path) -> None:
    set_seed(42)
    x_train = torch.randn(12, 3, 64, 64)
    y_train = torch.tensor([0, 1, 2] * 4, dtype=torch.int64)
    x_val = torch.randn(6, 3, 64, 64)
    y_val = torch.tensor([0, 1, 2] * 2, dtype=torch.int64)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=4, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=3, shuffle=False)

    model = PlantDiseaseCNN(num_classes=3, dropout=0.1)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)

    ckpt_path = tmp_path / "best.pt"
    history_path = tmp_path / "history.json"
    summary = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        epochs=2,
        checkpoint_path=ckpt_path,
        history_path=history_path,
        patience=2,
    )

    assert ckpt_path.exists()
    assert history_path.exists()
    assert len(summary["history"]) == 2
    assert summary["best_epoch"] in (1, 2)

    reloaded = PlantDiseaseCNN(num_classes=3, dropout=0.1)
    payload = load_checkpoint(ckpt_path, reloaded, device=torch.device("cpu"))
    assert payload["epoch"] == summary["best_epoch"]
