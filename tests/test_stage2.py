"""Tests for Stage 2: models, effective-number loss, AMP/training loop, metrics, Grad-CAM."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.plantdx.data import compute_effective_number_weights
from src.plantdx.evaluate import aggregate_seed_metrics, top_confused_pairs
from src.plantdx.explain import GradCAM
from src.plantdx.models import (
    ScratchCNN,
    build_resnet18_transfer,
    count_trainable_parameters,
    freeze_backbone,
    unfreeze_backbone,
)
from src.plantdx.train import fit_phase


def test_scratch_cnn_and_resnet_freeze_unfreeze() -> None:
    sc = ScratchCNN(num_classes=38, dropout=0.3)
    out = sc(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 38)
    assert count_trainable_parameters(sc) > 300_000

    rn = build_resnet18_transfer(num_classes=38, pretrained=False, dropout=0.3)
    freeze_backbone(rn)
    assert not any(p.requires_grad for p in rn.layer1.parameters())
    assert all(p.requires_grad for p in rn.fc.parameters())
    assert count_trainable_parameters(rn) == 512 * 38 + 38

    unfreeze_backbone(rn)
    assert all(p.requires_grad for p in rn.parameters())
    assert rn(torch.randn(2, 3, 224, 224)).shape == (2, 38)


def test_effective_number_weights_smooth_imbalance() -> None:
    labels = [0] * 100 + [1] * 10 + [2] * 10
    w = compute_effective_number_weights(labels, num_classes=3, beta=0.99)
    assert w.shape == (3,)
    assert torch.isclose(w.mean(), torch.tensor(1.0), atol=1e-5)
    assert w[1] > w[0]
    assert torch.isclose(w[1], w[2])


def test_fit_phase_early_stopping_and_checkpoint(tmp_path: Path) -> None:
    x = torch.randn(12, 3, 64, 64)
    y = torch.tensor([0, 1, 2] * 4, dtype=torch.int64)
    train_loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[:6], y[:6]), batch_size=3, shuffle=False)

    model = ScratchCNN(num_classes=3, dropout=0.1)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "best.pt"
    hist, best_loss, best_ep = fit_phase(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=opt,
        scheduler=None,
        device=torch.device("cpu"),
        epochs=2,
        checkpoint_path=ckpt,
        patience=2,
        num_classes=3,
    )
    assert ckpt.exists()
    assert len(hist) >= 1
    assert np.isfinite(best_loss)
    assert best_ep >= 1


def test_top_confused_pairs_and_seed_aggregation() -> None:
    cm = [
        [10, 3, 0],
        [1, 8, 5],
        [0, 2, 9],
    ]
    pairs = top_confused_pairs(cm, ["A", "B", "C"], top_k=2)
    assert pairs == [
        {"true_class": "B", "predicted_class": "C", "count": 5},
        {"true_class": "A", "predicted_class": "B", "count": 3},
    ]

    agg = aggregate_seed_metrics(
        [
            {"accuracy": 0.90, "macro_f1": 0.88},
            {"accuracy": 0.92, "macro_f1": 0.90},
            {"accuracy": 0.94, "macro_f1": 0.92},
        ]
    )
    assert abs(agg["accuracy_mean"] - 0.92) < 1e-9
    assert abs(agg["accuracy_std"] - 0.02) < 1e-9


def test_gradcam_heatmap_shape_and_range() -> None:
    model = build_resnet18_transfer(num_classes=5, pretrained=False)
    cam_extractor = GradCAM(model, model.layer4[-1])
    x = torch.randn(1, 3, 128, 128)
    cam = cam_extractor.generate(x, class_idx=2)
    cam_extractor.remove_hooks()
    assert cam.shape == (128, 128)
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0 + 1e-6
