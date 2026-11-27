"""Tests for Stage 3: Custom CNN architecture, shapes, gradients, and overfit sanity."""

import torch
import torch.nn as nn

from src.models.custom_cnn import PlantDiseaseCNN, count_trainable_parameters
from src.seed import set_seed


def test_custom_cnn_output_shape_and_param_count() -> None:
    set_seed(42)
    model = PlantDiseaseCNN(num_classes=3, dropout=0.3)
    x = torch.randn(4, 3, 128, 128)
    logits = model(x)
    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()
    assert count_trainable_parameters(model) > 100_000


def test_custom_cnn_supports_arbitrary_resolution() -> None:
    model = PlantDiseaseCNN(num_classes=3)
    model.eval()
    x = torch.randn(2, 3, 160, 160)
    logits = model(x)
    assert logits.shape == (2, 3)


def test_custom_cnn_single_batch_overfit_sanity() -> None:
    """Verify gradients flow cleanly and loss drops sharply on a tiny synthetic batch."""
    set_seed(42)
    model = PlantDiseaseCNN(num_classes=3, dropout=0.0)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    x = torch.randn(6, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)

    model.train()
    initial_loss = None
    final_loss = None
    for step in range(25):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        for param in model.parameters():
            assert param.grad is not None
            assert torch.isfinite(param.grad).all()
        optimizer.step()
        if step == 0:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.25
