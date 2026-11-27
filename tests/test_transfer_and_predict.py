"""Tests for Stage 5: ResNet18 transfer builder and single-image inference."""

from pathlib import Path

import torch
from PIL import Image

from src.config import CLASS_NAMES
from src.models.custom_cnn import PlantDiseaseCNN, count_trainable_parameters
from src.models.transfer_resnet import build_resnet18
from src.predict import predict_image
from src.trainer import save_checkpoint


def test_resnet18_freeze_and_unfreeze_modes() -> None:
    head_only = build_resnet18(
        num_classes=3, pretrained=False, freeze_backbone=True, unfreeze_last_block=False
    )
    assert not any(p.requires_grad for p in head_only.layer1.parameters())
    assert not any(p.requires_grad for p in head_only.layer4.parameters())
    assert all(p.requires_grad for p in head_only.fc.parameters())
    assert count_trainable_parameters(head_only) == 512 * 3 + 3

    partial = build_resnet18(
        num_classes=3, pretrained=False, freeze_backbone=True, unfreeze_last_block=True
    )
    assert not any(p.requires_grad for p in partial.layer1.parameters())
    assert all(p.requires_grad for p in partial.layer4.parameters())
    assert all(p.requires_grad for p in partial.fc.parameters())

    out = partial(torch.randn(2, 3, 128, 128))
    assert out.shape == (2, 3)


def test_predict_image_returns_valid_probabilities(tmp_path: Path) -> None:
    model = PlantDiseaseCNN(num_classes=3, dropout=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    ckpt_path = tmp_path / "dummy.pt"
    save_checkpoint(ckpt_path, model, optimizer, epoch=1, val_metrics={"macro_f1": 0.5})

    img_path = tmp_path / "leaf.jpg"
    Image.new("RGB", (128, 128), color=(40, 140, 60)).save(img_path)

    result = predict_image(
        image_path=img_path,
        model_name="custom_cnn",
        checkpoint_path=ckpt_path,
        image_size=128,
        device=torch.device("cpu"),
    )

    assert result["predicted_class"] in CLASS_NAMES
    assert 0.0 <= result["confidence"] <= 1.0
    prob_sum = sum(result["probabilities"].values())
    assert abs(prob_sum - 1.0) < 1e-5
