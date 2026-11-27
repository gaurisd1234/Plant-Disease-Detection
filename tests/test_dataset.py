"""Tests for Stage 2: Dataset, transforms, class weights, and DataLoader behavior."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from src.dataset import (
    PlantDiseaseDataset,
    build_transforms,
    compute_class_weights,
    create_dataloaders,
)


def _create_synthetic_splits(tmp_path: Path) -> Path:
    rows = []
    for label, cls_name in enumerate(["angular_leaf_spot", "bean_rust", "healthy"]):
        cls_dir = tmp_path / "raw" / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for split_name, count in [("train", 4), ("val", 2), ("test", 2)]:
            for i in range(count):
                img_path = cls_dir / f"{split_name}_{i}.jpg"
                img = Image.new("RGB", (64, 64), color=(label * 60 + 20, 120, 40))
                img.save(img_path)
                rows.append(
                    {
                        "filepath": img_path.relative_to(tmp_path).as_posix(),
                        "class_name": cls_name,
                        "label": label,
                        "md5": f"{label}_{split_name}_{i}",
                        "split": split_name,
                    }
                )
    splits_csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(splits_csv, index=False)
    return splits_csv


def test_dataset_item_shape_and_dtype(tmp_path: Path) -> None:
    splits_csv = _create_synthetic_splits(tmp_path)
    df = pd.read_csv(splits_csv)
    tf = build_transforms(image_size=64, augment=False)
    ds = PlantDiseaseDataset(df, root_dir=tmp_path, transform=tf)

    assert len(ds) == 24
    tensor, label = ds[0]
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == torch.float32
    assert isinstance(label, int)


def test_dataloaders_exclude_test_by_default_and_are_deterministic(tmp_path: Path) -> None:
    splits_csv = _create_synthetic_splits(tmp_path)
    loaders_a, weights_a = create_dataloaders(
        splits_csv=splits_csv,
        root_dir=tmp_path,
        image_size=64,
        batch_size=4,
        seed=42,
        augment_train=False,
    )
    loaders_b, _ = create_dataloaders(
        splits_csv=splits_csv,
        root_dir=tmp_path,
        image_size=64,
        batch_size=4,
        seed=42,
        augment_train=False,
    )

    assert "train" in loaders_a and "val" in loaders_a
    assert "test" not in loaders_a

    batch_x_a, batch_y_a = next(iter(loaders_a["train"]))
    batch_x_b, batch_y_b = next(iter(loaders_b["train"]))
    assert batch_x_a.shape == (4, 3, 64, 64)
    assert torch.equal(batch_y_a, batch_y_b)
    assert torch.allclose(batch_x_a, batch_x_b)
    assert torch.allclose(weights_a, torch.ones(3))


def test_compute_class_weights_handles_imbalance() -> None:
    df = pd.DataFrame({"label": [0, 0, 0, 0, 1, 1, 2, 2]})
    weights = compute_class_weights(df, num_classes=3)
    # Class 0 has 4 samples (weight 8/(3*4)=2/3), classes 1 & 2 have 2 samples (weight 8/(3*2)=4/3)
    assert torch.allclose(weights, torch.tensor([8 / 12, 8 / 6, 8 / 6]))
