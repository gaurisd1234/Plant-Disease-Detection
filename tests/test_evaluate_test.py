"""Tests for Stage 6: held-out test evaluation and error analysis."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from src.evaluate_test import evaluate_on_test
from src.models.custom_cnn import PlantDiseaseCNN
from src.trainer import save_checkpoint


def test_evaluate_on_test_produces_report_and_metrics(tmp_path: Path) -> None:
    rows = []
    for label, cls_name in enumerate(["angular_leaf_spot", "bean_rust", "healthy"]):
        cls_dir = tmp_path / "raw" / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for split_name, count in [("train", 2), ("val", 1), ("test", 2)]:
            for i in range(count):
                img_path = cls_dir / f"{split_name}_{i}.jpg"
                Image.new("RGB", (64, 64), color=(label * 70 + 10, 120, 40)).save(img_path)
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

    model = PlantDiseaseCNN(num_classes=3, dropout=0.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(ckpt_path, model, optimizer, epoch=3, val_metrics={"macro_f1": 0.5})

    report_path = tmp_path / "final_test_report.json"
    report = evaluate_on_test(
        model_name="custom_cnn",
        checkpoint_path=ckpt_path,
        splits_csv=splits_csv,
        root_dir=tmp_path,
        image_size=64,
        batch_size=4,
        seed=42,
        report_path=report_path,
        device=torch.device("cpu"),
    )

    assert report_path.exists()
    assert report["checkpoint_epoch"] == 3
    assert report["test_metrics"]["num_samples"] == 6
    assert 0.0 <= report["test_metrics"]["accuracy"] <= 1.0
    assert report["num_misclassified"] == len(report["misclassified_samples"])
