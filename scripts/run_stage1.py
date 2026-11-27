"""Stage 1 runner: download PlantVillage, pHash grouping, group-aware splits, and leakage demo."""

import json
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.plantdx.data import (
    make_naive_random_splits,
    prepare_plantvillage,
)
from src.plantdx.models import TinyBaselineCNN
from src.plantdx.train import set_seed


def run_tiny_cnn_val_accuracy(
    pixels_arr: np.ndarray,
    labels_arr: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    num_classes: int,
    epochs: int = 2,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> float:
    """Train TinyBaselineCNN for a few epochs on cached pixels and return val accuracy."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Convert (N, H, W, C) uint8 -> (N, C, H, W) float32 in [0, 1]
    x_train = torch.from_numpy(pixels_arr[train_idx]).permute(0, 3, 1, 2).float() / 255.0
    y_train = torch.from_numpy(labels_arr[train_idx]).long()
    x_val = torch.from_numpy(pixels_arr[val_idx]).permute(0, 3, 1, 2).float() / 255.0
    y_val = torch.from_numpy(labels_arr[val_idx]).long()

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )

    model = TinyBaselineCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for bx, by in val_loader:
            preds = model(bx.to(device)).argmax(dim=1).cpu()
            correct += int((preds == by).sum().item())
            total += len(by)
    return correct / max(total, 1)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((project_root / "configs" / "stage1.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)

    splits_df, dataset_stats, dedup_stats, pixels_arr = prepare_plantvillage(
        parquet_urls=cfg["dataset"]["urls"],
        downloads_dir=project_root / "data" / "downloads",
        raw_dir=project_root / "data" / "raw" / "plantvillage",
        results_dir=project_root / "results",
        figures_dir=project_root / "figures",
        hash_size=int(cfg["dedup"]["hash_size"]),
        hamming_threshold=int(cfg["dedup"]["hamming_threshold"]),
        check_dihedral=bool(cfg["dedup"]["check_dihedral"]),
        train_ratio=float(cfg["splits"]["train_ratio"]),
        val_ratio=float(cfg["splits"]["val_ratio"]),
        test_ratio=float(cfg["splits"]["test_ratio"]),
        seed=seed,
        pixel_cache_size=int(cfg["leakage_demo"]["image_size"]),
    )

    # Map filepath -> index in pixels_arr
    labels_arr = splits_df["label"].to_numpy(dtype=np.int64)
    num_classes = dataset_stats["num_classes"]

    # (a) Naive random split (ignores duplicate groups)
    naive_df = make_naive_random_splits(
        splits_df.drop(columns=["split"]).assign(_row_idx=np.arange(len(splits_df))),
        train_ratio=float(cfg["splits"]["train_ratio"]),
        val_ratio=float(cfg["splits"]["val_ratio"]),
        test_ratio=float(cfg["splits"]["test_ratio"]),
        seed=seed,
    )
    naive_train_idx = naive_df.loc[naive_df["split"] == "train", "_row_idx"].to_numpy()
    naive_val_idx = naive_df.loc[naive_df["split"] == "val", "_row_idx"].to_numpy()

    # (b) Group-aware split (from results/splits.csv)
    group_train_idx = splits_df.index[splits_df["split"] == "train"].to_numpy()
    group_val_idx = splits_df.index[splits_df["split"] == "val"].to_numpy()

    demo_cfg = cfg["leakage_demo"]
    naive_val_acc = run_tiny_cnn_val_accuracy(
        pixels_arr=pixels_arr,
        labels_arr=labels_arr,
        train_idx=naive_train_idx,
        val_idx=naive_val_idx,
        num_classes=num_classes,
        epochs=int(demo_cfg["epochs"]),
        batch_size=int(demo_cfg["batch_size"]),
        lr=float(demo_cfg["lr"]),
        seed=seed,
    )
    group_val_acc = run_tiny_cnn_val_accuracy(
        pixels_arr=pixels_arr,
        labels_arr=labels_arr,
        train_idx=group_train_idx,
        val_idx=group_val_idx,
        num_classes=num_classes,
        epochs=int(demo_cfg["epochs"]),
        batch_size=int(demo_cfg["batch_size"]),
        lr=float(demo_cfg["lr"]),
        seed=seed,
    )

    split_totals = splits_df["split"].value_counts().to_dict()
    summary: Dict = {
        "source": cfg["dataset"]["source"],
        "license": cfg["dataset"]["license"],
        "dataset_stats": dataset_stats,
        "dedup_stats": dedup_stats,
        "split_totals": {str(k): int(v) for k, v in split_totals.items()},
        "leakage_demo": {
            "model": "TinyBaselineCNN",
            "image_size": int(demo_cfg["image_size"]),
            "epochs": int(demo_cfg["epochs"]),
            "naive_random_split_val_acc": naive_val_acc,
            "group_aware_split_val_acc": group_val_acc,
            "accuracy_drop": naive_val_acc - group_val_acc,
        },
        "limitation": (
            "Perceptual hashing (imagehash.phash) detects digital copies and near-duplicate "
            "augmented variants of the same photograph, but will NOT catch two distinct "
            "photographs taken of the same physical leaf."
        ),
    }

    summary_path = project_root / "results" / "stage1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== STAGE 1 PLANTVILLAGE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
