"""Tests for Stage 1: pHash duplicate grouping, group-aware splits, and dataset stats."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageOps

from src.plantdx.data import (
    compute_dataset_stats,
    compute_dihedral_phashes,
    group_near_duplicates,
    make_group_stratified_splits,
)


def test_dihedral_phash_groups_flipped_and_rotated_copies() -> None:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    base = Image.fromarray(arr)
    flipped = ImageOps.mirror(base)
    rotated = base.transpose(Image.Transpose.ROTATE_90)
    other = Image.fromarray(rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8))

    hashes = [
        compute_dihedral_phashes(base),
        compute_dihedral_phashes(flipped),
        compute_dihedral_phashes(rotated),
        compute_dihedral_phashes(other),
    ]
    groups, stats = group_near_duplicates(hashes, hamming_threshold=4, labels=[0, 0, 0, 0])
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]
    assert stats["duplicate_groups_size_gt_1"] == 1


def test_group_stratified_split_invariants() -> None:
    rows = []
    gid = 0
    for label, cls_name in enumerate(["ClassA", "ClassB", "ClassC"]):
        # Create 20 groups per class: 5 groups of size 2, 15 singletons -> 25 imgs/class
        for i in range(20):
            size = 2 if i < 5 else 1
            for k in range(size):
                rows.append(
                    {
                        "filepath": f"raw/{cls_name}/g{gid}_{k}.jpg",
                        "class_name": cls_name,
                        "label": label,
                        "width": 256,
                        "height": 256,
                        "group_id": gid,
                    }
                )
            gid += 1

    df = pd.DataFrame(rows)
    splits = make_group_stratified_splits(
        df,
        group_col="group_id",
        label_col="label",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )

    # 1. No file appears in two splits (disjoint indices & filepaths)
    train_files = set(splits.loc[splits["split"] == "train", "filepath"])
    val_files = set(splits.loc[splits["split"] == "val", "filepath"])
    test_files = set(splits.loc[splits["split"] == "test", "filepath"])
    assert len(train_files & val_files) == 0
    assert len(train_files & test_files) == 0
    assert len(val_files & test_files) == 0
    assert len(train_files) + len(val_files) + len(test_files) == len(df)

    # 2. No duplicate group crosses a split
    train_groups = set(splits.loc[splits["split"] == "train", "group_id"])
    val_groups = set(splits.loc[splits["split"] == "val", "group_id"])
    test_groups = set(splits.loc[splits["split"] == "test", "group_id"])
    assert len(train_groups & val_groups) == 0
    assert len(train_groups & test_groups) == 0
    assert len(val_groups & test_groups) == 0

    # 3. All classes appear in every split
    all_classes = set(df["class_name"].unique())
    for split_name in ("train", "val", "test"):
        split_classes = set(splits.loc[splits["split"] == split_name, "class_name"].unique())
        assert split_classes == all_classes

    # 4. Split sizes match 70/15/15 within tight tolerance
    n = len(df)
    assert abs(len(train_files) / n - 0.70) < 0.06
    assert abs(len(val_files) / n - 0.15) < 0.06
    assert abs(len(test_files) / n - 0.15) < 0.06


def test_saved_splits_csv_if_present() -> None:
    """Validate results/splits.csv invariants whenever Stage 1 has been executed."""
    from pathlib import Path

    splits_csv = Path(__file__).resolve().parent.parent / "results" / "splits.csv"
    if not splits_csv.exists():
        pytest.skip("results/splits.csv not generated yet")

    splits = pd.read_csv(splits_csv)
    train_files = set(splits.loc[splits["split"] == "train", "filepath"])
    val_files = set(splits.loc[splits["split"] == "val", "filepath"])
    test_files = set(splits.loc[splits["split"] == "test", "filepath"])
    assert len(train_files & val_files) == 0
    assert len(train_files & test_files) == 0
    assert len(val_files & test_files) == 0

    train_groups = set(splits.loc[splits["split"] == "train", "group_id"])
    val_groups = set(splits.loc[splits["split"] == "val", "group_id"])
    test_groups = set(splits.loc[splits["split"] == "test", "group_id"])
    assert len(train_groups & val_groups) == 0
    assert len(train_groups & test_groups) == 0
    assert len(val_groups & test_groups) == 0

    all_classes = set(splits["class_name"].unique())
    for s in ("train", "val", "test"):
        assert set(splits.loc[splits["split"] == s, "class_name"].unique()) == all_classes

    n = len(splits)
    assert abs(len(train_files) / n - 0.70) < 0.02
    assert abs(len(val_files) / n - 0.15) < 0.02
    assert abs(len(test_files) / n - 0.15) < 0.02


def test_compute_dataset_stats_imbalance_ratio() -> None:
    df = pd.DataFrame(
        {
            "class_name": ["A"] * 6 + ["B"] * 2,
            "width": [256] * 8,
            "height": [256] * 8,
        }
    )
    stats = compute_dataset_stats(df)
    assert stats["num_classes"] == 2
    assert stats["imbalance_ratio"] == 3.0
