"""Tests for Stage 1: deterministic seeding and stratified data splitting."""

import random

import numpy as np
import pandas as pd
import pytest
import torch

from src.prepare_data import check_data_warnings, make_stratified_splits
from src.seed import set_seed


def _make_dummy_metadata(n_per_class: int = 40) -> pd.DataFrame:
    rows = []
    for label, cls_name in enumerate(["angular_leaf_spot", "bean_rust", "healthy"]):
        for i in range(n_per_class):
            rows.append(
                {
                    "filepath": f"data/raw/{cls_name}/img_{i:03d}.jpg",
                    "class_name": cls_name,
                    "label": label,
                    "md5": f"{label}_{i:04d}_hash",
                    "width": 500,
                    "height": 500,
                    "mode": "RGB",
                    "source_partition": "dummy",
                }
            )
    return pd.DataFrame(rows)


def test_set_seed_is_deterministic() -> None:
    set_seed(42)
    r1 = [random.random() for _ in range(3)]
    n1 = np.random.rand(3).tolist()
    t1 = torch.rand(3).tolist()

    set_seed(42)
    r2 = [random.random() for _ in range(3)]
    n2 = np.random.rand(3).tolist()
    t2 = torch.rand(3).tolist()

    assert r1 == r2
    assert n1 == n2
    assert t1 == t2


def test_stratified_split_is_deterministic_and_disjoint() -> None:
    df = _make_dummy_metadata(40)
    s1 = make_stratified_splits(df, 0.70, 0.15, 0.15, seed=42)
    # Shuffle input order and verify split assignment remains identical
    s2 = make_stratified_splits(df.sample(frac=1.0, random_state=99), 0.70, 0.15, 0.15, seed=42)

    assert s1[["md5", "split"]].equals(s2[["md5", "split"]])

    train_hashes = set(s1.loc[s1["split"] == "train", "md5"])
    val_hashes = set(s1.loc[s1["split"] == "val", "md5"])
    test_hashes = set(s1.loc[s1["split"] == "test", "md5"])
    assert len(train_hashes & val_hashes) == 0
    assert len(train_hashes & test_hashes) == 0
    assert len(val_hashes & test_hashes) == 0
    assert len(train_hashes) + len(val_hashes) + len(test_hashes) == len(df)


def test_stratified_split_preserves_class_balance() -> None:
    df = _make_dummy_metadata(40)
    splits = make_stratified_splits(df, 0.70, 0.15, 0.15, seed=42)
    counts = splits.groupby(["split", "class_name"]).size()
    assert counts["train", "angular_leaf_spot"] == 28
    assert counts["val", "angular_leaf_spot"] == 6
    assert counts["test", "angular_leaf_spot"] == 6


def test_split_rejects_duplicates_and_bad_ratios() -> None:
    df = _make_dummy_metadata(10)
    with pytest.raises(ValueError):
        make_stratified_splits(df, 0.5, 0.2, 0.2, seed=42)

    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        make_stratified_splits(dup_df, 0.70, 0.15, 0.15, seed=42)


def test_check_data_warnings_flags_tiny_classes() -> None:
    df = _make_dummy_metadata(10)
    splits = make_stratified_splits(df, 0.70, 0.15, 0.15, seed=42)
    warnings = check_data_warnings(splits, min_class_count=5)
    assert any("Tiny class" in w for w in warnings)
