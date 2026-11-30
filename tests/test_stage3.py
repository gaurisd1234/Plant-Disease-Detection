"""Tests for Stage 3: OpenCV leaf segmentation, morphology, LCC, and preset validation."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.plantdx.segment import presegment_split_subset, segment_leaf_bgr


def test_segment_leaf_removes_grey_background_and_small_specks() -> None:
    # Create synthetic grey background (140, 140, 140) with a green leaf + small noise dot
    img = np.full((128, 128, 3), 140, dtype=np.uint8)
    # Green leaf ellipse in center (BGR: B=30, G=160, R=40)
    cv2.ellipse(img, (64, 64), (35, 25), 0, 0, 360, (30, 160, 40), thickness=-1)
    # Small detached green noise dot in corner (should be removed by open + LCC)
    cv2.circle(img, (10, 10), 2, (30, 160, 40), thickness=-1)

    seg, mask, diag = segment_leaf_bgr(img, preset="hsv_leaf_lesion")
    assert seg.shape == img.shape
    assert mask.shape == (128, 128)
    # Corner background & tiny speck must be zeroed out
    assert np.all(seg[10, 10] == 0)
    assert np.all(seg[5, 120] == 0)
    # Leaf center must remain intact
    assert seg[64, 64, 1] > 100
    assert 0.10 < diag["mask_fraction"] < 0.40


def test_hsv_leaf_lesion_preserves_brown_spot_inside_leaf() -> None:
    img = np.full((128, 128, 3), 160, dtype=np.uint8)
    cv2.ellipse(img, (64, 64), (38, 28), 0, 0, 360, (35, 150, 45), thickness=-1)
    # Add a pale white/grey lesion spot inside the leaf
    cv2.circle(img, (64, 64), 7, (200, 200, 200), thickness=-1)

    _, mask_green, _ = segment_leaf_bgr(img, preset="hsv_green_only")
    _, mask_lesion, _ = segment_leaf_bgr(img, preset="hsv_leaf_lesion")

    # Hole-filling inside hsv_leaf_lesion keeps the interior lesion pixel active
    assert mask_green[64, 64] == 0
    assert mask_lesion[64, 64] == 255


def test_presegment_split_subset_writes_only_requested_splits(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw" / "Apple___healthy"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for split_name in ("train", "val", "test"):
        p = raw_dir / f"{split_name}_0.jpg"
        img = np.full((64, 64, 3), 150, dtype=np.uint8)
        cv2.circle(img, (32, 32), 18, (30, 160, 40), thickness=-1)
        cv2.imwrite(str(p), img)
        rows.append(
            {
                "filepath": p.relative_to(tmp_path).as_posix(),
                "class_name": "Apple___healthy",
                "label": 0,
                "split": split_name,
            }
        )
    df = pd.DataFrame(rows)
    out_df, stats = presegment_split_subset(
        df, ["train", "val"], tmp_path, tmp_path / "data" / "segmented", preset="hsv_leaf_lesion"
    )
    assert len(out_df) == 2
    assert set(out_df["split"].unique()) == {"train", "val"}
    assert stats["num_images"] == 2
    assert not (tmp_path / "data" / "segmented" / "hsv_leaf_lesion" / "Apple___healthy" / "test_0.jpg").exists()
