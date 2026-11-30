"""OpenCV leaf segmentation and background removal (HSV + morphology + largest component)."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEGMENT_PRESETS: Dict[str, Dict] = {
    "hsv_green_only": {
        "lower": (25, 35, 35),
        "upper": (95, 255, 255),
        "close_ksize": 7,
        "open_ksize": 5,
        "fill_holes": False,
    },
    "hsv_leaf_lesion": {
        "lower": (10, 30, 35),
        "upper": (95, 255, 255),
        "close_ksize": 7,
        "open_ksize": 5,
        "fill_holes": True,
    },
}


def segment_leaf_bgr(
    img_bgr: np.ndarray,
    preset: str = "hsv_leaf_lesion",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Segment leaf foreground from BGR image using HSV thresholding, morphology, and LCC."""
    if preset not in SEGMENT_PRESETS:
        raise ValueError(f"Unknown segmentation preset: {preset}")
    cfg = SEGMENT_PRESETS[preset]

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(cfg["lower"], dtype=np.uint8)
    upper = np.array(cfg["upper"], dtype=np.uint8)
    raw_mask = cv2.inRange(hsv, lower, upper)

    close_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (int(cfg["close_ksize"]), int(cfg["close_ksize"]))
    )
    open_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (int(cfg["open_ksize"]), int(cfg["open_ksize"]))
    )
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_k)

    num_labels, labels_map, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    num_fg_components = max(0, int(num_labels - 1))

    final_mask = np.zeros_like(cleaned)
    if num_fg_components > 0:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_label = int(np.argmax(areas)) + 1
        final_mask[labels_map == largest_label] = 255

        if bool(cfg["fill_holes"]):
            contours, _ = cv2.findContours(
                final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(final_mask, contours, -1, 255, thickness=cv2.FILLED)

    mask_fraction = float(np.mean(final_mask > 0))
    fallback_empty = mask_fraction < 0.01

    segmented_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=final_mask)
    diagnostics = {
        "mask_fraction": mask_fraction,
        "num_components_before_lcc": num_fg_components,
        "fallback_empty": fallback_empty,
    }
    return segmented_bgr, final_mask, diagnostics


def presegment_split_subset(
    df: pd.DataFrame,
    split_names: Sequence[str],
    root_dir: Path,
    out_dir: Path,
    preset: str,
) -> Tuple[pd.DataFrame, Dict]:
    """Segment images for specified splits and save to out_dir/<preset>/..., returning updated df."""
    sub_df = df[df["split"].isin(split_names)].copy().reset_index(drop=True)
    new_paths: List[str] = []
    mask_fractions: List[float] = []
    empty_count = 0
    low_cov_count = 0
    high_cov_count = 0

    preset_dir = out_dir / preset
    for idx, row in tqdm(
        sub_df.iterrows(),
        total=len(sub_df),
        desc=f"Segmenting {preset} ({'+'.join(split_names)})",
        leave=False,
    ):
        src_rel = Path(row["filepath"])
        src_abs = src_rel if src_rel.is_absolute() else root_dir / src_rel
        # Preserve class_name/filename structure under data/segmented/<preset>/
        dst_abs = preset_dir / src_rel.parent.name / src_rel.name
        dst_abs.parent.mkdir(parents=True, exist_ok=True)

        img_bgr = cv2.imread(str(src_abs))
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {src_abs}")

        seg_bgr, _, diag = segment_leaf_bgr(img_bgr, preset=preset)
        if not dst_abs.exists():
            cv2.imwrite(str(dst_abs), seg_bgr)

        mf = diag["mask_fraction"]
        mask_fractions.append(mf)
        if diag["fallback_empty"]:
            empty_count += 1
        if mf < 0.12:
            low_cov_count += 1
        if mf > 0.85:
            high_cov_count += 1

        new_paths.append(dst_abs.relative_to(root_dir).as_posix())

    sub_df["filepath"] = new_paths
    sub_df["mask_fraction"] = mask_fractions
    stats = {
        "preset": preset,
        "splits": list(split_names),
        "num_images": int(len(sub_df)),
        "mask_fraction_mean": float(np.mean(mask_fractions)) if mask_fractions else 0.0,
        "mask_fraction_std": float(np.std(mask_fractions)) if mask_fractions else 0.0,
        "mask_fraction_min": float(np.min(mask_fractions)) if mask_fractions else 0.0,
        "mask_fraction_max": float(np.max(mask_fractions)) if mask_fractions else 0.0,
        "empty_masks_lt_1pct": int(empty_count),
        "low_coverage_lt_12pct": int(low_cov_count),
        "high_coverage_gt_85pct": int(high_cov_count),
    }
    return sub_df, stats


def save_before_after_12(
    val_df: pd.DataFrame,
    root_dir: Path,
    preset: str,
    out_path: Path,
) -> List[Dict]:
    """Render 12 before/after segmentation pairs (8 clean + 4 failure/edge cases) from val."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for _, row in val_df.iterrows():
        src_abs = root_dir / Path(row["filepath"])
        img_bgr = cv2.imread(str(src_abs))
        if img_bgr is None:
            continue
        seg_bgr, _, diag = segment_leaf_bgr(img_bgr, preset=preset)
        records.append(
            {
                "filepath": str(row["filepath"]),
                "class_name": str(row["class_name"]),
                "mask_fraction": diag["mask_fraction"],
                "orig_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                "seg_rgb": cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB),
            }
        )

    # Pick 8 diverse good cases (0.25 <= mask_fraction <= 0.65) and 4 edge/failure cases (2 lowest, 2 highest)
    good_pool = [r for r in records if 0.25 <= r["mask_fraction"] <= 0.65]
    seen_cls = set()
    good_selected = []
    for r in good_pool:
        if r["class_name"] not in seen_cls:
            good_selected.append(r)
            seen_cls.add(r["class_name"])
        if len(good_selected) == 8:
            break
    if len(good_selected) < 8:
        good_selected = good_pool[:8]

    by_cov = sorted(records, key=lambda r: r["mask_fraction"])
    low_failures = by_cov[:2]
    high_failures = by_cov[-2:]
    selected = good_selected + low_failures + high_failures

    fig, axes = plt.subplots(4, 6, figsize=(16, 11))
    for i, item in enumerate(selected[:12]):
        row_idx = i // 3
        col_pair = (i % 3) * 2
        ax_orig = axes[row_idx, col_pair]
        ax_seg = axes[row_idx, col_pair + 1]

        tag = "FAILURE/EDGE" if i >= 8 else "GOOD"
        color = "red" if i >= 8 else "green"
        cls_short = item["class_name"].replace("___", ": ").replace("_", " ")[:24]

        ax_orig.imshow(item["orig_rgb"])
        ax_orig.set_title(f"{cls_short}\nOriginal", fontsize=7.5)
        ax_orig.axis("off")

        ax_seg.imshow(item["seg_rgb"])
        ax_seg.set_title(
            f"{tag} (cov={item['mask_fraction']:.3f})\nSegmented ({preset})",
            fontsize=7.5,
            color=color,
        )
        ax_seg.axis("off")

    fig.suptitle(
        f"Leaf Segmentation Before/After ({preset}): 8 Typical + 4 Failure/Edge Cases",
        fontsize=12,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return [
        {
            "filepath": r["filepath"],
            "class_name": r["class_name"],
            "mask_fraction": float(r["mask_fraction"]),
            "category": "failure_or_edge" if idx >= 8 else "typical",
        }
        for idx, r in enumerate(selected[:12])
    ]
