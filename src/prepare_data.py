"""Download, validate, deduplicate, and create a single saved stratified split."""

import hashlib
import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import (
    BEANS_LABEL_MAP,
    BEANS_PARQUET_URLS,
    DOWNLOADS_DIR,
    RAW_DATA_DIR,
    SEED,
    SPLIT_SUMMARY_JSON,
    SPLITS_CSV,
    SPLITS_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.seed import set_seed


def md5_bytes(data: bytes) -> str:
    """Return hex MD5 digest for raw bytes."""
    return hashlib.md5(data).hexdigest()


def download_file(url: str, dest_path: Path) -> Path:
    """Download a file from URL to dest_path if it does not already exist."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    tmp_path.replace(dest_path)
    return dest_path


def extract_beans_parquets(
    parquet_paths: Dict[str, Path],
    raw_dir: Path,
) -> Tuple[pd.DataFrame, Dict]:
    """Extract images from HuggingFace beans parquet files with integrity & dedup checks."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: Dict[str, str] = {}
    records: List[Dict] = []
    corrupt_count = 0
    duplicate_count = 0
    total_rows = 0
    widths: List[int] = []
    heights: List[int] = []
    modes: Dict[str, int] = {}

    for source_name, parquet_path in sorted(parquet_paths.items()):
        df = pd.read_parquet(parquet_path)
        for idx, row in df.iterrows():
            total_rows += 1
            label_id = int(row["labels"])
            class_name = BEANS_LABEL_MAP[label_id]
            img_info = row["image"]
            img_bytes = img_info["bytes"]

            # Check exact byte-level duplicate before writing
            digest = md5_bytes(img_bytes)
            if digest in seen_hashes:
                duplicate_count += 1
                continue

            # Verify image can be opened and decoded cleanly
            try:
                with Image.open(io.BytesIO(img_bytes)) as img:
                    img.verify()
                with Image.open(io.BytesIO(img_bytes)) as img:
                    w, h = img.size
                    mode = img.mode
            except Exception:
                corrupt_count += 1
                continue

            class_dir = raw_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            out_filename = f"{source_name}_{idx:04d}_{digest[:8]}.jpg"
            out_path = class_dir / out_filename
            if not out_path.exists():
                with open(out_path, "wb") as f:
                    f.write(img_bytes)

            seen_hashes[digest] = str(out_path)
            widths.append(w)
            heights.append(h)
            modes[mode] = modes.get(mode, 0) + 1

            rel_path = out_path.as_posix()
            records.append(
                {
                    "filepath": rel_path,
                    "class_name": class_name,
                    "label": label_id,
                    "md5": digest,
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "source_partition": source_name,
                }
            )

    metadata_df = pd.DataFrame(records)
    eda_stats = {
        "total_raw_rows": total_rows,
        "corrupt_images_removed": corrupt_count,
        "exact_duplicates_removed": duplicate_count,
        "unique_valid_images": len(metadata_df),
        "image_modes": modes,
        "width_min_max": [min(widths), max(widths)] if widths else [],
        "height_min_max": [min(heights), max(heights)] if heights else [],
    }
    return metadata_df, eda_stats


def make_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> pd.DataFrame:
    """Split DataFrame into mutually exclusive stratified train, val, and test sets."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    if df["md5"].duplicated().any():
        raise ValueError("Duplicate md5 hashes found prior to splitting")

    # Sort deterministically before splitting so input row order never affects splits
    df_sorted = df.sort_values(by=["md5", "filepath"]).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df_sorted,
        test_size=(val_ratio + test_ratio),
        stratify=df_sorted["label"],
        random_state=seed,
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return combined


def check_data_warnings(splits_df: pd.DataFrame, min_class_count: int = 30) -> List[str]:
    """Flag suspicious dataset properties such as tiny classes or split hash overlap."""
    warnings: List[str] = []
    for split_name in ["train", "val", "test"]:
        sub = splits_df[splits_df["split"] == split_name]
        counts = sub["class_name"].value_counts().to_dict()
        for cls_name, cnt in counts.items():
            if cnt < min_class_count:
                warnings.append(
                    f"Tiny class in {split_name}: {cls_name} has only {cnt} samples (< {min_class_count})."
                )

    train_hashes = set(splits_df.loc[splits_df["split"] == "train", "md5"])
    val_hashes = set(splits_df.loc[splits_df["split"] == "val", "md5"])
    test_hashes = set(splits_df.loc[splits_df["split"] == "test", "md5"])
    if train_hashes & val_hashes:
        warnings.append(f"Leakage between train and val: {len(train_hashes & val_hashes)} shared md5s.")
    if train_hashes & test_hashes:
        warnings.append(f"Leakage between train and test: {len(train_hashes & test_hashes)} shared md5s.")
    if val_hashes & test_hashes:
        warnings.append(f"Leakage between val and test: {len(val_hashes & test_hashes)} shared md5s.")
    return warnings


def main() -> None:
    """Run data download, extraction, EDA checks, and save the canonical splits."""
    set_seed(SEED)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    if SPLITS_CSV.exists():
        print(f"Splits already exist at {SPLITS_CSV}. Refusing to overwrite saved splits.")
        existing = pd.read_csv(SPLITS_CSV)
        print(existing.groupby(["split", "class_name"]).size().unstack(fill_value=0))
        return

    parquet_paths: Dict[str, Path] = {}
    for name, url in BEANS_PARQUET_URLS.items():
        dest = DOWNLOADS_DIR / f"{name}.parquet"
        print(f"Fetching {name} -> {dest}")
        parquet_paths[name] = download_file(url, dest)

    metadata_df, eda_stats = extract_beans_parquets(parquet_paths, RAW_DATA_DIR)
    # Convert absolute paths to project-relative POSIX paths for portability
    project_root = RAW_DATA_DIR.parent.parent
    metadata_df["filepath"] = metadata_df["filepath"].apply(
        lambda p: Path(p).relative_to(project_root).as_posix()
    )

    splits_df = make_stratified_splits(metadata_df, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED)
    warnings = check_data_warnings(splits_df)

    splits_df.to_csv(SPLITS_CSV, index=False)

    split_counts = (
        splits_df.groupby(["split", "class_name"]).size().unstack(fill_value=0).to_dict()
    )
    summary = {
        "seed": SEED,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "eda": eda_stats,
        "split_totals": splits_df["split"].value_counts().to_dict(),
        "class_counts_by_split": splits_df.groupby(["split", "class_name"]).size().to_dict(),
        "warnings": warnings,
    }
    # Convert tuple keys in class_counts_by_split to strings for JSON
    summary["class_counts_by_split"] = {
        f"{k[0]}/{k[1]}": int(v) for k, v in summary["class_counts_by_split"].items()
    }
    with open(SPLIT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== EDA & SPLIT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nSplit x Class table:")
    print(splits_df.groupby(["split", "class_name"]).size().unstack(fill_value=0))
    if warnings:
        print("\nSUSPICIOUS WARNINGS:")
        for w in warnings:
            print(" -", w)
    else:
        print("\nIntegrity check passed: 0 duplicate/leakage/tiny-class warnings.")


if __name__ == "__main__":
    main()
