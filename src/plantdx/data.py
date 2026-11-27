"""Stage 1 data pipeline: download PlantVillage, pHash duplicate grouping, group-aware splits, and EDA."""

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import imagehash
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_stage2_transforms(image_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Build 224x224 ImageNet-normalized transforms (augmented on train, clean on val/test)."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PlantVillageDataset(Dataset):
    """PyTorch Dataset reading images and labels from Stage 1's saved splits.csv."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = Path(row["filepath"])
        if not img_path.is_absolute():
            img_path = self.root_dir / img_path
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return tensor, int(row["label"])


def compute_effective_number_weights(
    train_labels: Sequence[int],
    num_classes: int,
    beta: float = 0.999,
) -> torch.Tensor:
    """Compute Cui et al. (2019) class-balanced weights from training counts only."""
    counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError("Training split has a class with 0 samples.")
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def seed_worker(worker_id: int) -> None:
    """Seed DataLoader worker deterministically."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    import random

    random.seed(worker_seed)


def create_stage2_dataloaders(
    splits_csv: Path,
    root_dir: Path,
    image_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 2,
    seed: int = 42,
    include_test: bool = False,
) -> Tuple[Dict[str, DataLoader], List[str], torch.Tensor]:
    """Build train/val DataLoaders (and test only when include_test=True) from Stage 1 splits.csv."""
    df = pd.read_csv(splits_csv)
    label_df = df[["label", "class_name"]].drop_duplicates().sort_values("label")
    class_names = label_df["class_name"].tolist()

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_ds = PlantVillageDataset(
        train_df, root_dir=root_dir, transform=build_stage2_transforms(image_size, is_train=True)
    )
    val_ds = PlantVillageDataset(
        val_df, root_dir=root_dir, transform=build_stage2_transforms(image_size, is_train=False)
    )

    pin_memory = torch.cuda.is_available()
    gen = torch.Generator().manual_seed(seed)
    persistent = num_workers > 0

    loaders: Dict[str, DataLoader] = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            generator=gen,
            persistent_workers=persistent,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            persistent_workers=persistent,
        ),
    }

    if include_test:
        test_df = df[df["split"] == "test"].reset_index(drop=True)
        test_ds = PlantVillageDataset(
            test_df, root_dir=root_dir, transform=build_stage2_transforms(image_size, is_train=False)
        )
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            persistent_workers=persistent,
        )

    cb_weights = compute_effective_number_weights(
        train_df["label"].tolist(), num_classes=len(class_names), beta=0.999
    )
    return loaders, class_names, cb_weights


class UnionFind:
    """Disjoint-set structure for grouping near-duplicate image indices."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def download_file(url: str, dest_path: Path) -> Path:
    """Download a file from URL if missing or empty."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    tmp_path.replace(dest_path)
    return dest_path


def extract_hf_label_names(parquet_path: Path) -> Dict[int, str]:
    """Read Hugging Face ClassLabel names from parquet schema metadata."""
    schema = pq.read_schema(parquet_path)
    hf_meta_raw = schema.metadata.get(b"huggingface")
    if hf_meta_raw:
        hf_meta = json.loads(hf_meta_raw.decode("utf-8"))
        features = hf_meta.get("info", {}).get("features", {})
        label_feat = features.get("label", {})
        names = label_feat.get("names")
        if isinstance(names, list) and names:
            return {i: name for i, name in enumerate(names)}
    raise ValueError(f"Could not locate Hugging Face label names in {parquet_path}")


def compute_phash_int(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit DCT perceptual hash as an unsigned Python integer."""
    h = imagehash.phash(img, hash_size=hash_size)
    return int(str(h), 16)


def compute_dihedral_phashes(img: Image.Image, hash_size: int = 8) -> List[int]:
    """Compute pHashes for original + flip + rotations using one 32x32 resize."""
    small = img.convert("L").resize(
        (hash_size * 4, hash_size * 4), Image.Resampling.LANCZOS
    )
    mirrored = ImageOps.mirror(small)
    variants = [
        small,
        small.transpose(Image.Transpose.ROTATE_90),
        small.transpose(Image.Transpose.ROTATE_180),
        small.transpose(Image.Transpose.ROTATE_270),
        mirrored,
        mirrored.transpose(Image.Transpose.ROTATE_90),
        mirrored.transpose(Image.Transpose.ROTATE_180),
        mirrored.transpose(Image.Transpose.ROTATE_270),
    ]
    hashes: List[int] = []
    for v in variants:
        h = imagehash.phash(v, hash_size=hash_size)
        hashes.append(int(str(h), 16))
    return hashes


def hamming_distance_64(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (a ^ b).bit_count()


def group_near_duplicates(
    hashes_per_item: Sequence[Sequence[int]],
    hamming_threshold: int = 4,
    labels: Optional[Sequence[int]] = None,
    same_label_only: bool = True,
) -> Tuple[List[int], Dict]:
    """Group images whose perceptual hashes are within hamming_threshold using multi-index bucketing.

    Splits 64-bit hashes into (hamming_threshold + 1) chunks so by the Pigeonhole
    Principle any pair within hamming_threshold shares at least one exact chunk.
    """
    n = len(hashes_per_item)
    uf = UnionFind(n)

    num_chunks = hamming_threshold + 1
    chunk_widths = [64 // num_chunks + (1 if i < (64 % num_chunks) else 0) for i in range(num_chunks)]
    chunk_shifts = []
    chunk_masks = []
    shift = 0
    for w in chunk_widths:
        chunk_shifts.append(shift)
        chunk_masks.append((1 << w) - 1)
        shift += w

    # Index primary hash (index 0) into buckets, then query all orientation hashes of each item
    buckets: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(num_chunks)]
    primary_hashes = [h_list[0] for h_list in hashes_per_item]

    for idx, h0 in enumerate(primary_hashes):
        for c_idx in range(num_chunks):
            key = (h0 >> chunk_shifts[c_idx]) & chunk_masks[c_idx]
            buckets[c_idx][key].append(idx)

    candidate_pairs_checked = 0
    matched_edges = 0
    for idx, h_list in enumerate(hashes_per_item):
        seen_candidates = set()
        for h_query in h_list:
            for c_idx in range(num_chunks):
                key = (h_query >> chunk_shifts[c_idx]) & chunk_masks[c_idx]
                for cand in buckets[c_idx].get(key, ()):
                    if cand <= idx or cand in seen_candidates:
                        continue
                    if same_label_only and labels is not None and labels[cand] != labels[idx]:
                        continue
                    seen_candidates.add(cand)
                    candidate_pairs_checked += 1
                    if hamming_distance_64(h_query, primary_hashes[cand]) <= hamming_threshold:
                        uf.union(idx, cand)
                        matched_edges += 1

    # Map root ids to contiguous group_ids 0..G-1
    root_to_gid: Dict[int, int] = {}
    group_ids: List[int] = []
    group_sizes: Dict[int, int] = defaultdict(int)
    for idx in range(n):
        root = uf.find(idx)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        gid = root_to_gid[root]
        group_ids.append(gid)
        group_sizes[gid] += 1

    multi_item_groups = [sz for sz in group_sizes.values() if sz > 1]
    stats = {
        "total_images": n,
        "total_groups": len(group_sizes),
        "duplicate_groups_size_gt_1": len(multi_item_groups),
        "images_in_duplicate_groups": sum(multi_item_groups),
        "max_group_size": max(group_sizes.values()) if group_sizes else 0,
        "candidate_pairs_checked": candidate_pairs_checked,
        "matched_edges": matched_edges,
    }
    return group_ids, stats


def make_group_stratified_splits(
    df: pd.DataFrame,
    group_col: str = "group_id",
    label_col: str = "label",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign indivisible duplicate groups to train/val/test preserving per-class ratios."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    rng = np.random.default_rng(seed)

    # Aggregate each group: determine size and majority label
    group_records = []
    for gid, gdf in df.groupby(group_col, sort=True):
        majority_label = int(gdf[label_col].mode().iloc[0])
        group_records.append(
            {
                "group_id": gid,
                "label": majority_label,
                "size": len(gdf),
            }
        )
    groups_df = pd.DataFrame(group_records)

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    group_to_split: Dict[int, str] = {}

    for cls_label, cls_groups in groups_df.groupby("label", sort=True):
        cls_total_imgs = int(cls_groups["size"].sum())
        if len(cls_groups) < 3:
            raise ValueError(
                f"Class {cls_label} has only {len(cls_groups)} groups (< 3); cannot populate all splits."
            )

        # Shuffle deterministically, then place larger groups first to minimize remainder skew
        indices = np.arange(len(cls_groups))
        rng.shuffle(indices)
        shuffled = cls_groups.iloc[indices].copy()
        shuffled = shuffled.sort_values(by="size", ascending=False, kind="mergesort")

        targets = {s: cls_total_imgs * r for s, r in ratios.items()}
        counts = {"train": 0, "val": 0, "test": 0}
        group_counts = {"train": 0, "val": 0, "test": 0}

        # First guarantee every split receives at least one group of this class
        rows_list = list(shuffled.itertuples(index=False))
        # Assign one small-ish group to val and test if needed, or assign largest to train, next to val, next to test
        # Assigning sequentially from largest deficit naturally covers train/val/test when >=3 groups exist,
        # and explicit reservation ensures no tiny class ever gets 0 groups in val/test.
        reserved = {}
        if len(rows_list) >= 3:
            # Reserve the last two (smallest) groups for val and test if needed, or assign dynamically
            pass

        remaining_groups = len(rows_list)
        for row in rows_list:
            empty_splits = [s for s in ("val", "test", "train") if group_counts[s] == 0]
            if empty_splits and remaining_groups <= len(empty_splits):
                chosen = empty_splits[0]
            else:
                # Choose split with largest relative deficit (target - current) / target
                chosen = max(
                    ("train", "val", "test"),
                    key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
                )
            group_to_split[row.group_id] = chosen
            counts[chosen] += int(row.size)
            group_counts[chosen] += 1
            remaining_groups -= 1

    out = df.copy()
    out["split"] = out[group_col].map(group_to_split)
    return out


def make_naive_random_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Naive image-level stratified split ignoring duplicate groups (for leakage demo)."""
    train_df, temp_df = train_test_split(
        df, test_size=(val_ratio + test_ratio), stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_df["label"],
        random_state=seed,
    )
    out = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    return out


def compute_dataset_stats(df: pd.DataFrame) -> Dict:
    """Compute class counts, image size distribution, and imbalance ratio."""
    counts = df["class_name"].value_counts().sort_index()
    max_cls = str(counts.idxmax())
    min_cls = str(counts.idxmin())
    max_cnt = int(counts.max())
    min_cnt = int(counts.min())
    imbalance_ratio = max_cnt / min_cnt

    size_counts = (
        df.apply(lambda r: f"{int(r['width'])}x{int(r['height'])}", axis=1)
        .value_counts()
        .to_dict()
    )
    return {
        "total_images": int(len(df)),
        "num_classes": int(df["class_name"].nunique()),
        "images_per_class": {str(k): int(v) for k, v in counts.items()},
        "largest_class": {"name": max_cls, "count": max_cnt},
        "smallest_class": {"name": min_cls, "count": min_cnt},
        "imbalance_ratio": float(imbalance_ratio),
        "image_size_distribution": {str(k): int(v) for k, v in size_counts.items()},
    }


def save_class_distribution_plot(df: pd.DataFrame, out_path: Path) -> None:
    """Save a horizontal bar chart of images per class to out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = df["class_name"].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 11))
    ax.barh(counts.index, counts.values, color="#2e7d32")
    ax.set_xlabel("Number of Images")
    ax.set_title(f"PlantVillage Class Distribution (n={len(df)}, classes={len(counts)})")
    for idx, val in enumerate(counts.values):
        ax.text(val + 20, idx, str(val), va="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def prepare_plantvillage(
    parquet_urls: Dict[str, str],
    downloads_dir: Path,
    raw_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    hash_size: int = 8,
    hamming_threshold: int = 6,
    check_dihedral: bool = True,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    pixel_cache_size: int = 24,
) -> Tuple[pd.DataFrame, Dict, Dict, np.ndarray]:
    """Download, extract, deduplicate via pHash, split by group, and save artifacts."""
    downloads_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    parquet_paths: Dict[str, Path] = {}
    for name, url in parquet_urls.items():
        dest = downloads_dir / f"{name}.parquet"
        print(f"Downloading/verifying {name} -> {dest}", flush=True)
        parquet_paths[name] = download_file(url, dest)

    first_pq = next(iter(parquet_paths.values()))
    label_map = extract_hf_label_names(first_pq)

    records: List[Dict] = []
    hashes_per_item: List[List[int]] = []
    cached_pixels: List[np.ndarray] = []
    corrupt_count = 0

    project_root = results_dir.parent

    for part_name, pq_path in sorted(parquet_paths.items()):
        df_part = pd.read_parquet(pq_path)
        for idx, row in tqdm(
            df_part.iterrows(),
            total=len(df_part),
            desc=f"Extracting {part_name}",
            leave=False,
        ):
            label_id = int(row["label"])
            class_name = label_map[label_id]
            img_bytes = row["image"]["bytes"]
            md5 = hashlib.md5(img_bytes).hexdigest()

            try:
                with Image.open(io.BytesIO(img_bytes)) as img:
                    rgb = img.convert("RGB")
                    w, h = rgb.size
                    mode = img.mode
            except Exception:
                corrupt_count += 1
                continue

            safe_cls = class_name.replace("/", "_")
            out_path = raw_dir / safe_cls / f"{part_name}_{idx:05d}_{md5[:8]}.jpg"
            if not out_path.exists():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "wb") as f:
                    f.write(img_bytes)

            if check_dihedral:
                h_list = compute_dihedral_phashes(rgb, hash_size=hash_size)
            else:
                h_list = [compute_phash_int(rgb, hash_size=hash_size)]
            hashes_per_item.append(h_list)

            small_rgb = rgb.resize(
                (pixel_cache_size, pixel_cache_size), Image.Resampling.BILINEAR
            )
            cached_pixels.append(np.asarray(small_rgb, dtype=np.uint8))

            records.append(
                {
                    "filepath": out_path.relative_to(project_root).as_posix(),
                    "class_name": class_name,
                    "label": label_id,
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "md5": md5,
                    "phash": f"{h_list[0]:016x}",
                }
            )

    meta_df = pd.DataFrame(records)
    labels_seq = meta_df["label"].tolist()
    group_ids, dedup_stats = group_near_duplicates(
        hashes_per_item,
        hamming_threshold=hamming_threshold,
        labels=labels_seq,
        same_label_only=True,
    )
    meta_df["group_id"] = group_ids

    splits_csv = results_dir / "splits.csv"
    if splits_csv.exists():
        print(f"Found existing {splits_csv}; loading saved split assignments.", flush=True)
        splits_df = pd.read_csv(splits_csv)
    else:
        splits_df = make_group_stratified_splits(
            meta_df,
            group_col="group_id",
            label_col="label",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        splits_df.to_csv(splits_csv, index=False)

    dataset_stats = compute_dataset_stats(splits_df)
    dataset_stats["corrupt_images_skipped"] = corrupt_count
    save_class_distribution_plot(splits_df, figures_dir / "class_distribution.png")

    pixels_arr = np.stack(cached_pixels, axis=0)
    return splits_df, dataset_stats, dedup_stats, pixels_arr
