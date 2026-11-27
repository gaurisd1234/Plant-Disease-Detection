"""PyTorch Dataset, image transforms, and deterministic DataLoader builders."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_SIZE,
    NUM_WORKERS,
    PROJECT_ROOT,
    SEED,
    SPLITS_CSV,
)
from src.seed import seed_worker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(
    image_size: int = IMAGE_SIZE,
    augment: bool = False,
) -> transforms.Compose:
    """Build deterministic evaluation or augmented training image transforms."""
    if augment:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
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


class PlantDiseaseDataset(Dataset):
    """PyTorch Dataset reading images and labels from a precomputed split DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path = PROJECT_ROOT,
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
            image = img.convert("RGB")

        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = transforms.ToTensor()(image)

        label = int(row["label"])
        return tensor, label


def compute_class_weights(
    train_df: pd.DataFrame,
    num_classes: int = len(CLASS_NAMES),
) -> torch.Tensor:
    """Compute balanced inverse-frequency weights from the training split only."""
    counts = train_df["label"].value_counts().to_dict()
    total = len(train_df)
    weights = []
    for cls_idx in range(num_classes):
        cnt = counts.get(cls_idx, 0)
        if cnt == 0:
            raise ValueError(f"Training split has 0 samples for class index {cls_idx}")
        weights.append(total / (num_classes * cnt))
    return torch.tensor(weights, dtype=torch.float32)


def load_splits_df(splits_csv: Path = SPLITS_CSV) -> pd.DataFrame:
    """Load the saved canonical splits CSV."""
    if not Path(splits_csv).exists():
        raise FileNotFoundError(f"Saved splits file not found: {splits_csv}")
    return pd.read_csv(splits_csv)


def create_dataloaders(
    splits_csv: Path = SPLITS_CSV,
    root_dir: Path = PROJECT_ROOT,
    image_size: int = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    seed: int = SEED,
    augment_train: bool = True,
    include_test: bool = False,
) -> Tuple[Dict[str, DataLoader], torch.Tensor]:
    """Create train and val DataLoaders (and test only when include_test=True)."""
    df = load_splits_df(splits_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_tf = build_transforms(image_size=image_size, augment=augment_train)
    eval_tf = build_transforms(image_size=image_size, augment=False)

    train_ds = PlantDiseaseDataset(train_df, root_dir=root_dir, transform=train_tf)
    val_ds = PlantDiseaseDataset(val_df, root_dir=root_dir, transform=eval_tf)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loaders: Dict[str, DataLoader] = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            generator=generator,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
        ),
    }

    if include_test:
        test_df = df[df["split"] == "test"].reset_index(drop=True)
        test_ds = PlantDiseaseDataset(test_df, root_dir=root_dir, transform=eval_tf)
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
        )

    class_weights = compute_class_weights(train_df)
    return loaders, class_weights
