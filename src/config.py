"""Central configuration constants for the Plant Disease Detection project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOWNLOADS_DIR = DATA_DIR / "downloads"
RAW_DATA_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
SPLITS_CSV = SPLITS_DIR / "splits.csv"
SPLIT_SUMMARY_JSON = SPLITS_DIR / "split_summary.json"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"

SEED = 42
IMAGE_SIZE = 128
BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows-safe default for deterministic DataLoader behavior

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

CLASS_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"]

# Official Hugging Face parquet mirrors of Makerere AI Lab's iBean dataset
BEANS_PARQUET_URLS = {
    "orig_train": "https://huggingface.co/datasets/beans/resolve/main/data/train-00000-of-00001.parquet",
    "orig_val": "https://huggingface.co/datasets/beans/resolve/main/data/validation-00000-of-00001.parquet",
    "orig_test": "https://huggingface.co/datasets/beans/resolve/main/data/test-00000-of-00001.parquet",
}
BEANS_LABEL_MAP = {
    0: "angular_leaf_spot",
    1: "bean_rust",
    2: "healthy",
}
