"""Final one-time evaluation on the held-out test split and error analysis."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_SIZE,
    PROJECT_ROOT,
    REPORTS_DIR,
    SEED,
    SPLITS_CSV,
)
from src.dataset import create_dataloaders, load_splits_df
from src.metrics import format_confusion_matrix
from src.seed import set_seed
from src.train import build_model
from src.trainer import evaluate_epoch, load_checkpoint


def evaluate_on_test(
    model_name: str,
    checkpoint_path: Path,
    splits_csv: Path = SPLITS_CSV,
    root_dir: Path = PROJECT_ROOT,
    image_size: int = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
    report_path: Optional[Path] = REPORTS_DIR / "final_test_report.json",
    device: Optional[torch.device] = None,
) -> Dict:
    """Evaluate a frozen checkpoint once on the held-out test split."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, class_weights = create_dataloaders(
        splits_csv=splits_csv,
        root_dir=root_dir,
        image_size=image_size,
        batch_size=batch_size,
        seed=seed,
        augment_train=False,
        include_test=True,
    )
    test_loader = loaders["test"]

    model = build_model(
        model_name=model_name,
        num_classes=len(CLASS_NAMES),
        pretrained=False,
    ).to(device)
    payload = load_checkpoint(Path(checkpoint_path), model, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    metrics = evaluate_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        class_names=CLASS_NAMES,
    )

    # Collect per-sample misclassifications for error analysis
    df = load_splits_df(splits_csv)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    model.eval()
    all_preds: List[int] = []
    all_confs: List[float] = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            logits = model(inputs.to(device))
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_confs.extend(confs.cpu().tolist())

    misclassified: List[Dict] = []
    for idx, (pred_idx, conf) in enumerate(zip(all_preds, all_confs)):
        true_idx = int(test_df.iloc[idx]["label"])
        if pred_idx != true_idx:
            misclassified.append(
                {
                    "filepath": str(test_df.iloc[idx]["filepath"]),
                    "true_class": CLASS_NAMES[true_idx],
                    "predicted_class": CLASS_NAMES[pred_idx],
                    "confidence": float(conf),
                }
            )

    warnings: List[str] = []
    if metrics["accuracy"] >= 0.99:
        warnings.append(
            f"Suspiciously high test accuracy ({metrics['accuracy']}); double-check for leakage."
        )

    report = {
        "model": model_name,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "test_metrics": metrics,
        "num_misclassified": len(misclassified),
        "misclassified_samples": misclassified,
        "warnings": warnings,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final evaluation on the held-out test set.")
    parser.add_argument("--model", type=str, required=True, choices=["custom_cnn", "resnet18"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate_on_test(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    m = report["test_metrics"]
    print("\n=== FINAL HELD-OUT TEST EVALUATION ===")
    print(f"model: {report['model']}")
    print(f"checkpoint_epoch: {report['checkpoint_epoch']}")
    print(f"num_samples: {m['num_samples']}")
    print(f"test_loss: {m['loss']}")
    print(f"test_accuracy: {m['accuracy']}")
    print(f"test_macro_f1: {m['macro_f1']}")
    print("per_class:")
    print(json.dumps(m["per_class"], indent=2))
    print("confusion_matrix:")
    print(format_confusion_matrix(m["confusion_matrix"], CLASS_NAMES))
    print(f"\nnum_misclassified: {report['num_misclassified']}")
    for item in report["misclassified_samples"]:
        print(" ", json.dumps(item))
    if report["warnings"]:
        print("\nWARNINGS:")
        for w in report["warnings"]:
            print(" -", w)


if __name__ == "__main__":
    main()
