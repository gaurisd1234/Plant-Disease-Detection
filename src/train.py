"""CLI script to train and validate a Plant Disease Detection model (never touches test)."""

import argparse
import json

import torch
import torch.nn as nn

from src.config import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    IMAGE_SIZE,
    REPORTS_DIR,
    SEED,
)
from src.dataset import create_dataloaders
from src.metrics import format_confusion_matrix
from src.models.custom_cnn import PlantDiseaseCNN, count_trainable_parameters
from src.models.transfer_resnet import build_resnet18
from src.seed import set_seed
from src.trainer import fit


def build_model(
    model_name: str,
    num_classes: int = len(CLASS_NAMES),
    dropout: float = 0.3,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_last_block: bool = True,
) -> nn.Module:
    """Instantiate a supported model architecture by name."""
    if model_name == "custom_cnn":
        return PlantDiseaseCNN(num_classes=num_classes, dropout=dropout)
    if model_name == "resnet18":
        return build_resnet18(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            unfreeze_last_block=unfreeze_last_block,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Plant Disease Detection model on train/val splits.")
    parser.add_argument("--model", type=str, default="custom_cnn", choices=["custom_cnn", "resnet18"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-all", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Explicitly exclude test split during training & model selection
    loaders, class_weights = create_dataloaders(
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
        augment_train=True,
        include_test=False,
    )

    model = build_model(
        args.model,
        num_classes=len(CLASS_NAMES),
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
        freeze_backbone=not args.unfreeze_all,
        unfreeze_last_block=True,
    ).to(device)
    trainable_params = count_trainable_parameters(model)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    trainable_param_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_param_list, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    checkpoint_path = CHECKPOINTS_DIR / f"{args.model}_best.pt"
    history_path = REPORTS_DIR / f"{args.model}_history.json"

    metadata = {
        "model": args.model,
        "trainable_params": trainable_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "seed": args.seed,
        "device": str(device),
    }
    print(f"Training config: {json.dumps(metadata)}")

    summary = fit(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=args.epochs,
        checkpoint_path=checkpoint_path,
        history_path=history_path,
        patience=args.patience,
        class_names=CLASS_NAMES,
        metadata=metadata,
    )

    best = summary["best_val_metrics"]
    print("\n=== BEST VALIDATION SUMMARY ===")
    print(f"best_epoch: {summary['best_epoch']}")
    print(f"val_loss: {best['loss']}")
    print(f"val_accuracy: {best['accuracy']}")
    print(f"val_macro_f1: {best['macro_f1']}")
    print("per_class:")
    print(json.dumps(best["per_class"], indent=2))
    print("confusion_matrix:")
    print(format_confusion_matrix(best["confusion_matrix"], CLASS_NAMES))
    if summary["anomalies"]:
        print("anomalies:")
        for flag in summary["anomalies"]:
            print(" -", flag)


if __name__ == "__main__":
    main()
