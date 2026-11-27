"""Single-image inference helper and CLI for Plant Disease Detection."""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
from PIL import Image

from src.config import CLASS_NAMES, IMAGE_SIZE
from src.dataset import build_transforms
from src.train import build_model
from src.trainer import load_checkpoint


def predict_image(
    image_path: Path,
    model_name: str,
    checkpoint_path: Path,
    image_size: int = IMAGE_SIZE,
    class_names: Sequence[str] = CLASS_NAMES,
    device: Optional[torch.device] = None,
) -> Dict:
    """Load a checkpoint and predict disease class and probabilities for one image."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=False,
    ).to(device)
    load_checkpoint(Path(checkpoint_path), model, device=device)
    model.eval()

    transform = build_transforms(image_size=image_size, augment=False)
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        tensor = transform(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "image_path": str(image_path),
        "predicted_label": pred_idx,
        "predicted_class": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {name: float(p) for name, p in zip(class_names, probs)},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict plant leaf disease for a single image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=str, required=True, choices=["custom_cnn", "resnet18"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_image(
        image_path=args.image,
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        image_size=args.image_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
