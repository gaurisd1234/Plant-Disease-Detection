"""Inference and Grad-CAM overlay helpers shared by the Streamlit app and tests."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from src.plantdx.data import build_stage2_transforms
from src.plantdx.explain import GradCAM, denormalize_image
from src.plantdx.models import build_resnet18_transfer


def load_class_names(
    classes_json: Path = Path("configs/classes.json"),
    splits_csv: Path = Path("results/splits.csv"),
) -> List[str]:
    """Load ordered class names from configs/classes.json or fallback to results/splits.csv."""
    if Path(classes_json).exists():
        return json.loads(Path(classes_json).read_text(encoding="utf-8"))
    if Path(splits_csv).exists():
        df = pd.read_csv(splits_csv)
        return (
            df[["label", "class_name"]]
            .drop_duplicates()
            .sort_values("label")["class_name"]
            .tolist()
        )
    raise FileNotFoundError(f"Neither {classes_json} nor {splits_csv} found.")


def load_inference_model(
    checkpoint_path: Path,
    num_classes: int = 38,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Instantiate ResNet18 and load saved checkpoint weights for evaluation."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_resnet18_transfer(num_classes=num_classes, pretrained=False).to(device)
    payload = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


def blend_gradcam_overlay(vis_img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend [0, 1] RGB image and [0, 1] Grad-CAM heatmap into a uint8 RGB overlay."""
    cam_u8 = np.uint8(np.clip(cam, 0.0, 1.0) * 255)
    heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blended = (1.0 - alpha) * vis_img.astype(np.float32) + alpha * heatmap_rgb
    return np.uint8(np.clip(blended, 0.0, 1.0) * 255)


def predict_with_gradcam(
    image_pil: Image.Image,
    model: nn.Module,
    class_names: Sequence[str],
    device: torch.device,
    image_size: int = 224,
    top_k: int = 3,
    low_conf_threshold: float = 0.70,
) -> Dict:
    """Predict top-k probabilities and generate a Grad-CAM overlay for one uploaded image."""
    tf = build_stage2_transforms(image_size=image_size, is_train=False)
    rgb = image_pil.convert("RGB")
    tensor = tf(rgb).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    k = min(top_k, len(class_names))
    top_indices = np.argsort(probs)[::-1][:k]
    top_predictions: List[Tuple[str, float]] = [
        (str(class_names[int(idx)]), float(probs[int(idx)])) for idx in top_indices
    ]

    pred_idx = int(top_indices[0])
    top_conf = float(probs[pred_idx])

    cam_extractor = GradCAM(model, model.layer4[-1])
    try:
        cam = cam_extractor.generate(tensor, class_idx=pred_idx)
    finally:
        cam_extractor.remove_hooks()

    vis_img = denormalize_image(tensor.squeeze(0))
    overlay_rgb = blend_gradcam_overlay(vis_img, cam, alpha=0.45)

    return {
        "predicted_index": pred_idx,
        "predicted_class": str(class_names[pred_idx]),
        "confidence": top_conf,
        "low_confidence": bool(top_conf < low_conf_threshold),
        "top_k": top_predictions,
        "overlay_rgb": overlay_rgb,
        "resized_rgb": np.uint8(np.clip(vis_img, 0.0, 1.0) * 255),
    }
