"""Tests for Stage 4: Streamlit inference helper, Grad-CAM overlay, and low-confidence flag."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.plantdx.inference import load_class_names, load_inference_model, predict_with_gradcam
from src.plantdx.models import build_resnet18_transfer


def test_load_class_names_has_38_classes() -> None:
    classes = load_class_names(
        classes_json=Path(__file__).resolve().parent.parent / "configs" / "classes.json"
    )
    assert len(classes) == 38
    assert "Apple___Apple_scab" in classes
    assert "Tomato___healthy" in classes


def test_predict_with_gradcam_and_low_confidence_flag(tmp_path: Path) -> None:
    class_names = ["ClassA", "ClassB", "ClassC", "ClassD"]
    model = build_resnet18_transfer(num_classes=len(class_names), pretrained=False)
    ckpt_path = tmp_path / "test_model.pt"
    torch.save({"epoch": 1, "model_state_dict": model.state_dict()}, ckpt_path)

    loaded = load_inference_model(ckpt_path, num_classes=len(class_names), device=torch.device("cpu"))
    img = Image.fromarray(np.full((128, 128, 3), 120, dtype=np.uint8))

    # With threshold=1.01, any valid softmax probability (<1.01) must trigger low_confidence=True
    res_low = predict_with_gradcam(
        image_pil=img,
        model=loaded,
        class_names=class_names,
        device=torch.device("cpu"),
        image_size=128,
        top_k=3,
        low_conf_threshold=1.01,
    )
    assert res_low["low_confidence"] is True
    assert len(res_low["top_k"]) == 3
    assert res_low["predicted_class"] in class_names
    assert res_low["overlay_rgb"].shape == (128, 128, 3)
    assert res_low["overlay_rgb"].dtype == np.uint8

    # With threshold=0.0, low_confidence must be False
    res_high = predict_with_gradcam(
        image_pil=img,
        model=loaded,
        class_names=class_names,
        device=torch.device("cpu"),
        image_size=128,
        top_k=3,
        low_conf_threshold=0.0,
    )
    assert res_high["low_confidence"] is False
