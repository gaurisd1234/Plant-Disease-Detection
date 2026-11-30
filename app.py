"""Streamlit web app for Plant Disease Detection with Top-3 predictions & Grad-CAM."""

import os
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.plantdx.inference import (
    load_class_names,
    load_inference_model,
    predict_with_gradcam,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = Path(
    os.environ.get(
        "PLANTDX_CHECKPOINT",
        str(PROJECT_ROOT / "checkpoints" / "resnet18_class_balanced_ce_seed42.pt"),
    )
)
CLASSES_JSON = PROJECT_ROOT / "configs" / "classes.json"
SPLITS_CSV = PROJECT_ROOT / "results" / "splits.csv"


@st.cache_resource
def get_model_and_classes(ckpt_path: str):
    class_names = load_class_names(classes_json=CLASSES_JSON, splits_csv=SPLITS_CSV)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_inference_model(Path(ckpt_path), num_classes=len(class_names), device=device)
    return model, class_names, device


def format_label(raw_name: str) -> str:
    return raw_name.replace("___", " — ").replace("_", " ")


def main() -> None:
    st.set_page_config(page_title="PlantDx — Leaf Disease Detector", layout="wide")
    st.title("PlantDx: Plant Leaf Disease Detection")
    st.caption(
        "ResNet18 fine-tuned on PlantVillage (38 classes). "
        "Note: trained on lab-style images; cluttered outdoor backgrounds can degrade accuracy."
    )

    with st.sidebar:
        st.header("Settings")
        low_conf_threshold = st.slider(
            "Low-confidence warning threshold",
            min_value=0.30,
            max_value=0.95,
            value=0.70,
            step=0.05,
        )
        ckpt_input = st.text_input("Checkpoint path", value=str(DEFAULT_CKPT))

    ckpt_path = Path(ckpt_input)
    if not ckpt_path.exists():
        st.error(
            f"Checkpoint not found at `{ckpt_path}`. "
            "Regenerate it by running `python scripts/run_stage2.py` or mount `/app/checkpoints`."
        )
        st.stop()

    model, class_names, device = get_model_and_classes(str(ckpt_path))

    uploaded = st.file_uploader("Upload a plant leaf image (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload a leaf photo to view top-3 predictions and a Grad-CAM heatmap overlay.")
        return

    image_pil = Image.open(uploaded)
    result = predict_with_gradcam(
        image_pil=image_pil,
        model=model,
        class_names=class_names,
        device=device,
        image_size=224,
        top_k=3,
        low_conf_threshold=low_conf_threshold,
    )

    st.subheader(f"Prediction: {format_label(result['predicted_class'])}")
    st.metric("Top-1 Confidence", f"{result['confidence']:.4f}")

    if result["low_confidence"]:
        st.warning(
            f"Low prediction confidence ({result['confidence']:.4f} < {low_conf_threshold:.2f}). "
            "Treat this result cautiously—especially if the leaf is outside the 38 PlantVillage "
            "classes or photographed against a cluttered field background."
        )

    col1, col2 = st.columns(2)
    with col1:
        st.image(result["resized_rgb"], caption="Resized Input (224x224)", use_container_width=True)
    with col2:
        st.image(result["overlay_rgb"], caption="Grad-CAM Overlay (layer4)", use_container_width=True)

    st.subheader("Top-3 Probabilities")
    top_df = pd.DataFrame(
        [
            {"Disease Class": format_label(name), "Probability": prob}
            for name, prob in result["top_k"]
        ]
    )
    st.dataframe(top_df, use_container_width=True, hide_index=True)
    st.bar_chart(top_df.set_index("Disease Class")["Probability"])


if __name__ == "__main__":
    main()
