"""Grad-CAM visual explanations and correct/wrong test prediction grid."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.plantdx.data import IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    """Hook-based Grad-CAM for any PyTorch CNN target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor = torch.empty(0)
        self.gradients: torch.Tensor = torch.empty(0)
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Compute normalized [0, 1] Grad-CAM heatmap matching input spatial size."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)
        score = logits[0, class_idx]
        score.backward()

        # Global-average-pool gradients over spatial dimensions -> channel weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to uint8-ready float [0, 1] (H, W, 3)."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(3, 1, 1)
    img = (tensor * std + mean).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).cpu().numpy()


def compute_center_vs_border_cam_ratio(cam: np.ndarray, border_frac: float = 0.15) -> float:
    """Heuristic ratio of mean CAM energy in central leaf region vs outer image border."""
    h, w = cam.shape
    bh, bw = max(1, int(h * border_frac)), max(1, int(w * border_frac))
    border_mask = np.ones_like(cam, dtype=bool)
    border_mask[bh : h - bh, bw : w - bw] = False
    center_mean = float(cam[~border_mask].mean())
    border_mean = float(cam[border_mask].mean())
    return center_mean / max(border_mean, 1e-6)


def save_gradcam_grid(
    model: nn.Module,
    target_layer: nn.Module,
    samples: Sequence[Tuple[str, int, int, float]],
    root_dir: Path,
    transform,
    class_names: Sequence[str],
    device: torch.device,
    out_path: Path,
    title: str = "Grad-CAM: 8 Correct (top) and 8 Wrong (bottom) Test Predictions",
) -> List[Dict]:
    """Render a 4x4 grid of 8 correct and 8 wrong predictions overlaid with Grad-CAM heatmaps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gradcam = GradCAM(model, target_layer)
    rows_meta: List[Dict] = []

    fig, axes = plt.subplots(4, 4, figsize=(15, 15))
    axes_flat = axes.flatten()

    try:
        for ax_idx, (filepath, true_idx, pred_idx, conf) in enumerate(samples[:16]):
            img_path = Path(filepath)
            if not img_path.is_absolute():
                img_path = root_dir / img_path
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                tensor = transform(rgb).unsqueeze(0).to(device)

            cam = gradcam.generate(tensor, class_idx=pred_idx)
            vis_img = denormalize_image(tensor.squeeze(0))
            cb_ratio = compute_center_vs_border_cam_ratio(cam)

            ax = axes_flat[ax_idx]
            ax.imshow(vis_img)
            ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            status = "CORRECT" if true_idx == pred_idx else "WRONG"
            color = "green" if true_idx == pred_idx else "red"
            t_short = class_names[true_idx].replace("___", ": ").replace("_", " ")
            p_short = class_names[pred_idx].replace("___", ": ").replace("_", " ")
            ax.set_title(
                f"{status} ({conf:.3f})\nT: {t_short[:26]}\nP: {p_short[:26]}",
                fontsize=7.5,
                color=color,
            )
            ax.axis("off")

            rows_meta.append(
                {
                    "filepath": str(filepath),
                    "true_class": class_names[true_idx],
                    "predicted_class": class_names[pred_idx],
                    "confidence": float(conf),
                    "correct": bool(true_idx == pred_idx),
                    "center_vs_border_cam_ratio": cb_ratio,
                }
            )
    finally:
        gradcam.remove_hooks()

    for ax in axes_flat[len(samples) :]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return rows_meta
