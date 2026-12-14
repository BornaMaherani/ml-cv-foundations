"""Native PyTorch implementation of Grad-CAM (Selvaraju et al., 2017)."""

from __future__ import annotations

import os
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Gradient-weighted Class Activation Mapping using PyTorch hooks.

    Args:
        model: Trained classification network.
        target_layer: Convolutional layer whose activations and gradients are used.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(
        self, module: nn.Module, inputs: tuple, output: torch.Tensor
    ) -> None:
        self.activations = output.detach()

    def _save_gradient(
        self, module: nn.Module, grad_input: tuple, grad_output: tuple
    ) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        """Detach registered forward/backward hooks to prevent memory leaks."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __call__(
        self, x: torch.Tensor, class_idx: Optional[int] = None
    ) -> tuple[np.ndarray, int]:
        """Compute normalized Grad-CAM heatmap in [0, 1] for a single (1, C, H, W) input.

        Returns:
            (heatmap, predicted_class_idx)
        """
        if x.ndim != 4 or x.shape[0] != 1:
            raise ValueError("GradCAM expects a single image batch of shape (1, C, H, W).")

        was_training = self.model.training
        self.model.eval()

        output = self.model(x)
        pred_idx = int(torch.argmax(output, dim=1).item())
        target_idx = pred_idx if class_idx is None else int(class_idx)

        self.model.zero_grad(set_to_none=True)
        score = output[0, target_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Hooks did not capture activations or gradients.")

        grads = self.gradients[0]  # (C, H', W')
        fmap = self.activations[0]  # (C, H', W')

        weights = grads.mean(dim=(1, 2), keepdim=True)  # Global average pooling
        cam = (weights * fmap).sum(dim=0)
        cam = F.relu(cam)

        cam = cam.unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(
            cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = cam_np - cam_np.min()
        max_val = float(cam_np.max())
        if max_val > 0.0:
            cam_np = cam_np / max_val

        if was_training:
            self.model.train()

        return cam_np.astype(np.float32), pred_idx


def save_gradcam_overlay(
    img_tensor: torch.Tensor,
    heatmap: np.ndarray,
    true_label: str,
    pred_label: str,
    mean: Sequence[float],
    std: Sequence[float],
    save_path: str,
) -> None:
    """Un-normalize an image tensor and save side-by-side original + Grad-CAM overlay."""
    img = img_tensor.detach().cpu().numpy().transpose((1, 2, 0))
    img = np.array(std) * img + np.array(mean)
    img = np.clip(img, 0.0, 1.0)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img)
    axes[0].set_title(f"True: {true_label} | Pred: {pred_label}")
    axes[0].axis("off")

    axes[1].imshow(img)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.5)
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
