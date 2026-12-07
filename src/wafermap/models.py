"""Model builders shared by training, evaluation, and the app."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torchvision.models import resnet18

Architecture = Literal["cnn", "resnet18"]


def build_model(architecture: Architecture, num_classes: int) -> nn.Module:
    """Build the architecture used by the matching notebook (02/03 or 04/05)."""
    if architecture == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, num_classes),
        )
    if architecture == "resnet18":
        model = resnet18(weights=None, num_classes=num_classes)
        # Stride-one 3x3 stem without max pooling preserves 64x64 detail.
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        model.maxpool = nn.Identity()
        return model
    raise ValueError(f"Unknown architecture: {architecture}")


def gradcam_layer(model: nn.Module, architecture: Architecture) -> nn.Module:
    """Return the last spatial feature layer, the usual Grad-CAM target."""
    if architecture == "cnn":
        return model[7]  # ReLU after the third convolution, 16x16 maps.
    if architecture == "resnet18":
        return model.layer4  # 8x8 maps.
    raise ValueError(f"Unknown architecture: {architecture}")


def encode_maps(maps: torch.Tensor, device: torch.device) -> torch.Tensor:
    """One-hot encode (N, H, W) grids into background, pass, and fail channels."""
    die_values = torch.arange(3, device=device).view(1, 3, 1, 1)
    return (maps.to(device).unsqueeze(1) == die_values).float()


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
