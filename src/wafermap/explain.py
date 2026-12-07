"""Gradient-free HiResCAM for export: logits plus a heatmap for every class.

Both architectures end in a linear head after the Grad-CAM layer, so the
gradient of each logit with respect to those features is a constant set by the
head weights. HiResCAM (gradient x activation, summed over channels) therefore
reduces to a weighted sum of activations, which exports to ONNX and runs in
the browser without autograd. ``tests`` compare it with ``gradcam.grad_cam``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .data import SIZE
from .models import Architecture


class ExplainedModel(nn.Module):
    """Map a (N, H, W) grid of die values to logits (N, C) and heatmaps (N, C, H, W)."""

    def __init__(self, model: nn.Module, architecture: Architecture) -> None:
        super().__init__()
        self.architecture = architecture
        if architecture == "cnn":
            # Layers 0-7 end at the Grad-CAM ReLU (64 x 16 x 16); then a 4 x 4
            # average pool, flatten, and linear layer.
            self.features = model[:8]
            pool: nn.AdaptiveAvgPool2d = model[8]
            linear: nn.Linear = model[10]
            grid = pool.output_size
            weight = linear.weight.view(linear.out_features, -1, *grid)
            self.register_buffer("cam_weight", weight)
            self.bias = linear.bias
        elif architecture == "resnet18":
            self.features = nn.Sequential(
                model.conv1, model.bn1, model.relu, model.maxpool,
                model.layer1, model.layer2, model.layer3, model.layer4,
            )
            self.register_buffer("cam_weight", model.fc.weight)
            self.bias = model.fc.bias
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        die_values = torch.arange(3, device=grid.device, dtype=grid.dtype).view(1, 3, 1, 1)
        inputs = (grid.unsqueeze(1) == die_values).float()
        features = self.features(inputs)
        height, width = features.shape[-2:]
        if self.architecture == "cnn":
            # Each 4 x 4 pool cell averages (H / 4) x (W / 4) feature positions.
            cells = self.cam_weight.shape[-2:]
            rows, cols = height // cells[0], width // cells[1]
            weight = self.cam_weight.repeat_interleave(rows, dim=2).repeat_interleave(cols, dim=3)
            contributions = torch.einsum("nkhw,ckhw->nchw", features, weight) / (rows * cols)
        else:
            contributions = torch.einsum("nkhw,ck->nchw", features, self.cam_weight)
            contributions = contributions / (height * width)
        logits = contributions.sum(dim=(2, 3)) + self.bias

        cams = F.interpolate(
            F.relu(contributions), size=(SIZE, SIZE), mode="bilinear", align_corners=False
        )
        peak = cams.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)
        return logits, cams / peak
