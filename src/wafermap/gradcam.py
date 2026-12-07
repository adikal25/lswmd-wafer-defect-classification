"""Grad-CAM heatmaps and a check of where they land on the wafer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from .models import encode_maps


def grad_cam(
    model: nn.Module,
    layer: nn.Module,
    maps: NDArray,
    device: torch.device,
    class_ids: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Return logits (N, C) and class-activation heatmaps (N, H, W) scaled to [0, 1].

    Uses the element-wise Grad-CAM variant (HiResCAM): gradients multiply
    activations per location before summing channels. For ResNet-18's global
    average pool this equals classic Grad-CAM. The CNN head weights each cell
    of a 4x4 grid separately, so averaging its gradients per channel cancels
    the spatial signal and classic Grad-CAM collapses to zero.

    Heatmaps explain ``class_ids`` when given, otherwise each predicted class.
    """
    activations: list[torch.Tensor] = []
    handle = layer.register_forward_hook(lambda _m, _i, output: activations.append(output))
    try:
        model.eval()
        inputs = encode_maps(torch.from_numpy(np.asarray(maps)), device)
        with torch.enable_grad():
            logits = model(inputs)
            features = activations[0]
            targets = (
                logits.argmax(dim=1) if class_ids is None
                else torch.as_tensor(class_ids, device=device)
            )
            score = logits.gather(1, targets.view(-1, 1)).sum()
            (gradients,) = torch.autograd.grad(score, features)
    finally:
        handle.remove()

    cam = F.relu((gradients * features).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze(1)
    peak = cam.flatten(1).amax(dim=1).clamp_min(1e-12).view(-1, 1, 1)
    return logits.detach().cpu().numpy(), (cam / peak).detach().cpu().numpy()


@dataclass(frozen=True)
class CamPlacement:
    """Share of heatmap mass on each die state, and lift over area share."""

    fail_mass: NDArray
    pass_mass: NDArray
    off_wafer_mass: NDArray
    fail_area: NDArray

    @property
    def fail_lift(self) -> NDArray:
        return self.fail_mass / np.clip(self.fail_area, 1e-12, None)


def cam_placement(maps: NDArray, cams: NDArray) -> CamPlacement:
    """Measure whether heatmaps concentrate on failing dies rather than the canvas.

    A lift above 1 means the heatmap puts more mass on fail dies than their
    share of the image. Mass off the wafer points at padding or edge artifacts.
    """
    mass = cams / np.clip(cams.sum(axis=(1, 2), keepdims=True), 1e-12, None)
    pixels = maps.shape[1] * maps.shape[2]
    return CamPlacement(
        fail_mass=(mass * (maps == 2)).sum(axis=(1, 2)),
        pass_mass=(mass * (maps == 1)).sum(axis=(1, 2)),
        off_wafer_mass=(mass * (maps == 0)).sum(axis=(1, 2)),
        fail_area=(maps == 2).sum(axis=(1, 2)) / pixels,
    )
