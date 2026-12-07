"""ExplainedModel must match the autograd HiResCAM in wafermap.gradcam."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from wafermap.data import CLASSES, SIZE
from wafermap.explain import ExplainedModel
from wafermap.gradcam import grad_cam
from wafermap.models import build_model, gradcam_layer


@pytest.mark.parametrize("architecture", ["cnn", "resnet18"])
def test_matches_autograd_cam_for_every_class(architecture: str) -> None:
    torch.manual_seed(0)
    model = build_model(architecture, len(CLASSES)).eval()
    maps = np.random.default_rng(0).integers(0, 3, size=(2, SIZE, SIZE)).astype(np.uint8)
    device = torch.device("cpu")

    with torch.no_grad():
        logits, cams = ExplainedModel(model, architecture)(torch.from_numpy(maps).float())

    for class_id in range(len(CLASSES)):
        expected_logits, expected_cams = grad_cam(
            model, gradcam_layer(model, architecture), maps, device,
            class_ids=np.full(len(maps), class_id),
        )
        np.testing.assert_allclose(logits.numpy(), expected_logits, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(cams[:, class_id].numpy(), expected_cams, atol=1e-4)
