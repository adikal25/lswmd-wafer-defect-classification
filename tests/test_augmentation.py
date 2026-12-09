"""Square symmetries and class resampling for training wafers."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import TensorDataset

from wafermap.augmentation import (
    RandomSymmetryDataset, ResampledWaferDataset, transform_wafer,
)


def _asymmetric_wafer() -> torch.Tensor:
    # Distinct values everywhere, so all eight symmetries differ.
    return torch.arange(16, dtype=torch.uint8).reshape(4, 4)


def test_code_zero_returns_original() -> None:
    wafer = _asymmetric_wafer()

    assert torch.equal(transform_wafer(wafer, 0), wafer)


def test_eight_codes_are_the_eight_rotations_and_flips() -> None:
    wafer = _asymmetric_wafer().numpy()
    dihedral = {
        np.rot90(image, turns).tobytes()
        for image in (wafer, np.fliplr(wafer))
        for turns in range(4)
    }
    produced = {
        transform_wafer(torch.from_numpy(wafer), code).numpy().tobytes() for code in range(8)
    }

    assert len(dihedral) == 8
    assert produced == dihedral


def test_resampling_caps_none_and_tops_up_rare_classes() -> None:
    # Class 0 ("none") is large; class 1 is too rare to reach the target even
    # with eight copies; class 2 can reach it; class 3 already exceeds it.
    counts = {0: 6_000, 1: 50, 2: 300, 3: 2_000}
    labels = np.concatenate([np.full(n, label) for label, n in counts.items()])
    maps = torch.zeros(len(labels), 4, 4, dtype=torch.uint8)
    training = TensorDataset(maps, torch.from_numpy(labels))

    dataset = ResampledWaferDataset(training, majority_cap=5_000, rare_target=1_000, seed=0)
    resampled = labels[dataset.source_indices]

    assert np.sum(resampled == 0) == 5_000
    assert np.sum(resampled == 1) == 8 * 50
    assert np.sum(resampled == 2) == 1_000
    assert np.sum(resampled == 3) == 2_000

    copies = np.bincount(dataset.source_indices, minlength=len(labels))
    assert copies.max() <= 8
    # Each copy of a wafer uses a different transform code.
    pairs = set(zip(dataset.source_indices.tolist(), dataset.transforms.tolist()))
    assert len(pairs) == len(dataset)


def test_random_symmetry_keeps_labels_and_die_values_and_uses_all_codes() -> None:
    wafer = _asymmetric_wafer() % 3  # die values 0, 1, 2 only
    dataset = RandomSymmetryDataset(
        TensorDataset(wafer.unsqueeze(0), torch.tensor([5])), seed=0
    )
    views = set()
    for _ in range(200):
        view, label = dataset[0]
        assert int(label) == 5
        assert set(view.unique().tolist()) <= {0, 1, 2}
        assert sorted(view.flatten().tolist()) == sorted(wafer.flatten().tolist())
        views.add(view.numpy().tobytes())

    expected = {transform_wafer(wafer, code).numpy().tobytes() for code in range(8)}
    assert views == expected
