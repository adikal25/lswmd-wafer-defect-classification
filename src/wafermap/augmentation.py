"""Training-only rotations and reflections for categorical wafer maps."""

from collections.abc import Collection

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset


class AugmentedWaferDataset(Dataset):
    """Append one seeded, non-identity transform per selected training wafer."""

    def __init__(
        self, training: TensorDataset, class_ids: Collection[int], *, seed: int
    ) -> None:
        maps, targets = training.tensors
        if maps.ndim != 3 or maps.shape[1] != maps.shape[2]:
            raise ValueError("Expected square wafer maps with shape (N, H, W).")

        self.training = training
        self.source_indices = np.flatnonzero(np.isin(targets.numpy(), list(class_ids)))
        rng = np.random.default_rng(seed)
        # Codes 1–3 are rotations. Codes 4–7 include a reflection.
        self.transforms = rng.integers(1, 8, size=len(self.source_indices))

    def __len__(self) -> int:
        return len(self.training) + len(self.source_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < len(self.training):
            return self.training[index]

        offset = index - len(self.training)
        wafer, target = self.training[int(self.source_indices[offset])]
        transform = int(self.transforms[offset])
        return transform_wafer(wafer, transform), target


class ResampledWaferDataset(Dataset):
    """Cap large classes and append distinct transform codes for rare classes."""

    def __init__(
        self, training: TensorDataset, *, majority_cap: int, rare_target: int, seed: int
    ) -> None:
        maps, targets = training.tensors
        if maps.ndim != 3 or maps.shape[1] != maps.shape[2]:
            raise ValueError("Expected square wafer maps with shape (N, H, W).")
        if not 1 <= rare_target <= majority_cap:
            raise ValueError("Require 1 <= rare_target <= majority_cap.")

        rng = np.random.default_rng(seed)
        labels = targets.numpy()
        sources = []
        transforms = []
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            if len(indices) > majority_cap:
                indices = rng.choice(indices, size=majority_cap, replace=False)
            sources.append(indices)
            transforms.append(np.zeros(len(indices), dtype=np.uint8))

            extra = min(rare_target - len(indices), 7 * len(indices))
            if extra > 0:
                # Visit each source once per round, using a new transform code.
                order = rng.permutation(indices)
                codes = rng.permuted(np.tile(np.arange(1, 8), (len(indices), 1)), axis=1)
                sources.append(np.tile(order, 7)[:extra])
                transforms.append(codes.T.ravel()[:extra])

        self.training = training
        self.source_indices = np.concatenate(sources)
        self.transforms = np.concatenate(transforms)

    def __len__(self) -> int:
        return len(self.source_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        wafer, target = self.training[int(self.source_indices[index])]
        transform = int(self.transforms[index])
        return transform_wafer(wafer, transform), target


class RandomSymmetryDataset(Dataset):
    """Apply a fresh random square symmetry (codes 0-7) every time a wafer is read.

    Wraps any training dataset, so each epoch sees every wafer in a new
    orientation. Wafer defect labels do not change under rotation or reflection.
    """

    def __init__(self, dataset: Dataset, *, seed: int) -> None:
        self.dataset = dataset
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        wafer, target = self.dataset[index]
        return transform_wafer(wafer, int(self.rng.integers(0, 8))), target


def transform_wafer(wafer: torch.Tensor, transform: int) -> torch.Tensor:
    """Apply a square symmetry, with code zero representing the original."""
    if transform >= 4:
        wafer = wafer.flip((1,))
    turns = transform % 4
    return torch.rot90(wafer, turns, dims=(0, 1)) if turns else wafer
