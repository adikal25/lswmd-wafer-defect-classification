"""Lot-aware WM-811K splits, preprocessed once and cached as 64x64 grids.

The split and preprocessing match notebooks 02-05 exactly, so checkpoints
trained from this cache are comparable with the notebook results.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold

from .labels import unwrap_label
from .transforms import center_on_canvas, resize_nearest

CLASSES: tuple[str, ...] = (
    "none", "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Scratch", "Random", "Near-full",
)
SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
SPLIT_SEED = 42
SIZE = 64

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PICKLE = PROJECT_ROOT / "data" / "WAFER" / "LSWMD.pkl"
DEFAULT_CACHE = PROJECT_ROOT / "data" / "cache" / f"splits_{SIZE}.npz"


@dataclass(frozen=True)
class Split:
    """Preprocessed wafer grids with values in {0, 1, 2} and integer labels."""

    maps: NDArray[np.uint8]
    targets: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.targets)


def preprocess(wafer: NDArray) -> NDArray[np.uint8]:
    """Pad a raw wafer map to a square, then nearest-neighbor resize to SIZE."""
    wafer = np.asarray(wafer)
    if wafer.ndim != 2:
        raise ValueError(f"Expected a 2D wafer map, got shape {wafer.shape}.")
    square = center_on_canvas(wafer, max(wafer.shape))
    return resize_nearest(square, SIZE).astype(np.uint8)


def pickle_path() -> Path:
    return Path(os.environ.get("LSWMD_PATH", str(DEFAULT_PICKLE))).expanduser()


def load_splits(cache: Path = DEFAULT_CACHE) -> dict[str, Split]:
    """Return train, validation, and test splits, building the cache if needed."""
    if not cache.is_file():
        _build_cache(pickle_path(), cache)
    with np.load(cache) as stored:
        return {
            name: Split(stored[f"{name}_maps"], stored[f"{name}_targets"])
            for name in SPLIT_NAMES
        }


def _build_cache(source: Path, cache: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Place LSWMD.pkl at {source} or set LSWMD_PATH.")

    raw = pd.read_pickle(source)
    labels = raw["failureType"].map(unwrap_label)
    labeled = labels.isin(CLASSES)
    wafers = raw.loc[labeled, ["waferMap", "lotName"]].reset_index(drop=True)
    targets = pd.Categorical(labels[labeled], categories=CLASSES).codes.astype(np.int64)
    del raw, labels, labeled

    if wafers["lotName"].isna().any():
        raise ValueError("Every labeled wafer must have a lotName for the grouped split.")

    lots = wafers["lotName"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    folds = [indices for _, indices in splitter.split(targets, targets, groups=lots)]
    indices_by_split = {
        "train": np.concatenate(folds[2:]),
        "validation": folds[1],
        "test": folds[0],
    }
    _check_lot_separation(indices_by_split, lots, targets)

    arrays: dict[str, NDArray] = {}
    for name, indices in indices_by_split.items():
        maps = np.empty((len(indices), SIZE, SIZE), dtype=np.uint8)
        for row, wafer in enumerate(wafers["waferMap"].iloc[indices]):
            maps[row] = preprocess(wafer)
        arrays[f"{name}_maps"] = maps
        arrays[f"{name}_targets"] = targets[indices]

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **arrays)


def _check_lot_separation(
    indices_by_split: dict[str, NDArray], lots: NDArray, targets: NDArray
) -> None:
    seen: set[str] = set()
    for name, indices in indices_by_split.items():
        split_lots = set(lots[indices])
        if seen & split_lots:
            raise ValueError(f"Lot overlap detected in {name}.")
        seen.update(split_lots)
        counts = np.bincount(targets[indices], minlength=len(CLASSES))
        if (counts == 0).any():
            missing = ", ".join(np.array(CLASSES)[counts == 0])
            raise ValueError(f"{name} is missing classes: {missing}.")
