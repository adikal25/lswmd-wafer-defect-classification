"""Resize helpers that keep categorical die values in {0, 1, 2}."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def center_on_canvas(wafer: NDArray, side: int) -> NDArray:
    """Pad a wafer with background (0) onto a square canvas of length ``side``."""
    wafer = np.asarray(wafer)
    canvas = np.zeros((side, side), dtype=wafer.dtype)
    height, width = wafer.shape
    y0 = (side - height) // 2
    x0 = (side - width) // 2
    canvas[y0 : y0 + height, x0 : x0 + width] = wafer
    return canvas


def resize_nearest(wafer: NDArray, size: int) -> NDArray:
    """Nearest-neighbor resize so every output pixel stays in the original set."""
    wafer = np.asarray(wafer)
    height, width = wafer.shape
    rows = np.linspace(0, height - 1, size).round().astype(int)
    cols = np.linspace(0, width - 1, size).round().astype(int)
    return wafer[rows][:, cols]
