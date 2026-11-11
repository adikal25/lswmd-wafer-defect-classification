"""Label cleaning for the nested WM-811K / LSWMD pickle fields."""

from __future__ import annotations

import numpy as np


def unwrap_label(value: object) -> str:
    """Turn nested labels like ``[['Edge-Ring']]`` or ``[]`` into a plain string."""
    arr = np.asarray(value, dtype=object).ravel()
    if arr.size == 0:
        return "unlabeled"
    return str(arr[0])
