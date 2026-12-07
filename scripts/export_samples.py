"""Write the app's gallery wafers to a small file so hosted copies skip the split cache.

Usage:
    PYTHONPATH=src:. python scripts/export_samples.py
"""

from __future__ import annotations

import numpy as np

from app.server import SAMPLES, select_samples
from wafermap.data import load_splits


def main() -> None:
    samples = select_samples(load_splits()["test"])
    SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SAMPLES, ids=samples.ids, maps=samples.maps, targets=samples.targets)
    print(f"Wrote {len(samples.ids)} wafers to {SAMPLES} ({SAMPLES.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
