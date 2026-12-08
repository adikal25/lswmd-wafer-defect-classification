"""Plot how many wafers each defect class has, to show the class imbalance.

Counts come from the lot-aware split cache (data/cache/splits_64.npz, all three
splits summed) when it exists. Without it, the script falls back to
data/samples_64.npz, the app's gallery subset, which is balanced by design
(8 wafers per class), so that chart will look flat.

Usage:
    PYTHONPATH=src python scripts/plot_class_balance.py
    PYTHONPATH=src python scripts/plot_class_balance.py --source samples --out figures/x.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from wafermap.data import CLASSES, DEFAULT_CACHE, PROJECT_ROOT, SPLIT_NAMES  # noqa: E402

SAMPLES = PROJECT_ROOT / "data" / "samples_64.npz"
DEFAULT_OUT = PROJECT_ROOT / "figures" / "class_balance.png"

BAR = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"


def cache_counts(cache: Path) -> NDArray[np.int64]:
    """Sum class counts over the train, validation, and test splits."""
    with np.load(cache) as stored:
        targets = np.concatenate([stored[f"{name}_targets"] for name in SPLIT_NAMES])
    return np.bincount(targets, minlength=len(CLASSES))


def sample_counts(samples: Path) -> NDArray[np.int64]:
    with np.load(samples) as stored:
        return np.bincount(stored["targets"], minlength=len(CLASSES))


def load_counts(source: str) -> tuple[NDArray[np.int64], str]:
    if source in ("auto", "cache") and DEFAULT_CACHE.is_file():
        return cache_counts(DEFAULT_CACHE), "labeled wafers, all splits"
    if source == "cache":
        raise FileNotFoundError(
            f"No split cache at {DEFAULT_CACHE}. Build it with wafermap.data.load_splits()."
        )
    print(f"No split cache at {DEFAULT_CACHE}; using the balanced gallery in {SAMPLES.name}.")
    return sample_counts(SAMPLES), "app gallery subset (balanced by design)"


def plot(counts: NDArray[np.int64], subtitle: str, out: Path) -> None:
    order = np.argsort(counts)  # smallest at the bottom, largest on top
    names = np.array(CLASSES)[order]
    values = counts[order]
    total = counts.sum()
    # A ~1000x spread between "none" and the rarest class hides rare bars on a linear axis.
    log_scale = values.max() / max(values.min(), 1) > 50

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.barh(names, values, height=0.6, color=BAR, edgecolor="white", linewidth=2)

    for y, value in enumerate(values):
        ax.text(
            value * (1.08 if log_scale else 1) + (0 if log_scale else values.max() * 0.01),
            y, f"{value:,}  ({value / total:.1%})",
            va="center", ha="left", fontsize=8.5, color=TEXT,
        )

    if log_scale:
        ax.set_xscale("log")
        ax.set_xlim(max(values.min(), 1) / 2, values.max() * 12)
        ax.set_xlabel("Wafers (log scale)", color=MUTED, fontsize=9)
    else:
        ax.set_xlim(0, values.max() * 1.3)
        ax.set_xlabel("Wafers", color=MUTED, fontsize=9)

    ax.set_title(
        f"Wafers per defect class\n{subtitle}, n = {total:,}",
        loc="left", fontsize=11, color=TEXT,
    )
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.tick_params(axis="y", colors=TEXT)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", choices=("auto", "cache", "samples"), default="auto")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    counts, subtitle = load_counts(args.source)
    plot(counts, subtitle, args.out)
    for name, count in zip(CLASSES, counts):
        print(f"{name:>10}: {count:,}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
