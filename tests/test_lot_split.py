"""The lot-aware split never puts one lot in two partitions.

Runs the real cache builder on a small fake pickle, so it needs neither the
2 GB LSWMD.pkl nor an existing split cache.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wafermap import data
from wafermap.data import CLASSES, SIZE, SPLIT_NAMES

N_LOTS = 40


def _fake_lswmd(path: Path) -> pd.DataFrame:
    """Each lot holds one wafer per class plus one unlabeled wafer, like LSWMD's layout."""
    rng = np.random.default_rng(0)
    rows = []
    for lot in range(N_LOTS):
        for label in [*CLASSES, None]:
            shape = tuple(rng.integers(20, 60, size=2))
            rows.append({
                "waferMap": rng.integers(0, 3, size=shape).astype(np.uint8),
                "lotName": f"lot{lot}",
                "failureType": np.array([[label]]) if label else np.zeros((0, 0)),
            })
    frame = pd.DataFrame(rows)
    frame.to_pickle(path)
    return frame


@pytest.fixture
def built_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "LSWMD.pkl"
    cache = tmp_path / "cache" / "splits.npz"
    frame = _fake_lswmd(source)

    captured = {}
    original_check = data._check_lot_separation

    def capture(indices_by_split, lots, targets):
        captured.update(indices=indices_by_split, lots=lots)
        original_check(indices_by_split, lots, targets)

    monkeypatch.setattr(data, "_check_lot_separation", capture)
    data._build_cache(source, cache)
    return frame, cache, captured


def test_no_lot_appears_in_two_splits(built_split) -> None:
    _, _, captured = built_split
    lots_by_split = {
        name: set(captured["lots"][indices]) for name, indices in captured["indices"].items()
    }

    assert set(lots_by_split) == set(SPLIT_NAMES)
    for i, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[i + 1 :]:
            assert not lots_by_split[first] & lots_by_split[second], (first, second)
    assert set.union(*lots_by_split.values()) == {f"lot{n}" for n in range(N_LOTS)}


def test_every_labeled_wafer_lands_in_exactly_one_split(built_split) -> None:
    frame, cache, captured = built_split
    all_indices = np.concatenate(list(captured["indices"].values()))
    n_labeled = N_LOTS * len(CLASSES)

    assert len(all_indices) == n_labeled
    assert len(np.unique(all_indices)) == n_labeled

    splits = data.load_splits(cache)
    assert sum(len(split) for split in splits.values()) == n_labeled
    for split in splits.values():
        assert split.maps.shape[1:] == (SIZE, SIZE)
        assert set(np.bincount(split.targets, minlength=len(CLASSES)).nonzero()[0]) == set(
            range(len(CLASSES))
        )


def test_overlapping_lots_are_rejected() -> None:
    # Every split has all classes, so only the shared lot "a" can trip the check.
    n = len(CLASSES)
    lots = np.array(["a"] * n + ["a"] * n + ["c"] * n)
    targets = np.tile(np.arange(n), 3)
    indices = {name: np.arange(i * n, (i + 1) * n) for i, name in enumerate(SPLIT_NAMES)}

    with pytest.raises(ValueError, match="Lot overlap"):
        data._check_lot_separation(indices, lots, targets)
