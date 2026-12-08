"""center_on_canvas and resize_nearest keep wafers centered and die values categorical."""

from __future__ import annotations

import numpy as np
import pytest

from wafermap.transforms import center_on_canvas, resize_nearest


def test_center_on_canvas_pads_to_square_and_centers() -> None:
    wafer = np.full((3, 5), 2, dtype=np.uint8)

    canvas = center_on_canvas(wafer, 7)

    assert canvas.shape == (7, 7)
    assert canvas.dtype == wafer.dtype
    rows, cols = np.nonzero(canvas)
    # Rows 2..4 and cols 1..5: equal padding on both sides of each axis.
    assert (rows.min(), rows.max()) == (2, 4)
    assert (cols.min(), cols.max()) == (1, 5)
    np.testing.assert_array_equal(canvas[2:5, 1:6], wafer)
    assert canvas.sum() == wafer.sum()


def test_center_on_canvas_puts_odd_padding_after_the_wafer() -> None:
    wafer = np.ones((2, 2), dtype=np.uint8)

    canvas = center_on_canvas(wafer, 5)

    # 3 pixels of padding per axis: 1 before, 2 after.
    np.testing.assert_array_equal(canvas[1:3, 1:3], wafer)
    assert canvas.sum() == wafer.sum()


@pytest.mark.parametrize("shape", [(26, 26), (45, 52), (300, 202), (10, 64), (64, 64)])
def test_resize_nearest_outputs_64x64_with_only_die_values(shape: tuple[int, int]) -> None:
    wafer = np.random.default_rng(0).integers(0, 3, size=shape).astype(np.uint8)
    square = center_on_canvas(wafer, max(shape))

    resized = resize_nearest(square, 64)

    assert resized.shape == (64, 64)
    assert set(np.unique(resized)) <= {0, 1, 2}


def test_resize_nearest_never_blends_neighbors() -> None:
    # Alternating 1/2 columns: any interpolation would produce 1.5 or similar.
    wafer = np.tile(np.array([1, 2], dtype=np.uint8), (37, 19))

    resized = resize_nearest(wafer, 64)

    assert resized.dtype == wafer.dtype
    assert set(np.unique(resized)) == {1, 2}


def test_resize_nearest_keeps_corner_pixels() -> None:
    wafer = np.zeros((40, 40), dtype=np.uint8)
    wafer[0, 0], wafer[0, -1], wafer[-1, 0], wafer[-1, -1] = 1, 2, 2, 1

    resized = resize_nearest(wafer, 64)

    assert (resized[0, 0], resized[0, -1], resized[-1, 0], resized[-1, -1]) == (1, 2, 2, 1)
