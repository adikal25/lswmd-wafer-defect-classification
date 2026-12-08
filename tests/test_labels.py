"""unwrap_label flattens the nested failureType / trianTestLabel fields."""

from __future__ import annotations

import numpy as np
import pytest

from wafermap.labels import unwrap_label


@pytest.mark.parametrize(
    "value",
    [
        [["Edge-Ring"]],
        np.array([["Edge-Ring"]], dtype=object),
        ["Edge-Ring"],
        "Edge-Ring",
    ],
)
def test_nested_label_becomes_plain_string(value: object) -> None:
    assert unwrap_label(value) == "Edge-Ring"


@pytest.mark.parametrize("value", [[], [[]], np.array([], dtype=object), np.zeros((0, 0))])
def test_empty_label_becomes_unlabeled(value: object) -> None:
    assert unwrap_label(value) == "unlabeled"


def test_result_is_a_python_str() -> None:
    assert type(unwrap_label(np.array([["none"]]))) is str
