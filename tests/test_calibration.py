"""Softmax, temperature scaling, and expected calibration error."""

from __future__ import annotations

import numpy as np

from wafermap.calibration import expected_calibration_error, fit_temperature, softmax


def test_softmax_rows_sum_to_one() -> None:
    logits = np.random.default_rng(0).normal(scale=20.0, size=(50, 9))
    for temperature in (0.5, 1.0, 3.0):
        np.testing.assert_allclose(softmax(logits, temperature).sum(axis=1), 1.0)


def test_overconfident_logits_get_temperature_above_one() -> None:
    # Every prediction is near-certain, but only 70% are right.
    rng = np.random.default_rng(0)
    targets = rng.integers(0, 3, size=300)
    predicted = np.where(rng.random(300) < 0.7, targets, (targets + 1) % 3)
    logits = 10.0 * np.eye(3)[predicted]

    assert fit_temperature(logits, targets) > 1.0


def test_ece_is_zero_for_perfect_predictions() -> None:
    targets = np.arange(9).repeat(5)
    probabilities = np.eye(9)[targets]

    assert expected_calibration_error(probabilities, targets) == 0.0
