"""Confidence thresholds for auto-labeling wafers."""

from __future__ import annotations

import numpy as np

from wafermap.calibration import coverage_curve, triage_threshold


def _toy() -> tuple[np.ndarray, np.ndarray]:
    # Confidences fall from 0.95 to 0.55; every fourth wafer is predicted wrong.
    confidence = np.linspace(0.95, 0.55, 20)
    probabilities = np.column_stack([confidence, 1.0 - confidence])
    targets = np.zeros(20, dtype=int)
    targets[[3, 7, 11, 15, 19]] = 1
    return probabilities, targets


def test_threshold_keeps_auto_label_error_within_target() -> None:
    probabilities, targets = _toy()
    for target_error in (0.0, 0.1, 0.2):
        threshold = triage_threshold(probabilities, targets, target_error)
        accepted = probabilities.max(axis=1) >= threshold
        error = np.mean(probabilities[accepted].argmax(axis=1) != targets[accepted])

        assert accepted.any()
        assert error <= target_error


def test_coverage_never_decreases_as_threshold_drops() -> None:
    rng = np.random.default_rng(0)
    probabilities = rng.dirichlet(np.ones(9), size=200)
    targets = rng.integers(0, 9, size=200)
    curve = coverage_curve(probabilities, targets)

    assert np.all(np.diff(curve.thresholds) <= 0)
    assert np.all(np.diff(curve.coverage) >= 0)
