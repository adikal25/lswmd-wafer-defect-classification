"""Defect screening at a false-alarm budget and headline metrics."""

from __future__ import annotations

import numpy as np
import pytest

from wafermap.data import CLASSES
from wafermap.evaluation import NONE_ID, detection_at_false_alarm, summary_metrics


def test_detection_respects_false_alarm_budget() -> None:
    rng = np.random.default_rng(0)
    targets = np.where(rng.random(2_000) < 0.8, NONE_ID, rng.integers(1, len(CLASSES), 2_000))
    probabilities = rng.dirichlet(np.ones(len(CLASSES)), size=2_000)

    # Scored on the split that set the threshold, false alarms stay within 2%,
    # give or take one wafer from quantile interpolation.
    result = detection_at_false_alarm(probabilities, targets, probabilities, targets, rate=0.02)
    one_wafer = 1 / np.sum(targets == NONE_ID)

    assert result.false_alarm_rate <= 0.02 + one_wafer
    assert result.defect_recall > 0


def test_summary_metrics_are_perfect_for_perfect_predictions() -> None:
    targets = np.arange(len(CLASSES)).repeat(4)
    probabilities = np.eye(len(CLASSES))[targets]
    metrics = summary_metrics(probabilities, targets)

    assert metrics["Macro-F1"] == pytest.approx(1.0)
    assert metrics["Accuracy"] == pytest.approx(1.0)
