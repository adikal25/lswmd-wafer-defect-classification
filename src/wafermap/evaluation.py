"""Test-split metrics: per-class scores, detection, calibration, robustness, speed."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch import nn

from .augmentation import transform_wafer
from .calibration import coverage_curve, expected_calibration_error
from .data import CLASSES
from .training import predict_logits

CLASS_IDS = np.arange(len(CLASSES))
NONE_ID = CLASSES.index("none")


def summary_metrics(probabilities: NDArray, targets: NDArray) -> dict[str, float]:
    """Headline scores; PR-AUC is the macro mean of one-vs-rest average precision."""
    predicted = probabilities.argmax(axis=1)
    one_hot = np.eye(len(CLASSES))[targets]
    return {
        "Accuracy": accuracy_score(targets, predicted),
        "Macro-F1": f1_score(targets, predicted, labels=CLASS_IDS,
                             average="macro", zero_division=0),
        "Macro recall": float(np.mean(per_class_table(probabilities, targets)["Recall"])),
        "Macro PR-AUC": average_precision_score(one_hot, probabilities, average="macro"),
    }


def per_class_table(probabilities: NDArray, targets: NDArray) -> pd.DataFrame:
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predicted, labels=CLASS_IDS, zero_division=0
    )
    pr_auc = [
        average_precision_score(targets == class_id, probabilities[:, class_id])
        for class_id in CLASS_IDS
    ]
    return pd.DataFrame(
        {"Precision": precision, "Recall": recall, "F1": f1,
         "PR-AUC": pr_auc, "Support": support},
        index=list(CLASSES),
    )


def normalized_confusion(probabilities: NDArray, targets: NDArray) -> pd.DataFrame:
    matrix = confusion_matrix(
        targets, probabilities.argmax(axis=1), labels=CLASS_IDS, normalize="true"
    )
    return pd.DataFrame(matrix, index=list(CLASSES), columns=list(CLASSES))


@dataclass(frozen=True)
class DetectionAtFalseAlarm:
    """Defect-vs-none screening at a false-alarm budget fixed on validation."""

    threshold: float
    false_alarm_rate: float
    defect_recall: float
    recall_by_class: pd.Series


def detection_at_false_alarm(
    validation_probabilities: NDArray,
    validation_targets: NDArray,
    test_probabilities: NDArray,
    test_targets: NDArray,
    rate: float = 0.02,
) -> DetectionAtFalseAlarm:
    """Flag wafers whose defect score 1 - P(none) exceeds the validation quantile.

    The threshold lets ``rate`` of validation ``none`` wafers through as false
    alarms; test false-alarm rate and recall are then measured at that threshold.
    """
    validation_scores = 1.0 - validation_probabilities[:, NONE_ID]
    threshold = float(np.quantile(validation_scores[validation_targets == NONE_ID], 1 - rate))
    flagged = (1.0 - test_probabilities[:, NONE_ID]) > threshold
    is_defect = test_targets != NONE_ID
    recall_by_class = pd.Series(
        [flagged[test_targets == class_id].mean() for class_id in CLASS_IDS if class_id != NONE_ID],
        index=[name for name in CLASSES if name != "none"],
    )
    return DetectionAtFalseAlarm(
        threshold=threshold,
        false_alarm_rate=float(flagged[~is_defect].mean()),
        defect_recall=float(flagged[is_defect].mean()),
        recall_by_class=recall_by_class,
    )


def calibration_summary(
    raw: NDArray, calibrated: NDArray, targets: NDArray, threshold: float
) -> dict[str, float]:
    """ECE before and after scaling, plus test coverage and error at the threshold."""
    auto = calibrated.max(axis=1) >= threshold
    wrong = calibrated.argmax(axis=1) != targets
    return {
        "ECE raw": expected_calibration_error(raw, targets),
        "ECE calibrated": expected_calibration_error(calibrated, targets),
        "Threshold": threshold,
        "Auto-labeled": float(auto.mean()),
        "Auto-label error": float(wrong[auto].mean()) if auto.any() else float("nan"),
        "Review error": float(wrong[~auto].mean()) if (~auto).any() else float("nan"),
    }


def coverage_at_errors(
    calibrated: NDArray, targets: NDArray, errors: tuple[float, ...] = (0.005, 0.01, 0.02)
) -> dict[str, float]:
    """Largest share that can be auto-labeled while error stays within each budget."""
    curve = coverage_curve(calibrated, targets)
    result = {}
    for budget in errors:
        within = np.flatnonzero(curve.error <= budget)
        result[f"Coverage @ {budget:.1%} error"] = (
            float(curve.coverage[within[-1]]) if len(within) else 0.0
        )
    return result


@dataclass(frozen=True)
class RotationConsistency:
    """Agreement of predictions across the eight square symmetries."""

    mean_agreement: float
    fully_consistent: float
    by_class: pd.Series


def rotation_consistency(
    model: nn.Module, maps: NDArray, targets: NDArray, device: torch.device
) -> RotationConsistency:
    tensor = torch.from_numpy(maps)
    views = []
    for code in range(8):
        transformed = torch.stack([transform_wafer(wafer, code) for wafer in tensor])
        views.append(predict_logits(model, transformed.numpy(), device).argmax(axis=1))
    predictions = np.stack(views, axis=1)
    agreement = (predictions[:, 1:] == predictions[:, :1]).mean(axis=1)
    consistent = (predictions == predictions[:, :1]).all(axis=1)
    by_class = pd.Series(
        [consistent[targets == class_id].mean() for class_id in CLASS_IDS], index=list(CLASSES)
    )
    return RotationConsistency(
        mean_agreement=float(agreement.mean()),
        fully_consistent=float(consistent.mean()),
        by_class=by_class,
    )


def throughput(
    model: nn.Module, maps: NDArray, device: torch.device,
    batch_size: int = 256, batches: int = 20,
) -> float:
    """Wafers per second for batched inference, including one-hot encoding."""
    sample = maps[: batch_size * batches]
    predict_logits(model, sample[:batch_size], device, batch_size)  # Warm-up.
    _synchronize(device)
    start = time.perf_counter()
    predict_logits(model, sample, device, batch_size)
    _synchronize(device)
    return len(sample) / (time.perf_counter() - start)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
