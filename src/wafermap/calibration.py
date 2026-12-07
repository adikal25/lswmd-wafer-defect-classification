"""Temperature scaling and confidence-based triage thresholds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray


def fit_temperature(logits: NDArray, targets: NDArray) -> float:
    """Fit one temperature on held-out logits by minimizing negative log-likelihood."""
    logits_t = torch.as_tensor(logits, dtype=torch.float64)
    targets_t = torch.as_tensor(targets, dtype=torch.long)
    log_temperature = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=200)
    loss_fn = torch.nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = loss_fn(logits_t / log_temperature.exp(), targets_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp())


def softmax(logits: NDArray, temperature: float = 1.0) -> NDArray:
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def expected_calibration_error(probabilities: NDArray, targets: NDArray, bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


@dataclass(frozen=True)
class CoverageCurve:
    """Auto-labeled share and its error rate as the confidence threshold rises."""

    thresholds: NDArray
    coverage: NDArray
    error: NDArray


def coverage_curve(probabilities: NDArray, targets: NDArray) -> CoverageCurve:
    """Accept the most confident wafers first and track error among accepted ones."""
    confidence = probabilities.max(axis=1)
    wrong = probabilities.argmax(axis=1) != targets
    order = np.argsort(-confidence, kind="stable")
    accepted = np.arange(1, len(order) + 1)
    return CoverageCurve(
        thresholds=confidence[order],
        coverage=accepted / len(order),
        error=np.cumsum(wrong[order]) / accepted,
    )


def triage_threshold(probabilities: NDArray, targets: NDArray, target_error: float) -> float:
    """Lowest confidence threshold whose auto-labeled error stays within target."""
    curve = coverage_curve(probabilities, targets)
    within = np.flatnonzero(curve.error <= target_error)
    if len(within) == 0:
        return 1.0  # Nothing can be auto-labeled at this error budget.
    return float(curve.thresholds[within[-1]])
