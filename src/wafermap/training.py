"""Train the four notebook arms and store calibrated checkpoints."""

from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .augmentation import ResampledWaferDataset
from .calibration import fit_temperature, softmax, triage_threshold
from .data import CLASSES, Split
from .models import Architecture, build_model, encode_maps

BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 1e-3
MAJORITY_CAP = 5_000
RARE_TARGET = 1_000
TARGET_ERROR = 0.01

Sampling = Literal["original", "resampled"]


class ArmSpec(BaseModel):
    """One training recipe from notebooks 02-05."""

    name: str
    architecture: Architecture
    sampling: Sampling
    notebook: str

    @property
    def loss(self) -> str:
        # Original arms use class-weighted loss; resampled arms rebalance by sampling.
        return "class-weighted CE" if self.sampling == "original" else "unweighted CE"


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(name="cnn-original", architecture="cnn", sampling="original",
            notebook="02_cnn_baseline"),
    ArmSpec(name="cnn-resampled", architecture="cnn", sampling="resampled",
            notebook="03_targeted_augmentation"),
    ArmSpec(name="resnet18-original", architecture="resnet18", sampling="original",
            notebook="04_resnet_baseline"),
    ArmSpec(name="resnet18-resampled", architecture="resnet18", sampling="resampled",
            notebook="05_resnet_resampling"),
)


class CheckpointMetadata(BaseModel):
    arm: ArmSpec
    seed: int
    classes: tuple[str, ...] = CLASSES
    best_epoch: int
    validation_macro_f1: list[float]
    temperature: float = Field(gt=0)
    target_error: float
    triage_threshold: float = Field(ge=0, le=1)


def checkpoint_path(directory: Path, arm: ArmSpec, seed: int) -> Path:
    return directory / f"{arm.name}_seed{seed}.pt"


@torch.inference_mode()
def predict_logits(
    model: nn.Module, maps: NDArray, device: torch.device, batch_size: int = 512
) -> NDArray:
    model.eval()
    tensor = torch.from_numpy(maps)
    batches = [
        model(encode_maps(tensor[start:start + batch_size], device)).float().cpu().numpy()
        for start in range(0, len(tensor), batch_size)
    ]
    return np.concatenate(batches)


def train_arm(
    arm: ArmSpec,
    splits: dict[str, Split],
    seed: int,
    device: torch.device,
    log: Callable[[str], None] | None = None,
) -> tuple[nn.Module, CheckpointMetadata]:
    """Train with the notebook recipe; select the epoch by validation macro-F1."""
    torch.manual_seed(seed)
    train = splits["train"]
    training = TensorDataset(torch.from_numpy(train.maps), torch.from_numpy(train.targets))
    dataset: Dataset
    if arm.sampling == "original":
        dataset = training
        counts = np.bincount(train.targets, minlength=len(CLASSES))
        weights = counts.sum() / (len(CLASSES) * counts)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )
    else:
        dataset = ResampledWaferDataset(
            training, majority_cap=MAJORITY_CAP, rare_target=RARE_TARGET, seed=seed
        )
        criterion = nn.CrossEntropyLoss()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = build_model(arm.architecture, len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    validation = splits["validation"]
    history: list[float] = []
    best_state: dict[str, torch.Tensor] = {}
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        model.train()
        for maps, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(encode_maps(maps, device)), labels.to(device))
            loss.backward()
            optimizer.step()

        predicted = predict_logits(model, validation.maps, device).argmax(axis=1)
        history.append(float(f1_score(
            validation.targets, predicted, labels=np.arange(len(CLASSES)),
            average="macro", zero_division=0,
        )))
        if history[-1] == max(history):
            best_state = deepcopy(model.state_dict())
        if log is not None:
            log(f"{arm.name} seed {seed} epoch {epoch}/{EPOCHS}: "
                f"val macro-F1 {history[-1]:.4f} ({time.perf_counter() - start:.0f}s)")

    model.load_state_dict(best_state)
    logits = predict_logits(model, validation.maps, device)
    temperature = fit_temperature(logits, validation.targets)
    threshold = triage_threshold(
        softmax(logits, temperature), validation.targets, TARGET_ERROR
    )
    metadata = CheckpointMetadata(
        arm=arm,
        seed=seed,
        best_epoch=int(np.argmax(history)) + 1,
        validation_macro_f1=history,
        temperature=temperature,
        target_error=TARGET_ERROR,
        triage_threshold=threshold,
    )
    return model, metadata


def save_checkpoint(path: Path, model: nn.Module, metadata: CheckpointMetadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    torch.save({"state_dict": state, "metadata": metadata.model_dump(mode="json")}, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[nn.Module, CheckpointMetadata]:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    metadata = CheckpointMetadata.model_validate(bundle["metadata"])
    model = build_model(metadata.arm.architecture, len(metadata.classes))
    model.load_state_dict(bundle["state_dict"])
    return model.to(device).eval(), metadata
