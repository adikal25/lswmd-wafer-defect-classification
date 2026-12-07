"""Wafer triage app: predict a defect pattern, explain it, and route low confidence.

Run from the project root:
    PYTHONPATH=src .venv/bin/uvicorn app.server:app --port 8000

Uses data/samples_64.npz for the gallery when present (scripts/export_samples.py),
otherwise the full split cache.
"""

from __future__ import annotations

import io
import json
import os
import threading
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from numpy.typing import NDArray
from pydantic import BaseModel, Field, field_validator, model_validator

from wafermap.calibration import softmax
from wafermap.data import CLASSES, PROJECT_ROOT, Split, load_splits, preprocess
from wafermap.gradcam import grad_cam
from wafermap.models import default_device, gradcam_layer
from wafermap.training import CheckpointMetadata, load_checkpoint, predict_logits

# Override with WAFER_CHECKPOINTS to serve another set, e.g. an archived run.
CHECKPOINTS = Path(os.environ.get("WAFER_CHECKPOINTS", str(PROJECT_ROOT / "checkpoints")))
# Gallery wafers; scripts/export_samples.py writes this so hosted copies skip the split cache.
SAMPLES = Path(os.environ.get("WAFER_SAMPLES", str(PROJECT_ROOT / "data" / "samples_64.npz")))
STATIC = Path(__file__).parent / "static"
MAX_SIDE = 512
SAMPLES_PER_CLASS = 8


class ModelInfo(BaseModel):
    id: str
    arm: str
    architecture: str
    sampling: str
    loss: str
    seed: int
    best_epoch: int
    validation_macro_f1: float
    temperature: float
    triage_threshold: float
    target_error: float
    default: bool


class Sample(BaseModel):
    id: int
    label: str
    grid: list[list[int]]
    predicted: str
    confidence: float
    decision: Literal["auto-label", "review"]


class PredictRequest(BaseModel):
    model_id: str
    sample_id: int | None = Field(default=None, ge=0)
    grid: list[list[int]] | None = None
    cam_class: str | None = None

    @model_validator(mode="after")
    def one_source(self) -> PredictRequest:
        if (self.sample_id is None) == (self.grid is None):
            raise ValueError("Provide exactly one of sample_id or grid.")
        return self

    @field_validator("grid")
    @classmethod
    def valid_grid(cls, grid: list[list[int]] | None) -> list[list[int]] | None:
        if grid is not None:
            validate_wafer(np.asarray(grid))
        return grid

    @field_validator("cam_class")
    @classmethod
    def known_class(cls, name: str | None) -> str | None:
        if name is not None and name not in CLASSES:
            raise ValueError(f"cam_class must be one of {', '.join(CLASSES)}.")
        return name


class Prediction(BaseModel):
    model_id: str
    sample_id: int | None
    true_label: str | None
    original_shape: tuple[int, int]
    grid: list[list[int]]
    classes: tuple[str, ...]
    probabilities: list[float]
    raw_probabilities: list[float]
    predicted: str
    confidence: float
    threshold: float
    decision: Literal["auto-label", "review"]
    cam_class: str
    cam: list[list[float]]


def validate_wafer(wafer: NDArray) -> None:
    if wafer.ndim != 2 or min(wafer.shape) < 2:
        raise ValueError("A wafer map must be a 2D grid with at least 2 rows and columns.")
    if max(wafer.shape) > MAX_SIDE:
        raise ValueError(f"Wafer maps are limited to {MAX_SIDE} dies per side.")
    if not np.isin(wafer, (0, 1, 2)).all():
        raise ValueError("Wafer values must be 0 (no die), 1 (pass), or 2 (fail).")


@dataclass(frozen=True)
class SampleSet:
    """Gallery wafers from the test split, keyed by their index in that split."""

    ids: NDArray[np.int64]
    maps: NDArray[np.uint8]
    targets: NDArray[np.int64]

    def row(self, sample_id: int) -> int:
        rows = np.flatnonzero(self.ids == sample_id)
        if len(rows) == 0:
            raise HTTPException(404, f"Unknown test sample {sample_id}.")
        return int(rows[0])


def select_samples(test: Split) -> SampleSet:
    """Pick SAMPLES_PER_CLASS test wafers per class with a fixed seed."""
    rng = np.random.default_rng(0)
    ids = np.concatenate([
        rng.choice(np.flatnonzero(test.targets == class_id), size=SAMPLES_PER_CLASS, replace=False)
        for class_id in range(len(CLASSES))
    ])
    return SampleSet(ids=ids, maps=test.maps[ids], targets=test.targets[ids])


def load_samples(path: Path = SAMPLES) -> SampleSet:
    if path.exists():
        with np.load(path) as bundle:
            return SampleSet(ids=bundle["ids"], maps=bundle["maps"], targets=bundle["targets"])
    return select_samples(load_splits()["test"])


def parse_upload(name: str, content: bytes) -> NDArray:
    """Read a wafer grid from .npy, .json, or delimited text (.csv, .txt)."""
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".npy":
            wafer = np.load(io.BytesIO(content), allow_pickle=False)
        elif suffix == ".json":
            wafer = np.asarray(json.loads(content))
        else:
            text = content.decode("utf-8").strip()
            delimiter = "," if "," in text else None
            wafer = np.loadtxt(io.StringIO(text), delimiter=delimiter, ndmin=2)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {name}: {error}") from error
    if not np.issubdtype(np.asarray(wafer).dtype, np.number):
        raise ValueError("Wafer values must be numeric.")
    wafer = np.asarray(wafer)
    if not np.array_equal(wafer, np.round(wafer)):
        raise ValueError("Wafer values must be whole numbers.")
    wafer = wafer.astype(np.int64)
    validate_wafer(wafer)
    return wafer


class Service:
    """Lazily loaded checkpoints and test samples, shared by request handlers."""

    def __init__(self) -> None:
        self.device = default_device()
        self.lock = threading.Lock()
        self.loaded: dict[str, tuple[torch.nn.Module, CheckpointMetadata]] = {}

    @cached_property
    def catalog(self) -> dict[str, CheckpointMetadata]:
        catalog = {}
        for path in sorted(CHECKPOINTS.glob("*.pt")):
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            catalog[path.stem] = CheckpointMetadata.model_validate(bundle["metadata"])
        return catalog

    @cached_property
    def default_model(self) -> str:
        if not self.catalog:
            raise HTTPException(503, "No checkpoints found. Run scripts/train_arms.py first.")
        # Pick on validation, never on test results.
        return max(self.catalog, key=lambda key: max(self.catalog[key].validation_macro_f1))

    @cached_property
    def samples(self) -> SampleSet:
        return load_samples()

    def model(self, model_id: str) -> tuple[torch.nn.Module, CheckpointMetadata]:
        if model_id not in self.catalog:
            raise HTTPException(404, f"Unknown model {model_id}.")
        if model_id not in self.loaded:
            self.loaded[model_id] = load_checkpoint(CHECKPOINTS / f"{model_id}.pt", self.device)
        return self.loaded[model_id]

    def triage_samples(self, model_id: str) -> list[Sample]:
        samples = self.samples
        with self.lock:
            model, metadata = self.model(model_id)
            logits = predict_logits(model, samples.maps, self.device)
        probabilities = softmax(logits, metadata.temperature)
        return [
            Sample(
                id=int(sample_id),
                label=CLASSES[int(target)],
                grid=wafer.tolist(),
                predicted=CLASSES[int(row.argmax())],
                confidence=float(row.max()),
                decision="auto-label" if row.max() >= metadata.triage_threshold else "review",
            )
            for sample_id, wafer, target, row in zip(
                samples.ids, samples.maps, samples.targets, probabilities
            )
        ]

    def predict(
        self, model_id: str, wafer: NDArray, sample_id: int | None, cam_class: str | None
    ) -> Prediction:
        # Test samples are cached after preprocessing; uploads are raw maps.
        grid = wafer if sample_id is not None else preprocess(wafer)
        batch = grid[None].astype(np.uint8)
        with self.lock:
            model, metadata = self.model(model_id)
            logits = predict_logits(model, batch, self.device)
            calibrated = softmax(logits, metadata.temperature)[0]
            predicted = int(calibrated.argmax())
            explained = CLASSES.index(cam_class) if cam_class else predicted
            layer = gradcam_layer(model, metadata.arm.architecture)
            _, cams = grad_cam(model, layer, batch, self.device, class_ids=np.array([explained]))
        confidence = float(calibrated[predicted])
        true_label = (
            CLASSES[int(self.samples.targets[self.samples.row(sample_id)])]
            if sample_id is not None
            else None
        )
        return Prediction(
            model_id=model_id,
            sample_id=sample_id,
            true_label=true_label,
            original_shape=tuple(int(side) for side in wafer.shape),
            grid=grid.tolist(),
            classes=CLASSES,
            probabilities=np.round(calibrated, 5).tolist(),
            raw_probabilities=np.round(softmax(logits)[0], 5).tolist(),
            predicted=CLASSES[predicted],
            confidence=confidence,
            threshold=metadata.triage_threshold,
            decision="auto-label" if confidence >= metadata.triage_threshold else "review",
            cam_class=CLASSES[explained],
            cam=np.round(cams[0], 3).tolist(),
        )


service = Service()
app = FastAPI(title="Wafer defect triage")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/models")
def models() -> list[ModelInfo]:
    return [
        ModelInfo(
            id=model_id,
            arm=metadata.arm.name,
            architecture=metadata.arm.architecture,
            sampling=metadata.arm.sampling,
            loss=metadata.arm.loss,
            seed=metadata.seed,
            best_epoch=metadata.best_epoch,
            validation_macro_f1=max(metadata.validation_macro_f1),
            temperature=metadata.temperature,
            triage_threshold=metadata.triage_threshold,
            target_error=metadata.target_error,
            default=model_id == service.default_model,
        )
        for model_id, metadata in service.catalog.items()
    ]


@app.get("/api/samples")
def samples(model_id: str) -> list[Sample]:
    return service.triage_samples(model_id)


@app.post("/api/predict")
def predict(request: PredictRequest) -> Prediction:
    if request.sample_id is not None:
        wafer = service.samples.maps[service.samples.row(request.sample_id)]
    else:
        wafer = np.asarray(request.grid, dtype=np.int64)
    return service.predict(request.model_id, wafer, request.sample_id, request.cam_class)


@app.post("/api/upload")
async def upload(
    file: UploadFile = File(...),
    model_id: str = Form(...),
    cam_class: str | None = Form(None),
) -> Prediction:
    if cam_class is not None and cam_class not in CLASSES:
        raise HTTPException(422, f"cam_class must be one of {', '.join(CLASSES)}.")
    content = await file.read(MAX_SIDE * MAX_SIDE * 16 + 1024)
    try:
        wafer = parse_upload(file.filename or "upload.csv", content)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return service.predict(model_id, wafer, None, cam_class)
