"""Compare the rotation-augmented ResNet-18 with the deployed resampled ResNet-18.

Both models use resampled training data, unweighted loss, and the same early
stopping rule. The only difference is that the augmented arm sees every
training wafer in a random rotation or reflection on each read. Prints a
Markdown table, ready to paste into the report.

Usage:
    PYTHONPATH=src python scripts/train_arms.py --arms resnet18-resampled-rotaug \
        --out checkpoints/experiments
    PYTHONPATH=src python scripts/compare_rotation_aug.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from wafermap.calibration import softmax
from wafermap.data import PROJECT_ROOT, load_splits
from wafermap.evaluation import (
    detection_at_false_alarm, per_class_table, rotation_consistency, summary_metrics,
)
from wafermap.models import default_device
from wafermap.training import load_checkpoint, predict_logits

FOCUS_CLASSES = ("Edge-Loc", "Loc", "Scratch")


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub Markdown table without extra dependencies."""
    header = "| | " + " | ".join(str(column) for column in frame.columns) + " |"
    divider = "|---|" + "---:|" * len(frame.columns)
    rows = [
        f"| {index} | " + " | ".join(f"{value:.3f}" if isinstance(value, float) else str(value)
                                    for value in row) + " |"
        for index, row in zip(frame.index, frame.itertuples(index=False))
    ]
    return "\n".join([header, divider, *rows])


def score(path: Path, splits, device) -> tuple[dict[str, float], pd.Series]:
    model, meta = load_checkpoint(path, device)
    validation, test = splits["validation"], splits["test"]
    val = softmax(predict_logits(model, validation.maps, device), meta.temperature)
    probabilities = softmax(predict_logits(model, test.maps, device), meta.temperature)

    row = summary_metrics(probabilities, test.targets)
    recall = per_class_table(probabilities, test.targets)["Recall"]
    for name in FOCUS_CLASSES:
        row[f"{name} recall"] = float(recall[name])
    row["Recall @ 2% FA"] = detection_at_false_alarm(
        val, validation.targets, probabilities, test.targets, rate=0.02
    ).defect_recall
    rotation = rotation_consistency(model, test.maps, test.targets, device)
    row["Rotation agreement"] = rotation.mean_agreement
    row["Fully rotation-consistent"] = rotation.fully_consistent
    row["Best epoch"] = float(meta.best_epoch)
    return row, rotation.by_class


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--experiment", type=Path,
                        default=PROJECT_ROOT / "checkpoints" / "experiments")
    args = parser.parse_args()

    splits = load_splits()
    device = default_device()
    paths = {
        "resnet18-resampled": args.baseline / f"resnet18-resampled_seed{args.seed}.pt",
        "resnet18-resampled-rotaug":
            args.experiment / f"resnet18-resampled-rotaug_seed{args.seed}.pt",
    }
    rows, by_class = {}, {}
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"Missing checkpoint: {path}")
        rows[name], by_class[name] = score(path, splits, device)

    headline = pd.DataFrame(rows).T
    print(f"## Rotation augmentation, test set, seed {args.seed}\n")
    print(markdown_table(headline))
    print("\n## Fully rotation-consistent share by class\n")
    print(markdown_table(pd.DataFrame(by_class)))


if __name__ == "__main__":
    main()
