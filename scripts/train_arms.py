"""Train the notebook arms across seeds and save calibrated checkpoints.

Usage:
    PYTHONPATH=src python scripts/train_arms.py --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from wafermap.data import PROJECT_ROOT, load_splits
from wafermap.models import default_device
from wafermap.training import (
    ARMS, EXPERIMENTAL_ARMS, StoppingRule, checkpoint_path, save_checkpoint, train_arm,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--arms", nargs="+", default=[arm.name for arm in ARMS],
                        choices=[arm.name for arm in ARMS + EXPERIMENTAL_ARMS])
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--force", action="store_true", help="Retrain existing checkpoints.")
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=3,
                        help="Epochs without a --min-delta gain before stopping; 0 disables.")
    parser.add_argument("--min-delta", type=float, default=0.002,
                        help="Smallest validation macro-F1 gain that counts as progress.")
    args = parser.parse_args()
    stopping = StoppingRule(
        max_epochs=args.max_epochs,
        patience=args.patience or None,
        min_delta=args.min_delta,
    )

    splits = load_splits()
    device = default_device()
    print(f"Device: {device}; stopping: {stopping.model_dump()}", flush=True)
    for seed in args.seeds:
        for arm in (arm for arm in ARMS + EXPERIMENTAL_ARMS if arm.name in args.arms):
            path = checkpoint_path(args.out, arm, seed)
            if path.exists() and not args.force:
                print(f"skip {path.name} (exists)", flush=True)
                continue
            start = time.perf_counter()
            model, metadata = train_arm(
                arm, splits, seed, device, stopping=stopping,
                log=lambda line: print(line, flush=True),
            )
            save_checkpoint(path, model, metadata)
            history = ", ".join(f"{score:.4f}" for score in metadata.validation_macro_f1)
            print(
                f"{path.name}: {time.perf_counter() - start:.0f}s, "
                f"val macro-F1 [{history}], epoch {metadata.best_epoch}, "
                f"T={metadata.temperature:.3f}, threshold={metadata.triage_threshold:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
