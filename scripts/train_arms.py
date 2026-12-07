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
from wafermap.training import ARMS, checkpoint_path, save_checkpoint, train_arm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--arms", nargs="+", default=[arm.name for arm in ARMS],
                        choices=[arm.name for arm in ARMS])
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--force", action="store_true", help="Retrain existing checkpoints.")
    args = parser.parse_args()

    splits = load_splits()
    device = default_device()
    print(f"Device: {device}", flush=True)
    for seed in args.seeds:
        for arm in (arm for arm in ARMS if arm.name in args.arms):
            path = checkpoint_path(args.out, arm, seed)
            if path.exists() and not args.force:
                print(f"skip {path.name} (exists)", flush=True)
                continue
            start = time.perf_counter()
            model, metadata = train_arm(
                arm, splits, seed, device, log=lambda line: print(line, flush=True)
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
