# LSWMD Wafer Defect Classification

Deep learning project for classifying semiconductor wafer-map defect patterns on the **WM-811K / LSWMD** dataset (~811k maps, 9 labeled failure types plus unlabeled wafers).

## Design notes (Claude artifact)

Project structure and preprocessing plan:

- [Claude artifact](https://claude.ai/artifact/PJJmCDdJAFqibbEqoMvLqK)

## Repo layout

```text
lswmd-wafer-defect-classification/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md              # how to obtain LSWMD.pkl
│   └── WAFER/                 # local pickle lives here (gitignored)
├── figures/                   # saved plots
├── notebooks/
│   ├── 01_eda_and_preprocess.ipynb
│   ├── 02_cnn_baseline.ipynb
│   ├── 03_targeted_augmentation.ipynb
│   ├── 04_resnet_baseline.ipynb
│   └── 05_resnet_resampling.ipynb
└── src/
    └── wafermap/
        ├── labels.py          # unwrap nested failure / split labels
        └── transforms.py      # pad + nearest-neighbor resize to NxN
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the dataset at `data/WAFER/LSWMD.pkl` (see `data/README.md`). The pickle is ~2 GB and is not committed.

```bash
export PYTHONPATH=src
jupyter notebook notebooks/01_eda_and_preprocess.ipynb
```

Run the baseline with `jupyter notebook notebooks/02_cnn_baseline.ipynb` and
execute all cells. If your pickle is stored elsewhere, set `LSWMD_PATH` to its
absolute path before launching Jupyter.

The baseline trains a small CNN with class-weighted loss and compares it to a
majority-class predictor on held-out lots. It uses validation macro-F1 to select
the CNN epoch and reports test accuracy, macro-F1, per-class scores, and a
normalized confusion matrix.

Run `jupyter notebook notebooks/03_targeted_augmentation.ipynb` to compare the
baseline CNN with a resampled run on the same held-out lots. The resampled run
caps large classes at 5,000 training wafers, adds rotated or reflected views
toward 1,000 examples for rare classes, and uses unweighted cross-entropy.
Both thresholds are configurable in the notebook. The reusable dataset wrapper
is in `src/wafermap/augmentation.py`.

Run `jupyter notebook notebooks/04_resnet_baseline.ipynb` and execute all
cells to train ResNet-18 from scratch. Its stride-one 3×3 stem skips the
initial max pool to preserve detail in 64×64 wafer maps. The comparison
uses the original training distribution, the CNN's class-weighted loss
and five-epoch Adam schedule, and the same lot-aware partitions. The
notebook selects an epoch by validation macro-F1 and reports test
accuracy, macro-F1, per-class scores, and a normalized confusion matrix.

Run `jupyter notebook notebooks/05_resnet_resampling.ipynb` to apply the
same resampling recipe to ResNet-18. It reports held-out accuracy, macro-F1,
per-class scores, and a confusion matrix.

## Current status

- EDA: class counts, per-class wafer gallery, shape distribution
- Preprocess plan: pad short side with background `0`, then nearest-neighbor resize to **64×64** (keeps pixels in `{0, 1, 2}`)
- Baseline: lot-aware train, validation, and test splits with a small CNN

## Dataset notes

Each `waferMap` cell is a 2D grid:

| Value | Meaning   |
|------:|-----------|
| 0     | no die    |
| 1     | pass      |
| 2     | fail      |

Labeled failure types: `none`, `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Scratch`, `Random`, `Near-full`. Most wafers are unlabeled.
