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
│   └── 01_eda_and_preprocess.ipynb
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

## Current status

- EDA: class counts, per-class wafer gallery, shape distribution
- Preprocess plan: pad short side with background `0`, then nearest-neighbor resize to **64×64** (keeps pixels in `{0, 1, 2}`)
- Next: fail-die density by class, class-average maps, lot-aware splits, CNN baseline

## Dataset notes

Each `waferMap` cell is a 2D grid:

| Value | Meaning   |
|------:|-----------|
| 0     | no die    |
| 1     | pass      |
| 2     | fail      |

Labeled failure types: `none`, `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Scratch`, `Random`, `Near-full`. Most wafers are unlabeled.
