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
│   ├── samples_64.npz         # the app's 72 gallery test wafers
│   └── WAFER/                 # local pickle lives here (gitignored)
├── figures/                   # saved plots
├── notebooks/
│   ├── 01_eda_and_preprocess.ipynb
│   ├── 02_cnn_baseline.ipynb
│   ├── 03_targeted_augmentation.ipynb
│   ├── 04_resnet_baseline.ipynb
│   ├── 05_resnet_resampling.ipynb
│   └── 06_evaluation_suite.ipynb
├── scripts/
│   ├── train_arms.py          # retrain notebook recipes across seeds
│   ├── export_samples.py      # write data/samples_64.npz
│   └── build_static_site.py   # ONNX export + in-browser build for hosting
├── app/
│   ├── server.py              # FastAPI triage API
│   └── static/
│       ├── index.html         # upload, Grad-CAM overlay, review queue
│       └── browser-backend.js # runs the models in the page (hosted build)
├── deploy/huggingface/        # Space card for the hosted build
├── tests/                     # export matches autograd Grad-CAM
└── src/
    └── wafermap/
        ├── data.py            # cached lot-aware splits
        ├── models.py          # CNN and ResNet-18 builders
        ├── training.py        # notebook recipes, calibrated checkpoints
        ├── calibration.py     # temperature scaling, triage threshold
        ├── evaluation.py      # PR-AUC, recall at 2% false alarms, rotation
        ├── gradcam.py         # Grad-CAM and heatmap placement check
        ├── explain.py         # gradient-free HiResCAM for ONNX export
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

## Evaluation suite and seeds

The notebooks do not save models. `scripts/train_arms.py` retrains all four
recipes (CNN and ResNet-18, original or resampled) with the notebook settings.
The lot split stays fixed at seed 42, and only the training seed varies.
Training stops early when validation macro-F1 gains less than 0.002 for
3 epochs (up to 30), keeping the best epoch; `--patience 0 --max-epochs 5`
reproduces the notebooks' fixed schedule.
Each checkpoint stores a temperature fit on validation and a triage
threshold, the lowest calibrated confidence with at most 1% validation
auto-label error.

```bash
export PYTHONPATH=src LSWMD_PATH=/path/to/LSWMD.pkl
python scripts/train_arms.py --seeds 42 43 44   # writes checkpoints/
jupyter notebook notebooks/06_evaluation_suite.ipynb
```

Notebook 06 reports macro-F1, per-class recall, PR-AUC, confusion matrix,
recall at 2% false alarms, calibration and coverage, rotation consistency,
throughput, and a Grad-CAM placement check, with spread across seeds.
The first run caches the preprocessed split in `data/cache/splits_64.npz`.
Another machine can train from that file alone, without the 2 GB pickle.
Grad-CAM uses the element-wise variant (HiResCAM). It matches classic
Grad-CAM on ResNet-18 and avoids all-zero maps on the CNN's 4×4 head.

## Triage app

```bash
PYTHONPATH=src uvicorn app.server:app --port 8000
```

Open http://localhost:8000. Pick a held-out test wafer or upload a raw map
(`.npy`, `.csv`, `.txt`, or `.json` grid of 0/1/2). The app shows
calibrated class probabilities and a Grad-CAM overlay. Click any class to
explain it. Wafers above the triage threshold are auto-labeled. The rest go
to an engineer review queue, stored in the browser and exportable as CSV.
The default model has the best validation macro-F1. Restart the server to
pick up new checkpoints.

### Hosted version

Live at https://huggingface.co/spaces/adikal-25/wafer-defect-triage (free
static Space). There is no server: the page runs the four seed-42 models with
ONNX Runtime Web, and uploads never leave the browser. Each exported model
returns logits and a heatmap per class. Both heads are linear after the
Grad-CAM layer, so HiResCAM is a weighted sum of activations and needs no
gradients (`src/wafermap/explain.py`; `tests/test_explain.py` checks it
against autograd).

```bash
PYTHONPATH=src:. python scripts/build_static_site.py --out site
# upload site/ to the Space, e.g. huggingface_hub.HfApi().upload_folder(...)
```

The build stops if ONNX Runtime and PyTorch disagree on any gallery wafer.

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
