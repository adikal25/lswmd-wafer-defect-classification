# Follow-up experiments

Two experiments test the open questions in the evaluation findings
(notebook 06, "Limitations"). Each one has a single owner, who runs it,
reads the results, and writes them up.

## Setup (both)

```bash
git fetch && git checkout experiments/seeds-and-rotation-aug
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

You need either `data/cache/splits_64.npz` (ask Adithya for the file) or the
LSWMD pickle with `LSWMD_PATH` set. You also need the seed-42 checkpoints in
`checkpoints/`.

Check that the code works before starting a long run:

```bash
PYTHONPATH=src:. pytest -q      # 34 tests should pass
```

---

## Experiment A: does the result hold across seeds? (Michael)

**Question:** Is the 0.825 vs 0.802 macro-F1 gap between the two ResNets real,
or within seed-to-seed noise? Seed 42 alone cannot tell.

**Method:** Retrain all four arms with training seeds 43 and 44. The lot
split stays fixed at seed 42, so the test wafers are the same. Use the same
schedules as seed 42; otherwise the spread mixes schedule effects with seed
effects:

```bash
# CNN arms: fixed 5-epoch notebook schedule (seed 42 CNNs used this)
python scripts/train_arms.py --seeds 43 44 --arms cnn-original cnn-resampled \
    --patience 0 --max-epochs 5 | tee runs/seeds_cnn.log
# ResNet arms: early stopping, patience 3 (seed 42 ResNets used this)
python scripts/train_arms.py --seeds 43 44 --arms resnet18-original resnet18-resampled \
    | tee runs/seeds_resnet.log
```

**Time on an Apple-silicon Mac (MPS):**

| Runs | Approximate time |
|---|---|
| CNN arms | about 1 minute each |
| `resnet18-resampled` | about 15 minutes per seed |
| `resnet18-original` | about 7–8 minutes per epoch; seed 42 ran 21 epochs, so roughly 2.5 hours per seed |

Plan for 5 or more hours in total, for example overnight.

**Evaluate:** Re-run `notebooks/06_evaluation_suite.ipynb`. It picks up any
seed that has all four arms and fills the mean ± std tables and the per-seed
macro-F1 plot.

**Report:**
- the mean ± std table;
- whether the ResNet gap is larger than the std;
- whether the per-class recall ranking (especially Scratch) is stable across
  seeds.

**Note:** the local app (`app/server.py`) loads every `.pt` file in
`checkpoints/`. After this run it will list 12 models, and its default may
switch to whichever seed has the best validation score. To serve only the
seed-42 set, point `WAFER_CHECKPOINTS` at a folder that holds just those four
files. The hosted Space is not affected until someone rebuilds it.

---

## Experiment B: does rotation augmentation fix rotation sensitivity? (Jackson)

**Question:** The deployed model changes its prediction under
rotation/reflection for many wafers. Only 27% of Scratch wafers get one label
across all 8 symmetries. Training currently augments only the rare-class
copies. Does showing *every* training wafer in a random orientation make the
model rotation-consistent, and what does it cost in macro-F1 or Scratch/Loc
recall?

**Method:** This uses the new arm `resnet18-resampled-rotaug`. It is the
deployed recipe (resampled data, unweighted cross-entropy, early stopping)
plus `RandomSymmetryDataset`, which applies a random one of the 8 square
symmetries each time a wafer is read. Defect labels are invariant to these
symmetries.

```bash
python scripts/train_arms.py --arms resnet18-resampled-rotaug \
    --out checkpoints/experiments | tee runs/rotaug.log      # ~15-25 min
python scripts/compare_rotation_aug.py | tee runs/rotaug_compare.md   # ~10 min
```

The checkpoint goes in `checkpoints/experiments/` so the app does not pick it
up. The comparison script prints two Markdown tables against
`resnet18-resampled_seed42`:
- macro-F1, PR-AUC, Edge-Loc/Loc/Scratch recall, recall at 2% false alarms,
  and rotation agreement;
- the fully rotation-consistent share per class.

**Report:**
- both tables;
- whether consistency improved, and for which classes;
- whether accuracy or recall changed;
- one sentence on why rotation invariance matters for wafers. The defect
  label does not depend on wafer orientation, so a model that changes its
  answer under rotation is using cues that are not the defect.

---

When you're done, commit your log or table under `runs/` (force-add it,
because `runs/` is gitignored), push the branch, and send Adithya the tables.
