# CNN baseline notebook

- [x] Inspect the EDA notebook, data layout, and shared helpers.
- [x] Build a lot-aware CNN baseline with a majority-class reference.
- [x] Document how to run it and verify notebook execution.

## Verification retry

- [x] Isolate the training crash in a clean environment and rerun the notebook.

## Verification

Executed every notebook cell in a clean Jupyter kernel on Apple Silicon with
the original WM-811K pickle and pandas 2.3.3. All nine classes appear in each
partition, lots are disjoint, and the test confusion matrix rendered.

## Targeted augmentation experiment

- [x] Review the baseline and define a validation-only class selection rule.
- [x] Add reusable wafer-map augmentation and a separate experiment notebook.
- [x] Verify augmentation invariants and run both models on WM-811K.

Verified seeded transforms, selected-class counts, die values, labels, and
batch loading. Executed both five-epoch runs in Jupyter on Apple Silicon
with WM-811K, using the same disjoint lot splits. Added 5,984 training views
for Scratch, Loc, and Edge-Loc. Held-out macro-F1 was 0.7509 for the control
and 0.7157 for the augmented model.

## Resample by training class frequency

- [x] Choose separate undersampling and augmentation thresholds from training counts.
- [x] Update the Python script and the separate experiment notebook.
- [x] Verify the sampler and rerun on the original held-out lots.

Verified both five-epoch runs in Jupyter on Apple Silicon, with identical
validation and test lots. The resampled run used 21,556 training views
including 2,055 augmented views. Test macro-F1 was 0.7064 and accuracy was
94.11%. The original run reproduced 0.7509 macro-F1 and 93.42% accuracy.

## ResNet baseline

- [x] Review lessons and identify the CNN comparison controls.
- [x] Add a 64×64 ResNet-18 notebook and document how to run it.
- [x] Execute on WM-811K and verify partition parity and test metrics.

Executed all cells on Apple Silicon (MPS) with the original pickle.
Partition sizes, lot counts, and per-class counts matched the CNN run.
All nine classes appeared in each partition, and lots were disjoint.
Epoch 4 had the highest validation macro-F1 (0.7054). On 34,590 test
wafers, ResNet-18 reached 90.51% accuracy and 0.7002 macro-F1, compared
with 93.42% and 0.7509 for the CNN. Verified that the per-class report
and row-normalized confusion matrix rendered.

## ResNet with resampled training data

- [x] Confirm the original ResNet architecture, data split, and verified result.
- [x] Add a separate ResNet notebook using the existing training sampler.
- [x] Run five epochs, verify the held-out lot split, and compare test metrics.

All cells executed on Apple Silicon MPS using the original WM-811K pickle.
The split and preprocessing matched the original ResNet run, and the per-class
chart and confusion matrix rendered. The resampled run used 21,556 training
views. Epoch 4 achieved validation macro-F1 of 0.8058 and test macro-F1 of
0.7784 with 96.00% accuracy.
