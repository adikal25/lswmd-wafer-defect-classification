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

## Evaluation suite, seeds, and Grad-CAM triage app

Notebooks never saved checkpoints, so retrain all four arms with their notebook
recipes, keeping the lot split fixed at seed 42 and varying the training seed.

- [x] Shared package code: cached data/splits, model builders, training loop.
- [x] Metrics: macro-F1, per-class recall, PR-AUC, confusion matrix,
      recall at 2% false alarms, rotation consistency, wafers/sec.
- [x] Calibration: temperature scaling on validation, coverage curve,
      triage threshold chosen on validation and applied to test.
- [x] Grad-CAM: overlays plus a check of CAM mass on fail dies vs off-wafer.
- [x] Seed 42 only for now (user decision, 2026-12-06). CNN arms reuse their
      fixed 5-epoch checkpoints (best epoch 3). ResNets retrain with early
      stopping: resnet18-original on the Mac mini (stopped at epoch 21, kept
      18, val 0.810), resnet18-resampled here (stopped at 8, kept 5, val 0.822).
- [x] Evaluation notebook (06) executed end to end on seed 42; Findings written.
      Rotation-augmented training and more seeds: declined by user (2026-12-07).
- [x] HTML app: upload or pick a test wafer -> probabilities, Grad-CAM
      overlay, triage (auto-label vs engineer review queue).
- [ ] Verify app endpoints and UI; update README.

Out of scope (flagged): Scratch recall at higher input resolution, extra loss
arms, and sampled-`none` test set from the planning diagram.

## Free public hosting (Hugging Face Space, user decision 2026-12-07)

- [x] Server reads gallery wafers from `data/samples_64.npz` when present
      (falls back to the split cache); same 72 wafers, verified identical.
- [x] Docker Space tested locally, but HF now requires PRO for Docker Spaces
      (402). User chose a static, in-browser build instead.
- [x] `wafermap/explain.py`: gradient-free HiResCAM; test matches autograd.
- [x] `scripts/build_static_site.py`: ONNX export with an ORT-vs-PyTorch check,
      manifest, page switched to the browser backend.
- [x] Browser vs server: 36 predictions identical, CAM within 0.001 (rounding),
      gallery identical, upload resize identical, bad uploads rejected the same.
- [x] Deployed: https://huggingface.co/spaces/adikal-25/wafer-defect-triage;
      live page loads all 4 models with no errors.
