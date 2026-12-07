---
title: Wafer Defect Triage
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
short_description: WM-811K wafer defect classifier with Grad-CAM and triage
---

# Wafer defect triage

Pick a WM-811K test wafer or upload a wafer map (`.npy`, `.json`, `.csv`, `.txt`
with 0 = no die, 1 = pass, 2 = fail). The app predicts the defect pattern, shows a
Grad-CAM (HiResCAM) heatmap of where the model looked, and routes the wafer:
calibrated confidence at or above the validation threshold is auto-labeled,
anything lower goes to the engineer review queue.

Everything runs in your browser with ONNX Runtime Web; uploads never leave the page.
Four seed-42 models from the notebooks: a small CNN and a ResNet-18, each trained
on the original data with class-weighted loss or on resampled data.

Source: https://github.com/adikal25/lswmd-wafer-defect-classification
