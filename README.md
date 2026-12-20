<div align="center">

# Semiconductor Wafer Map Defect Classifier (WM-811K)

**End-to-end PyTorch ResNet-18 pipeline classifying 9 semiconductor wafer defect patterns across 172,950 labeled wafers under severe (~85%) class imbalance.**

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Test%20Macro--F1-0.8709-2EA44F?style=flat-square" alt="Test Macro-F1" />
  <img src="https://img.shields.io/badge/Test%20Accuracy-97.05%25-007ACC?style=flat-square" alt="Test Accuracy" />
  <img src="https://img.shields.io/badge/License-MIT-black?style=flat-square" alt="MIT License" />
</p>

**25,943 held-out test wafers · 0.8709 Macro-F1 · 0.9123 Macro Recall · 1.00 Near-full & 0.98 Edge-Ring Recall**

</div>

---

## Overview

Automated wafer-map inspection helps semiconductor fabs identify process excursions early and protect yield. The public **WM-811K** dataset reflects real fab challenges: nested raw annotations, hundreds of varying wafer grid dimensions, and extreme class imbalance where ~85% of labeled wafers have no defect (`none`).

This repository documents the full workflow—from data cleaning and domain-specific preprocessing to class-weighted training, held-out test evaluation, and confusion-matrix error analysis.

---

## Key Engineering Decisions

| Stage | Design Choice | Why It Matters |
| :--- | :--- | :--- |
| **Data Cleaning** | Unpacked nested `failureType` arrays and dropped unlabeled rows (`172,950` labeled wafers retained across 9 classes) | Raw `LSWMD.pkl` stores string labels inside nested NumPy arrays and contains ~638k unlabeled wafers. |
| **Resizing** | Uniform `64×64` grids via **Nearest-Neighbor interpolation** (`cv2.INTER_NEAREST`) | Wafer pixels represent discrete categories (`0` = background, `1` = pass die, `2` = fail die). Standard bilinear resizing averages `0` and `2` into fake `1`s and blurs thin `Scratch` lines. |
| **Input Encoding** | **3-channel one-hot tensors** `(3, 64, 64)` | Treats background, passing dies, and defective dies as independent categorical channels rather than ordinal pixel intensities. |
| **Data Split** | Stratified **70% / 15% / 15%** (Train / Validation / Test) | Guarantees rare classes like `Near-full` and `Donut` keep identical proportions across every split (`25,943` unseen test wafers). |
| **Imbalance Handling** | **Square-root inverse class weights** in Cross-Entropy Loss + 90° rotations & flips | Full inverse weighting causes unstable false positives; square-root weights lift minority recall without collapsing precision. |
| **Optimization** | **ResNet-18** (from scratch), `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `CosineAnnealingLR`, 12 epochs, batch size `256` | Best checkpoint selected strictly by **Validation Macro-F1** rather than overall accuracy. |

---

## Sample Wafer Defect Patterns

<div align="center">
  <img src="images/wafer_classes_sample.png" alt="Sample wafer maps across all 9 WM-811K classes" width="75%" />
</div>

---

## Test Results (25,943 Held-Out Wafers)

| Metric | Score |
| :--- | :---: |
| **Test Macro-F1** | **0.8709** |
| **Test Macro Recall** | **0.9123** |
| **Test Macro Precision** | **0.8381** |
| **Test Accuracy** | **97.05%** (`25,178 / 25,943`) |
| **Weighted Avg F1** | **0.9717** |

### Per-Class Classification Report

| Defect Class | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| **Center** | 0.8259 | 0.9720 | 0.8930 | 644 |
| **Donut** | 0.8701 | 0.8072 | 0.8375 | 83 |
| **Edge-Loc** | 0.7625 | 0.8986 | 0.8250 | 779 |
| **Edge-Ring** | 0.9701 | 0.9821 | 0.9760 | 1,452 |
| **Loc** | 0.7599 | 0.7866 | 0.7730 | 539 |
| **Near-full** | 0.9167 | 1.0000 | 0.9565 | 22 |
| **Random** | 0.8403 | 0.9308 | 0.8832 | 130 |
| **Scratch** | 0.6024 | 0.8547 | 0.7067 | 179 |
| **none** | 0.9954 | 0.9785 | 0.9868 | 22,115 |

---

## Training Curves & Confusion Matrix

<div align="center">
  <img src="images/training_curves.png" alt="Training loss, validation loss, and validation Macro-F1 curves" width="90%" />
</div>

<br />

<div align="center">
  <img src="images/confusion_matrix.png" alt="Row-normalized WM-811K test confusion matrix" width="75%" />
</div>

---

## Error Analysis

Out of `25,943` test wafers, `765` (`2.95%`) were misclassified. Inspecting the row-normalized confusion matrix highlights four clear behaviors:

1. **Rare-class recall held up:** Despite having only `22` test examples, `Near-full` achieved **1.00 recall (0.9565 F1)**, and `Edge-Ring` reached **0.98 recall (0.9760 F1)**.
2. **`Donut` vs. `Loc` overlap (13%):** `13%` of `Donut` wafers were predicted as `Loc`. Partial rings or thick rings on smaller wafers compress into localized blobs at `64×64`.
3. **`Loc` boundary ambiguity:** `Loc` (`0.79` recall) is the hardest spatial class—`7%` leaked into `none`, `6%` into `Edge-Loc`, and `4%` into `Scratch`, mirroring real geometric overlap between sparse, off-center, and linear clusters.
4. **`Scratch` precision–recall trade-off (`0.60` precision / `0.85` recall):** Weighted loss catches **85%** of true scratches at the expense of extra false alarms on noisy wafers—a practical trade-off in fab inspection where missed defects are costlier than secondary review.

<div align="center">
  <img src="images/error_analysis.png" alt="Sample misclassified test wafers" width="95%" />
</div>

### Planned Improvements
- Increase input resolution to `96×96` or `128×128` to preserve thin `Scratch` lines and small `Donut` inner holes.
- Tune per-class probability thresholds on the validation set to tighten `Scratch` precision without sacrificing recall.
- Experiment with Focal Loss and multi-scale architectures (e.g., ConvNeXt-Tiny / ResNet-34).

---

## Repository Structure

```text
wm811k-wafer-defect-classifier/
├── images/
│   ├── wafer_classes_sample.png   # 9 defect pattern samples (EDA)
│   ├── training_curves.png        # Train/val loss & validation Macro-F1
│   ├── confusion_matrix.png       # Normalized test confusion matrix
│   └── error_analysis.png         # Sample misclassified test wafers
├── wm811k-wafer-defect-classifier.ipynb
├── .gitignore
├── LICENSE
└── README.md
```

---

## How to Reproduce

The raw dataset (`LSWMD.pkl`) exceeds GitHub's file size limit and is excluded from this repository.

1. Download **WM-811K Wafer Map** (`LSWMD.pkl`) from [Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) (or attach it directly inside a Kaggle Notebook).
2. Enable GPU acceleration (**Kaggle GPU T4 x2** or **P100**; ~5–7 minutes total training time).
3. Install dependencies if running locally:
   ```bash
   pip install torch torchvision opencv-python numpy pandas scikit-learn matplotlib seaborn
   ```
4. Update `DATA_PATH` in Cell 2 if running locally, then run Cells 1–10 sequentially.

---

<div align="center">

Built by **[Harkirat Singh](https://github.com/kronos-cyber)** · Licensed under the [MIT License](LICENSE)

</div>
