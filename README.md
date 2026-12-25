# NeuroFusion-BCI: Multi-Domain Motor Imagery EEG Classification

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Publication
- IEEE Xplore: [Classification of Motor Imagery-Based EEG Signals Using Hybrid Deep Learning Architecture With Multi-Domain Features](https://ieeexplore.ieee.org/document/11599979)

> **Reproducibility & Methodology Note:** The initial prototype notebook used a Colab-local CSV path with a dummy-data fallback and split overlapping sliding windows randomly across train/test sets (causing window-level leakage). This repository now provides a **clean, leak-free, fully reproducible implementation** on the official **BCI Competition IV Dataset 2a (`BNCI2014_001`)** — **9 subjects, 2 sessions recorded on separate days (`T` for train/val, `E` strictly held out for testing), 5,184 real 4-class MI trials** — keeping the paper's exact core pipeline intact.

---

## Overview

NeuroFusion-BCI decodes **4-class Motor Imagery EEG** (*Left Hand, Right Hand, Both Feet, Tongue*) using multi-domain signal features paired with a **hybrid BiGRU + 1D CNN** architecture:

1. **Preprocessing (`src/data.py`):**
   - Official Graz University of Technology `.mat` files (`A01T..A09T`, `A01E..A09E`), auto-downloaded into `data/raw/`.
   - 22 EEG channels (10–20 sensorimotor montage; 3 EOG channels excluded) at `250 Hz`.
   - Zero-phase 4th-order Butterworth **7–30 Hz band-pass filter** applied continuously *per run* before epoching (eliminates edge artifacts).
   - **3.0-second MI epochs** (`t = 2.5–5.5 s` relative to trial onset; `750` samples).
   - Unsupervised **Euclidean Alignment (EA)** per `(subject, session)` to reduce day-to-day impedance/covariance shift (uses **no class labels**; improves classical `CSP+LDA` by **+6.9%** across sessions).

2. **Multi-Domain Feature Extraction (`src/features.py`):**
   - Each **trial remains one atomic sample** (never split across train/val/test).
   - Sliced into overlapping `0.5 s` windows (`window_size = 125`, `stride = 25` → `T = 26` temporal steps per trial) with features computed **independently per window**:
     - **Hjorth Parameters:** log-Activity (preserves power after alignment), Mobility, Complexity.
     - **Complexity Measures:** Higuchi Fractal Dimension (exact `1/k` scaling, `k_max = 10`), Petrosian Fractal Dimension, band-limited (`7–30 Hz`) Welch Spectral Entropy.
     - **Fusion:** Early concatenation (exact paper baseline) **and** validation-weighted Late Fusion Ensemble (weights fitted strictly on `Session T` validation set).

3. **Hybrid Deep Learning Architecture (`src/model.py`):**
   - `Input (26 × D)` → `GaussianNoise` → `SpatialDropout1D`
   - `Bidirectional GRU (64 units/dir, return_sequences=True, L2)` → `BatchNorm` → `SpatialDropout1D`
   - `Conv1D (64 filters, kernel=5, ReLU, same, L2)` → `BatchNorm`
   - `Concat(GlobalAveragePooling1D, GlobalMaxPooling1D)`
   - `Dense (64, ReLU, L2)` → `BatchNorm` → `Dropout (0.4)` → `Softmax (4)`

4. **Strict Leak-Free Evaluation:**
   - **Validation set** is a stratified `15%` split drawn **strictly from `Session T`** (`2,203` train / `389` val).
   - **Test set** is **100% unseen `Session E`** (`2,592` trials, `648` per class, recorded on a different day).
   - Benchmarked against classical **CSP+LDA (`7–30 Hz`)** and **6-band FBCSP+LDA** on the exact same `T → E` splits.

---

## Verified Results (BCI Competition IV-2a, Unseen Session `E`, `n = 2,592`)

### 1. Pooled Cross-Session (Single Model Across All 9 Subjects)

| Model | Test Accuracy | Macro F1 | Cohen's Kappa |
| :--- | :---: | :---: | :---: |
| Complexity — BiGRU-Conv1D (`HFD + PFD + SE`) | `44.91%` | `0.4453` | `0.2654` |
| *CSP+LDA Baseline (`7–30 Hz`)* | `55.67%` | `0.5570` | `0.4090` |
| Fusion Early Concat — BiGRU-Conv1D | `56.06%` | `0.5584` | `0.4141` |
| Hjorth — BiGRU-Conv1D (`Act + Mob + Comp`) | `58.60%` | `0.5857` | `0.4480` |
| **Fusion Late Ensemble (`Hjorth + Complexity`)** | **`58.60%`** | **`0.5857`** | **`0.4480`** |
| *FBCSP+LDA Baseline (6-band)* | `58.72%` | `0.5877` | `0.4496` |

### 2. Subject-Adapted Cross-Session (Pretrained on `T`, Fine-Tuned Strictly on Target Subject's `T` → Unseen `E`)

| Model | Test Accuracy | Mean ± Std (9 Subj) | Macro F1 | Cohen's Kappa |
| :--- | :---: | :---: | :---: | :---: |
| Complexity (Adapted) | `52.20%` | `52.20% ± 14.81%` | `0.5201` | `0.3627` |
| Fusion Early Concat (Adapted) | `63.46%` | `63.46% ± 13.92%` | `0.6342` | `0.5129` |
| Hjorth (Adapted) | `65.20%` | `65.20% ± 13.70%` | `0.6523` | `0.5360` |
| **Fusion Late Ensemble (Adapted, w=0.877/0.123)** | **`65.55%`** | **`65.55% ± 13.74%`** | **`0.6557`** | **`0.5406`** |
| *CSP+LDA Within-Subject Baseline (`7–30 Hz`)* | `69.56%` | `69.56% ± 14.86%` | `0.6957` | `0.5941` |
| *FBCSP+LDA Within-Subject Baseline (6-band)* | `73.69%` | `73.69% ± 14.16%` | `0.7362` | `0.6492` |

> **Key engineering insight:** Naive early concatenation (`Fusion Early`) drops `-1.7%` to `-2.5%` below standalone `Hjorth` because the 66 noisier Complexity features dilute the 66 stronger Hjorth features inside the BiGRU input gate. **Validation-weighted Late Fusion** lets each domain learn its own temporal representation cleanly and outperforms both standalone branches (`65.55%` vs `65.20%` Hjorth and `52.20%` Complexity; top subjects: `S09 = 80.2%`, `S03 = 78.8%`, `S01 = 76.4%`, `S08 = 75.7%`, `S07 = 72.6%`). Note: adding the Early Fusion branch as a 3-way validation-weighted ensemble reaches `58.95%` pooled / `66.24%` adapted (logged in experiment output; `summary_table.csv` records the primary 2-branch ablation).

### Visualizations

<p align="center">
  <img src="results/metrics_comparison.png" alt="Subject-Adapted Model Comparison" width="49%" />
  <img src="results/metrics_comparison_pooled.png" alt="Pooled Model Comparison" width="49%" />
</p>

<p align="center">
  <img src="results/confusion_matrices.png" alt="Confusion Matrices on Unseen Session E" width="100%" />
</p>

<p align="center">
  <img src="results/per_subject_accuracy.png" alt="Per-Subject Accuracy on Unseen Session E" width="90%" />
</p>

---

## Project Structure

```text
├── data/                        # Auto-downloaded BCI-IV 2a .mat files & feature cache (gitignored)
├── models/                      # Saved pooled Keras models & train-fitted scalers (gitignored)
├── results/                     # Verified metrics JSON/CSV, predictions, and figures
│   ├── metrics.json
│   ├── summary_table.csv
│   ├── predictions.npz
│   ├── metrics_comparison.png
│   ├── metrics_comparison_pooled.png
│   ├── confusion_matrices.png
│   ├── cm_fusion_best.png
│   └── per_subject_accuracy.png
├── src/
│   ├── __init__.py
│   ├── data.py                  # Official BCI-IV 2a downloader, continuous filtering, EA, z-scoring
│   ├── features.py              # Vectorized Hjorth, Higuchi FD (1/k fixed), PFD, Spectral Entropy
│   ├── model.py                 # BiGRU-Conv1D architecture + CSP+LDA & FBCSP+LDA baselines
│   └── utils.py                 # Seeding, metrics, and plotting helpers
├── train.py                     # End-to-end training, adaptation, ensembling, and plotting CLI
├── evaluate.py                  # Reproduce all evaluation metrics from saved predictions/models
├── NeuroFusion-BCI.ipynb        # Clean, reproducible notebook mirroring src/
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
└── README.md
```

---

## Quickstart

```bash
# 1. Clone repository
git clone https://github.com/Saurabhkg03/NeuroFusion-BCI.git
cd NeuroFusion-BCI

# 2. Install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Train & evaluate end-to-end (auto-downloads official BCI-IV 2a data)
python train.py

# 4. Reproduce metrics from saved predictions or .keras models
python evaluate.py
python evaluate.py --from-models
```

Optional flags for `train.py`:
- `--no-ea` — disable Euclidean Alignment (for ablation)
- `--skip-adapt` — run pooled `Session T → E` only
- `--gru-units`, `--epochs`, `--ft-epochs`, `--lr`, `--ft-lr`, `--seed`

---

## Author

**Saurabh Gaikwad**
- Portfolio: [saurabhgaikwad.in](https://saurabhgaikwad.in/)
- LinkedIn: [saurabh-gaikwad-605a70228](https://www.linkedin.com/in/saurabh-gaikwad-605a70228/)
- GitHub: [@Saurabhkg03](https://github.com/Saurabhkg03)

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
