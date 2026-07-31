# Implementation Plan — EEG Alzheimer's Classifier

> This document defines **what** will be built, **in what order**, and **how each step is verified**.  
> The user reviews this plan before any implementation begins.

---

## Overview

Build an honest, reproducible MLP-based classifier for Alzheimer's vs Control from EEG data, following the `Methodology.md` spec. This replaces the old BiLSTM notebook which had data leakage (window-wise CV), wrong scaler position, fake TQWT, and no held-out test set.

---

## Phase 0 — Environment & Setup

### Step 0.1 — Create fresh environment
```
python -m venv venv
.\venv\Scripts\Activate
pip install numpy pandas mne matplotlib scipy scikit-learn torch pywavelets
```

### Step 0.2 — Verify dataset exists
Check that `.set` files are present in `March_Paper_data/dataset/`.  
Dont use the FTD patients , only follow the label.csv
Check `derivatives/labels.csv` for subject labels.

### Step 0.3 — Create directory structure
```
models/              ← saved model weights
results/             ← evaluation results (metrics, plots)
features/            ← extracted feature cache
```

### Verification
- `python -c "import mne, torch, sklearn; print('OK')"` passes
- Directory structure created

---

## Phase 1 — Preprocessing Script

### Step 1.1 — Create `preprocess_for_ml.py`

A new script (not modifying `preprocess_eeg.py`) that:

1. Accepts `--data_root` and `--out_root` as arguments (no hardcoded paths)
2. For each subject in `labels.csv`:
   - Load `.set` file via `mne.io.read_raw_eeglab`
   - Band-pass 0.5–45 Hz (Butterworth IIR order 4)
   - Segment into 5 s windows with 50% overlap
   - Compute filter-bank features per window per channel:
     - Delta (0.5–4 Hz), Theta (4–8 Hz), Alpha (8–13 Hz), Beta (13–30 Hz), Gamma (30–45 Hz)
     - For each band: log(power), Katz FD, Tsallis entropy (q=2.0), Rényi entropy (q=0.5)
3. Save output as one `.npz` per subject under `features/{subject_id}.npz`
   - Contains: `X` (windows × 380), `y` (0/1 label), `subject_id`

### Feature vector structure (per window)

```
19 channels × 5 bands × 4 features = 380 features
```

Feature order: for each channel [Fp1, Fp2, ..., O2], for each band [Delta, Theta, Alpha, Beta, Gamma]: [log_power, katz_fd, tsallis, renyi].

### Verification
- Script runs on 3 subjects: produces `.npz` files
- Feature shape = (n_windows, 380) per subject
- y values match labels.csv

---

## Phase 2 — Data Splitting

### Step 2.1 — Subject-wise 80/10/10 split

Create `scripts/split_data.py` (or a notebook cell) that:

1. Loads all subject IDs from `labels.csv`
2. Shuffles with `random_state=42`
3. Assigns:
   - 52 subjects → TRAIN
   - 7 subjects → VALIDATION
   - 6 subjects → HELD-OUT
4. Saves split indices to `results/split_indices.json`

### Step 2.2 — GroupKFold inside TRAIN

On the 52 train subjects, create 5-fold GroupKFold splits with `subject_id` as groups.

```python
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)
# groups = subject_id array (52 unique values)
```

### Verification
- No subject appears in both train and validation/test
- Class proportions preserved across splits
- Split saved to disk

---

## Phase 3 — Baselines

### Step 3.1 — Logistic Regression

File: `scripts/baseline_logreg.py`

| Setting | Value |
|---------|-------|
| Input   | PSD band means (95 features: 19 channels × 5 bands) |
| CV      | GroupKFold 5-fold (subject-wise) |
| Scaler  | StandardScaler, fit on train only |
| C       | 1.0 (default) |
| max_iter| 1000 |

Output: per-fold AUC, mean AUC, saved to `results/logreg/`.

### Step 3.2 — SVM (RBF)

File: `scripts/baseline_svm.py`

| Setting | Value |
|---------|-------|
| Input   | Full filter-bank features (380) |
| CV      | GroupKFold 5-fold (subject-wise) |
| Scaler  | StandardScaler, fit on train only |
| Kernel  | RBF |
| C       | [0.1, 1, 10] |
| gamma   | [scale, auto] |
| Tuning  | Grid search on inner train fold |

Output: per-fold AUC, best params, mean AUC → `results/svm/`.

### Step 3.3 — MLP

File: `scripts/baseline_mlp.py`

Architecture:

```
Input (380)
  → Linear(380 → 256) → ReLU → Dropout(0.3)
  → Linear(256 → 128) → ReLU → Dropout(0.3)
  → Linear(128 → 1) → Sigmoid
```

| Setting | Value |
|---------|-------|
| Input | Full filter-bank features (380) |
| CV | GroupKFold 5-fold (subject-wise) |
| Scaler | StandardScaler, fit on train only |
| Optimizer | Adam, LR=1e-3 |
| Loss | BCEWithLogitsLoss + pos_weight |
| Epochs | 30 (early stopping patience=10) |
| Batch size | 64 |

Output: per-fold AUC, mean AUC, saved model weights → `results/mlp/`.

### Verification
- All 3 baselines produce AUC scores
- Baseline with best mean AUC identified
- No data leakage (subject-wise CV confirmed)

---

## Phase 4 — Main Model (MLP with tuning)

### Step 4.1 — Hyperparameter search

Random search over:

| Parameter | Candidates |
|-----------|-----------|
| Hidden layer 1 dim | [128, 256, 512] |
| Hidden layer 2 dim | [64, 128, 256] |
| Dropout | [0.2, 0.3, 0.4, 0.5] |
| LR | [1e-4, 3e-4, 1e-3] |
| Weight decay | [0, 1e-5, 1e-4] |
| Batch size | [32, 64] |

- 20 random combinations
- Each evaluated with 5-fold GroupKFold on TRAIN (52 subjects)
- Best combination selected by mean validation AUC

### Step 4.2 — Final training

Train best model on ALL 52 TRAIN subjects with best hyperparameters.

### Step 4.3 — Validation evaluation

Run on 7 VALIDATION subjects once.  
If AUC on validation is < 0.03 from CV estimate → proceed.  
If worse → diagnose (overfitting? split issue?).

### Step 4.4 — Held-out test

Run best model ONCE on 6 HELD-OUT subjects.  
Report: AUC, accuracy, confusion matrix, precision/recall/F1 per class.

**No going back to tune after this step.**

### Verification
- Hyperparameter search results logged
- Final model weights saved to `models/mlp_best.pt`
- Test metrics reported

---

## Phase 5 — Result Comparison

### Step 5.1 — Build comparison table

| Model | Val AUC (mean ± std) | Test AUC |
|-------|---------------------|----------|
| Logistic Regression | [value] | [value] |
| SVM (RBF) | [value] | [value] |
| MLP (default) | [value] | [value] |
| MLP (tuned) | [value] | [value] |
| BiLSTM (old, for reference) | 0.981 (leaky) | N/A |

### Step 5.2 — Select final model

- If MLP (tuned) has highest test AUC → it's the final model
- If SVM or Logistic Regression matches it (∆ < 0.02) → pick the simpler one
- Final model name and weights documented

---

## Phase 6 — Reproducibility

### Step 6.1 — Generate requirements.txt

```powershell
pip freeze > requirements.txt
```

### Step 6.2 — Commit results

```powershell
git add results/ models/ features/ requirements.txt
git commit -m "Complete ML pipeline: preprocessing → baselines → tuned MLP → results"
```

### Step 6.3 — Verify from scratch

```
python -m venv test_venv
.\test_venv\Scripts\Activate
pip install -r requirements.txt
python preprocess_for_ml.py --data_root ./March_Paper_data/dataset --out_root ./features
python scripts/evaluate_all.py  # runs all models, outputs comparison table
```

---

## Summary — File Map

| File | Purpose |
|------|---------|
| `preprocess_for_ml.py` | Preprocessing + feature extraction (argparse, no hardcoded paths) |
| `scripts/split_data.py` | Subject-wise 80/10/10 split + GroupKFold indices |
| `scripts/baseline_logreg.py` | Logistic Regression baseline |
| `scripts/baseline_svm.py` | SVM RBF baseline |
| `scripts/baseline_mlp.py` | Default MLP baseline |
| `scripts/train_mlp.py` | Hyperparameter search + final training |
| `scripts/evaluate_all.py` | Run all models + produce comparison table |
| `requirements.txt` | Exact dependency versions |
| `context/Methodology.md` | Methodological rules (source of truth) |
| `context/Implementation Plan.md` | This file |
