# Methodology — EEG Alzheimer's Classification

> **This document is the source of truth for model building.**  
> Every implementation step must follow this methodology.  
> Deviations must be documented in `progress-tracker.md` with justification.

---

## 1. Data Splitting (MANDATORY — Fixes leakage)

### Rule
Split **by subject, not by window**. All windows from one subject stay together.

### Procedure
```
1. Shuffle 65 subjects randomly (seed=42)
2. Assign:
     TRAIN:       52 subjects (80%)
     VALIDATION:   7 subjects (10%)   ← model selection / early stopping
     HELD-OUT:     6 subjects (10%)   ← final evaluation ONCE only
3. Never touch HELD-OUT until the very end.
4. Inside TRAIN, use GroupKFold(n_splits=5) with subject_id as groups.
```

### Why
Overlapping windows (50% overlap) create ~62.5% shared signal between adjacent windows. Splitting on windows puts nearly identical data in train and test — inflating metrics. Subject-wise split gives the only honest generalization estimate.

---

## 2. Preprocessing Pipeline (per subject)

Do once per subject, before windowing.

| Step | Implementation | Parameters |
|------|---------------|------------|
| Load | `mne.io.read_raw_eeglab()` | preload=True |
| Re-reference | A1+A2 if both present, else average | — |
| Band-pass | Butterworth IIR order 4 | 0.5–45 Hz |
| Bad segment rejection | 0.5 s windows, std > 17 | Merge adjacent → annotate `BAD_std>17` |
| ASR | `ASR(threshold=20, burst_criterion=0.5)` | Fallback: linear interpolation if ASR fails |
| Filter again | Butterworth IIR order 4 | 0.5–45 Hz (after ASR repairs) |

**Do NOT run ICA in the preprocessing pipeline** — artifact removal happens at the feature level (or skip it if using raw temporal input).

---

## 3. Feature Extraction

### Option A — Filter-Bank Entropy Features (Recommended default)

```
Per subject:
  1. Take 5 s windows with 50% overlap
  2. Per window, per channel:
     Filter bank: Delta(0.5–4), Theta(4–8), Alpha(8–13), Beta(13–30), Gamma(30–45)
     For each band, compute:
       - log(band power)
       - Katz Fractal Dimension
       - Tsallis Entropy (q=2.0)
       - Rényi Entropy (q=0.5)
  3. Total features: 19 channels × 5 bands × 4 features = 380
```

### Option B — Raw Temporal EEG (if using convnet)

```
Per subject:
  1. Take 5 s windows with 50% overlap
  2. Shape: (batch, 19 channels, 2500 timepoints)
  3. Apply directly as input to CNN1D → LSTM
```

### Do NOT use PyWavelets wavelet-packet and call it "TQWT"
- If `tqwt` package is installed and working → use it (document it)
- If `tqwt` is not available → use Option A (filter-bank) instead
- If you must use wavelet-packet → name it correctly: "wavelet-packet with db4", not "TQWT"

---

## 4. Standardization (CRITICAL — Fixes leakage)

```python
# CORRECT — inside CV loop:
for train_subjects, val_subjects in group_kfold.split(X_train_subjects):
    X_train = X_all[train_subjects_indices]
    X_val   = X_all[val_subjects_indices]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit ONLY on train
    X_val_scaled   = scaler.transform(X_val)          # transform only
```

**NEVER** `fit_transform` on all data before splitting.

---

## 5. Model Building

### Primary Model — BiLSTM

| Component | Setting |
|-----------|---------|
| Input | 380 (filter-bank) or raw temporal (19×2500) |
| LSTM layers | 1–2, bidirectional |
| Hidden dim | 64–256 (tune) |
| Dropout | 0.3–0.5 |
| Sequence dim | Use TEMPORAL structure if raw EEG, or remove LSTM if using aggregated features |

**If using filter-bank features (380-dim)**: drop the LSTM. Use an MLP instead. There is no temporal sequence in the feature vector — arranging channels into timesteps is arbitrary.

**If using raw EEG**: keep the LSTM. Shape is `(batch, 19, 2500)` → CNN1D along time → LSTM across channels (this is physically meaningful).

### Baselines (MANDATORY — run all 3)

| Model | Input | Why |
|-------|-------|-----|
| Logistic Regression | PSD band means (5 per channel = 95) | Simplest interpretable baseline |
| SVM (RBF kernel) | Filter-bank features (380) | Non-linear, few params |
| MLP (2 hidden layers) | Filter-bank features (380) | Non-sequential neural net |

If BiLSTM does not significantly beat the best baseline (∆AUC < 0.02), use the simpler model.

### Hyperparameter Tuning

- Use **random search** on the TRAIN set only (inner CV on 52 subjects)
- Evaluate on VALIDATION set (7 subjects)
- Do NOT touch HELD-OUT subjects

| Parameter | Candidates |
|-----------|-----------|
| Hidden dim | [64, 128, 256] |
| Dropout | [0.2, 0.3, 0.4, 0.5] |
| LR | [1e-4, 5e-4, 1e-3] |
| LSTM layers | [1, 2] |
| Weight decay | [0, 1e-5, 1e-4] |

---

## 6. Training

| Setting | Value |
|---------|-------|
| Loss | BCEWithLogitsLoss + pos_weight = ratio of neg/pos class counts |
| Optimizer | Adam |
| Scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Early stopping | Patience=12 (based on validation AUC) |
| Max epochs | 80 |
| Batch size | 64 |
| Augmentation | Mixup α=0.4 (use hard labels for AUC computation) |
| Reproducibility | `torch.use_deterministic_algorithms(True)` + seeds |

### Tracking metrics

| Metric | Labels to use |
|--------|--------------|
| Training loss | Mixup-softened labels (for loss only) |
| Training AUC | **Hard 0/1 labels** — NOT mixup labels |
| Validation AUC | Hard labels |
| Test AUC | Hard labels |

---

## 7. Evaluation Protocol

```
1. Train all models on TRAIN (52 subjects)
2. Select best model by VALIDATION AUC (7 subjects)
3. Run that model ONCE on HELD-OUT (6 subjects)
4. Report: AUC, accuracy, confusion matrix, precision/recall per class
```

### Reporting

Report metrics **with and without** the known leakage fix to show the difference:

| Metric | With old methodology | With new methodology |
|--------|---------------------|---------------------|
| AUC | 0.981 | [actual] |
| Accuracy | 93.7% | [actual] |

---

## 8. Reproducibility Requirements

- [ ] `requirements.txt` with exact versions (`pip freeze`)
- [ ] All random seeds set (Python, NumPy, PyTorch, CUDA)
- [ ] `torch.use_deterministic_algorithms(True)` enabled
- [ ] All results saved to `results/` and committed to repo
- [ ] No hardcoded paths — use `argparse` or config variables at top of file
- [ ] Every script runnable from fresh environment with `pip install -r requirements.txt`

---

## Checklist — Before Declaring Done

- [ ] Subject-wise split, not window-wise
- [ ] StandardScaler fit on train only, inside CV loop
- [ ] Feature extraction uses real TQWT or filter-bank (not fake TQWT)
- [ ] Held-out test set untouched until final evaluation
- [ ] At least 3 baselines run and compared
- [ ] Training AUC computed on hard labels, not mixup outputs
- [ ] Hyperparameters tuned on validation set, not test set
- [ ] `requirements.txt` exists and is tested on fresh environment
- [ ] All results saved and committed
