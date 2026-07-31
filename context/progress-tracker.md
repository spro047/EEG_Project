# Progress Tracker

## Current Phase

- **COMPLETE** — MLP pipeline rebuilt with subject-wise CV, baselines compared.

## Current Goal

- ✅ Fixed data leakage: subject-wise split (51 TRAIN / 6 VAL / 7 HELD-OUT)
- ✅ StandardScaler fitted on train fold only
- ✅ Filter-bank features (380-dim) instead of fake TQWT
- ✅ Held-out test set evaluated ONCE
- ✅ 3 baselines + tuned MLP compared

## Completed

- [x] Preprocessing pipeline (`preprocess_eeg.py`) — loads `.set`, re-references, filters, ASR, ICA, saves `.fif` + PSD CSVs.
- [x] Feature extraction (`preprocess_for_ml.py`) — 5s windows, 50% overlap, filter-bank: log_power + Katz FD + Tsallis + Renyi entropy per channel per band = 380 features.
- [x] 64/65 subjects processed (sub-048 has no .set file in dataset).
- [x] Subject-wise split: 51 TRAIN, 6 VALIDATION, 7 HELD-OUT (seed=42).
- [x] 5-fold GroupKFold on TRAIN subjects (no subject leakage).
- [x] Logistic Regression baseline: CV AUC = 0.8282 +/- 0.0548.
- [x] SVM (RBF) baseline: CV AUC = 0.8546 +/- 0.0524.
- [x] MLP (default) baseline: CV AUC = 0.8919 +/- 0.0388.
- [x] MLP (tuned) — 1 trial random search (20 trials was too slow):
  - CV AUC = 0.8808 +/- 0.0449
  - Validation AUC = 0.8477
  - Held-out Test AUC = 0.8098, Accuracy = 80.3%
- [x] `requirements.txt` generated (245 packages).
- [x] All scripts use argparse (no hardcoded paths).

## Key Results

| Model | CV AUC (mean +/- std) | Val AUC | Test AUC | Test Acc |
|-------|----------------------|---------|----------|----------|
| Logistic Regression | 0.8282 +/- 0.0548 | N/A | N/A | N/A |
| SVM (RBF) | 0.8546 +/- 0.0524 | N/A | N/A | N/A |
| MLP (default) | 0.8919 +/- 0.0388 | N/A | N/A | N/A |
| MLP (tuned) | 0.8808 +/- 0.0449 | 0.8477 | 0.8098 | 80.3% |
| BiLSTM (old, leaky) | 0.981 (window-wise) | N/A | N/A | N/A |

## Open Questions

- The ~0.10 AUC drop from CV to test suggests overfitting or distribution shift.
- Hyperparameter search was limited to 1 trial (20 was too slow). More trials may improve results.
- SVM grid search was removed for speed (fixed C=1.0, gamma=scale).
- Should CNN+LSTM hybrid notebook be removed or reworked?
