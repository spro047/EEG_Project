# EEG Alzheimer's Detection Pipeline

## Overview

A single-purpose research pipeline that preprocesses raw scalp EEG recordings (`.set` files from OpenNeuro ds004504) and trains deep learning classifiers to distinguish Alzheimer's disease patients from healthy controls. The preprocessing chain uses MNE-Python for artifact rejection (ASR, ICA), and the classification uses a BiLSTM with TQWT/wavelet-packet entropy features. All code is local-only with hardcoded paths.

## Goals

1. Preprocess 65+ EEG recordings through a standardized cleaning pipeline (filtering, artifact rejection, ICA)
2. Extract discriminative features (TQWT subband entropies, fractal dimension, kurtosis) from 5 s windows
3. Train a BiLSTM classifier achieving >90% accuracy for Alzheimer's vs Control classification
4. Document results through confusion matrices, ROC curves, and per-channel analysis

## Core Pipeline Flow

1. Raw `.set` files loaded via MNE (`mne.io.read_raw_eeglab`) from BIDS layout
2. Band-pass filtered 0.5–45 Hz (IIR Butterworth, order 4)
3. Bad segment rejection (0.5 s windows, std > 17 threshold)
4. ASR artifact repair (fallback: linear interpolation)
5. ICA (FastICA, 19 components, random_state=42)
6. Auto-detect artifact ICs (Fp1/Fp2 correlation for eye blinks, F7/F8/T7/T8 for jaw)
7. PSD extraction (Welch, n_fft=1024) → Delta/Theta/Alpha/Beta/Gamma band means
8. Feature extraction: TQWT-wavelet packet subbands → entropy + fractal features (5 s windows, 50% overlap)
9. BiLSTM classification with 10-fold stratified cross-validation

## Features

### Preprocessing

- Automated batch processing of all subjects in BIDS directory
- Re-referencing (A1+A2 or average)
- ASR with linear interpolation fallback
- Blind ICA artifact rejection (no manual labeling)

### Classification

- PyTorch BiLSTM with bidirectional LSTM + fully-connected head
- Mixup augmentation (α=0.4) for regularization
- Class-weighted loss (`BCEWithLogitsLoss` with `pos_weight`)
- Early stopping (patience=12) + ReduceLROnPlateau scheduler
- 10-fold stratified cross-validation

## Scope

### In Scope

- EEG preprocessing pipeline (standardized cleaning)
- TQWT-based feature extraction with entropy/fractal features
- BiLSTM binary classifier for Alzheimer's detection
- Cross-validated evaluation (AUC, accuracy, confusion matrix)

### Out of Scope

- Real-time or clinical deployment
- Web application or API
- Multi-class classification (Frontotemporal Dementia not included in modeling)
- Data augmentation beyond mixup
- Hyperparameter search (architecture is fixed)
- Subject-independent generalization testing
- Comparison with other model architectures (no baseline benchmarks)

## Success Criteria

1. Preprocessing pipeline runs end-to-end on all available `.set` files without errors
2. BiLSTM achieves AUC > 0.95 on 10-fold cross-validation
3. All results are saved as CSVs/plots and stored in `results_bilstm/`
