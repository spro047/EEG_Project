# Architecture Context

## Stack

| Layer               | Technology                           | Role                                      |
| ------------------- | ------------------------------------ | ----------------------------------------- |
| Preprocessing       | Python + MNE-Python                  | Load `.set` → filter → ASR → ICA → PSD   |
| Feature extraction  | SciPy (Welch, butter) + PyWavelets  | TQWT/wavelet-packet + entropy features    |
| Modeling            | PyTorch + scikit-learn               | BiLSTM classifier, 10-fold CV             |
| Data format out     | CSV + `.fif`                         | PSD band means + cleaned raw EEG          |
| Viz                 | Matplotlib + Seaborn                 | Topomaps, ROC curves, confusion matrices  |

## System Boundaries

- `preprocess_eeg.py` — Main preprocessing pipeline: BIDS → filtered/cleaned `.fif` + PSD CSVs
- `compare_eeg.py` — One-off visualization: topomap before/after for a single subject
- `Visual_Diff.py` — One-off band-power comparison between two subjects
- `EEG_BILSTM(GPU).ipynb` — TQWT feature extraction + BiLSTM classifier (10-fold CV)
- `EEG_CNN_LSTM_HYBRID(GPU).ipynb` — CNN+LSTM hybrid (did not converge — AUC ~0.5)
- `EEG_BILSTM_EDA.ipynb` — EDA on saved BiLSTM results (reads `results_bilstm/cv_results.pkl`)
- `March_Paper_data/dataset/` — Raw `.set` EEG files (OpenNeuro ds004504)
- `derivatives/` — All pipeline outputs: `.fif` files + PSD CSVs + labels

## Storage Model

- **File System (BIDS layout)**: Raw EEG `.set` + `.fdt` files in `March_Paper_data/dataset/`
- **File System (outputs)**: Preprocessed `.fif` in `derivatives/fif/`, PSD CSVs in `derivatives/PSD/`
- **Flat files**: Labels in `derivatives/labels.csv`, metadata in `labels.xlsx`
- **No database** — everything is file-based

## Auth and Access Model

- No authentication. Local development only.
- Data source is public OpenNeuro dataset (CC0 license).

## Invariants

1. All scripts contain hardcoded absolute paths — editing is required before running on any machine besides the original `sanja` machine.
2. The virtual environment `venv_eeg/` is broken (stale Python path) and cannot be used — must create fresh.
3. Preprocessing always writes to `BIDS_ROOT/derivatives/{fif,PSD/orig,PSD/clean}`.
4. Notebooks expect raw `.set` files at the hardcoded `datasetPath`.
5. No test suite, no CI — changes must be manually verified.
