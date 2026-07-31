# EEG Project — Agent Guide

## What this repo does

Single-purpose EEG preprocessing pipeline. Cleans raw `.set` (EEGLAB) files → outputs `.fif` + PSD feature CSVs (Delta/Theta/Alpha/Beta/Gamma bands) for downstream ML.

## Data source

- **OpenNeuro ds004504** — Miltiadous et al. 2023 (Alzheimer's, Frontotemporal Dementia, Healthy).
- BIDS layout expected: `BIDS_ROOT/sub-*/eeg/*.set`.
- **Labels** (`derivatives/labels.csv`): `A` = Alzheimer's, `C` = Control.

## Pipeline (preprocess_eeg.py)

1. Load `.set` via `mne.io.read_raw_eeglab`
2. Re-reference: A1+A2 if both present, else average
3. Band-pass IIR Butterworth 0.5–45 Hz
4. Reject 0.5 s windows with std > 17 (merged adjacent → `BAD_std>17` annotations)
5. ASR repair (threshold=20, burst=0.5); fallback linear interpolation of bad segments ≤ 5 s
6. FastICA (n_components=min(19, n_chs), random_state=42)
7. Auto-detect artifact ICs by correlation with Fp1/Fp2 (eye, |r|>0.4) and F7/F8/T7/T8 (jaw, |r|>0.35); fallback kurtosis > 10
8. PSD via Welch (n_fft=1024, fmin=0.5, fmax=45) → per-channel band means per subject

Outputs: `derivatives/fif/{subj}_task-eyesclosed_preprocessed_raw.fif` and `derivatives/PSD/{orig,clean}/{subj}_PSD_{orig,clean}.csv`.

## Critical gotchas

- **`venv_eeg/` is broken** — stale Python path, cannot activate. Create a fresh venv and `pip install numpy pandas mne matplotlib scipy`.
- **No `requirements.txt` or `pyproject.toml`** — deps only in imports and README.
- **All scripts contain hardcoded absolute paths** for user `sanja`'s machine. Update `BIDS_ROOT` in `preprocess_eeg.py` and file paths in `compare_eeg.py` / `Visual_Diff.py` before they will run.
- **No tests, no CI, no linter/formatter config** — 2 commits total.
- **Data files** (`.fif`, `.set`, `.edf`, `.fdt`) are in `.gitignore` — not in the repo clone.
- `compare_eeg.py` and `Visual_Diff.py` are one-off visualization scripts with hardcoded subject/file references — not reusable without editing.
- **`preprocess_eeg.py` suppresses all warnings** via `warnings.filterwarnings("ignore")` — MNE messages about data quality are hidden.

## Running

```powershell
python -m venv venv
.\venv\Scripts\Activate
pip install numpy pandas mne matplotlib scipy
# Edit BIDS_ROOT in preprocess_eeg.py first
python preprocess_eeg.py
# Visualize (edit paths in the scripts first)
python compare_eeg.py
python Visual_Diff.py
```

Output layout inside `BIDS_ROOT/derivatives/`:
```
fif/         # cleaned .fif files
PSD/orig/    # PSD before ICA cleaning
PSD/clean/   # PSD after ICA cleaning
```
