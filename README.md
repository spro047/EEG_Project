# EEG Signal Preprocessing and Analysis Pipeline

This repository contains a comprehensive, automated pipeline for processing raw Electroencephalography (EEG) data using Python. It translates raw `.set` (EEGLAB) files into thoroughly cleaned `.fif` files while automatically computing Power Spectral Density (PSD) values for various brainwave frequency bands. 

## 🧠 Project Description
The core script (`preprocess_eeg.py`) executes a series of state-of-the-art artifact rejection and signal cleaning techniques via the `mne` library:
1. **Re-referencing & Filtering:** Averages references (or uses A1/A2) followed by a 0.5–45 Hz bandpass IIR Butterworth filter.
2. **Extreme Threshold Rejection:** Dynamically sweeps memory windows (0.5s segments) to mark intervals with excessive standard deviation (> 17) as bad.
3. **Artifact Subspace Reconstruction (ASR):** Fallback linear interpolation or ASR to repair heavily contaminated segments.
4. **Independent Component Analysis (ICA):** Computes FastICA and algorithmically isolates eye-blink/movement artifacts (correlated with frontal electrodes like Fp1/Fp2) and jaw-clench artifacts (correlated with temporal channels). 
5. **Feature Extraction:** Extracts the PSD means localized to the Delta, Theta, Alpha, Beta, and Gamma frequency bands and exports them for downstream Machine Learning models.

Additionally, visualization scripts (`compare_eeg.py`, `Visual_Diff.py`) are provided to generate topomaps and frequency-domain comparisons confirming signal clarity post-preprocessing.

## 🚀 How to Run the Code

### 1. Requirements
Ensure you have the required libraries installed in your Python environment:
```bash
pip install numpy pandas mne matplotlib matplotlib-inline
```

### 2. Configuration
Open `preprocess_eeg.py` and modify the `BIDS_ROOT` variable at the top of the file to point to your dataset directory (where your subjects' `.set` files are stored).

### 3. Execution
To run the automated cleaning and extraction pipeline on your data:
```bash
python preprocess_eeg.py
```
*Outputs will be saved in a new `derivatives/` folder containing the clean `.fif` files and the `.csv` tables of PSD band features.*

To visualize the before and after processing topographic mappings for a specific subject:
```bash
python compare_eeg.py
```

## ⚠️ Challenges Faced

During the development and execution of this architecture, several key challenges were addressed:
* **Handling Massive Data Volumes:** Raw EEG datasets scale to gigabytes quickly (e.g., each `.set` file being 50MB+). This required writing a strict `.gitignore` implementation and handling memory efficiently using generator-like segmented processing.
* **Automating ICA Selection:** Instead of manually reviewing Independent Components to spot blinks and ECG artifacts, the pipeline had to be designed mathematically. We mapped proxy coordinates (correlating IC sources directly with Fp1/Fp2 for eye movements and F7/T7 for jaw movements) to autonomously blind these artifacts without human intervention.
* **Variability in Sensor Montages:** Datasets lacking standard `10-20` mapping layouts required dynamic dimension matching and automatic `standard_1020` coordinate assignments when projecting to Topomaps.
* **Aggressive Data Loss:** Standard hard-thresholding resulted in losing too many continuous seconds of recordings. We mitigated this by introducing ASR matrix repairs and localized 0.5s localized interpolation before outright data rejection.

---
*Note: Large raw EEG dataset files (`*.fif`, `*.set`, `*.edf`) are explicitly untracked via `.gitignore` to preserve repository lightweight functionality.*
