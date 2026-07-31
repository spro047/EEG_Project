"""
preprocess_for_ml.py  EEG preprocessing + filter-bank feature extraction
======================================================================

Usage:
    .\venv\Scripts\python preprocess_for_ml.py
        --data_root March_Paper_data/dataset
        --labels_csv derivatives/labels.csv
        --out_root features

Output: one .npz per subject under <out_root>/
    X : (n_windows, 380)  filter-bank features
    y : (n_windows,)  0=Control, 1=Alzheimer's
    subject_id : str
"""

import argparse, os, warnings
import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, filtfilt, welch
from scipy.stats import kurtosis

warnings.filterwarnings("ignore")

#  EEG bands 
BANDS = {
    "Delta":  (0.5, 4),
    "Theta":  (4, 8),
    "Alpha":  (8, 13),
    "Beta":   (13, 30),
    "Gamma":  (30, 45),
}
BAND_NAMES = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]

#  Window parameters 
SEG_SEC = 5          # window length in seconds
OVERLAP = 0.5        # 50% overlap
N_CHANNELS = 19       # expected number of EEG channels

#  Entropy / complexity helpers 

def shannon_entropy(x, bins=100):
    p, _ = np.histogram(x, bins=bins, density=True)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def tsallis_entropy(x, q=2.0, bins=100):
    p, _ = np.histogram(x, bins=bins, density=True)
    p = p[p > 0]
    if q == 1.0:
        return -np.sum(p * np.log(p))
    return (1.0 - np.sum(p ** q)) / (q - 1.0)

def renyi_entropy(x, q=0.5, bins=100):
    p, _ = np.histogram(x, bins=bins, density=True)
    p = p[p > 0]
    return (1.0 / (1.0 - q)) * np.log(np.sum(p ** q))

def katz_fd(x):
    x = np.asarray(x)
    n = len(x)
    if n < 2:
        return 0.0
    L = np.sum(np.sqrt(1 + np.diff(x) ** 2))
    d = np.max(np.sqrt((np.arange(n)) ** 2 + (x - x[0]) ** 2))
    if L == 0 or d == 0:
        return 0.0
    return np.log10(n) / (np.log10(n) + np.log10(d / L))


#  Band-pass filter 

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a

def apply_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, data, axis=-1)


#  Per-window feature extraction 

def extract_window_features(epoch, fs):
    """
    epoch : (n_channels, n_samples)  one 5 s window
    returns : (380,) feature vector
    """
    feats = []
    for ch in range(epoch.shape[0]):
        sig = epoch[ch]
        for band_name in BAND_NAMES:
            fmin, fmax = BANDS[band_name]
            # Filter to band
            filtered = apply_filter(sig, fmin, fmax, fs)
            # Band power (log)
            power = np.mean(filtered ** 2)
            log_power = np.log(power + 1e-12)
            # Entropy / complexity features on the band-limited signal
            fd = katz_fd(filtered)
            ts = tsallis_entropy(filtered, q=2.0)
            re = renyi_entropy(filtered, q=0.5)
            feats.extend([log_power, fd, ts, re])
    return np.array(feats, dtype=np.float32)


#  Main 

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess EEG and extract filter-bank features"
    )
    parser.add_argument("--data_root", required=True,
                        help="Path to folder containing sub-XXX folders with .set files")
    parser.add_argument("--labels_csv", required=True,
                        help="Path to labels.csv (columns: subject, label)")
    parser.add_argument("--out_root", required=True,
                        help="Output directory for .npz feature files")
    args = parser.parse_args()

    os.makedirs(args.out_root, exist_ok=True)

    # Load labels
    labels_df = pd.read_csv(args.labels_csv, sep="\t")
    label_map = {}
    for _, row in labels_df.iterrows():
        sid = str(row["subject"]).strip()
        lab = str(row["label"]).strip().upper()
        if lab == "A":
            label_map[sid] = 1
        elif lab == "C":
            label_map[sid] = 0
        else:
            label_map[sid] = int(lab) if lab in ("0", "1") else None

    # Find all .set files in BIDS-like structure
    import glob
    set_files = glob.glob(os.path.join(args.data_root, "**", "*.set"), recursive=True)
    if not set_files:
        set_files = glob.glob(os.path.join(args.data_root, "*.set"))
    print(f"Found {len(set_files)} .set files")

    for fpath in sorted(set_files):
        # Extract subject ID from filename (e.g. sub-001_task-eyesclosed_eeg.set -> sub-001)
        stem = os.path.splitext(os.path.basename(fpath))[0]
        if not stem.startswith("sub-"):
            print(f"  Skipping (no sub-XXXX in filename): {fpath}")
            continue
        subj = stem.split("_")[0]

        if subj not in label_map or label_map[subj] is None:
            print(f"  Skipping {subj}: label missing or unknown")
            continue

        y_val = label_map[subj]
        print(f"\n  Processing {subj} (label={'AD' if y_val==1 else 'CN'}) ...")

        try:
            raw = mne.io.read_raw_eeglab(fpath, preload=True, verbose="ERROR")
        except Exception:
            raw = mne.io.read_raw_eeglab(fpath, preload=False, verbose="ERROR")
            raw.load_data()

        # Pick only EEG channels
        raw.pick_types(eeg=True)
        fs = int(raw.info["sfreq"])
        data = raw.get_data()  # (n_channels, n_samples)

        # Global band-pass 0.545 Hz
        n_ch = data.shape[0]
        for ci in range(n_ch):
            data[ci] = apply_filter(data[ci], 0.5, 45.0, fs)

        # Segment into windows
        win_samples = int(SEG_SEC * fs)
        step_samples = int(win_samples * (1 - OVERLAP))
        n_samps = data.shape[1]

        windows = []
        for start in range(0, n_samps - win_samples + 1, step_samples):
            end = start + win_samples
            windows.append(data[:, start:end])

        if not windows:
            print(f"    No windows extracted for {subj}")
            continue

        # Extract features per window
        X_list = []
        for w in windows:
            X_list.append(extract_window_features(w, fs))

        X = np.array(X_list, dtype=np.float32)          # (n_windows, 380)
        y = np.full(X.shape[0], y_val, dtype=np.int64)  # (n_windows,)

        out_path = os.path.join(args.out_root, f"{subj}.npz")
        np.savez_compressed(out_path, X=X, y=y, subject_id=subj)
        print(f"    Saved {X.shape[0]} windows x {X.shape[1]} features -> {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()

