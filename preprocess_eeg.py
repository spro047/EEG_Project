import os
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import mne

# === USER CONFIG ===
BIDS_ROOT = r"C:/Users/sanja/Desktop/EEG_Project/EEG/eeg"  # top-level BIDS folder
OUT_FIF_DIR = os.path.join(BIDS_ROOT, "derivatives", "fif")
OUT_PSD_ORIG = os.path.join(BIDS_ROOT, "derivatives", "PSD", "orig")
OUT_PSD_CLEAN = os.path.join(BIDS_ROOT, "derivatives", "PSD", "clean")

# Create output folders if not exist
for d in [OUT_FIF_DIR, OUT_PSD_ORIG, OUT_PSD_CLEAN]:
    os.makedirs(d, exist_ok=True)

# Find all .set files in BIDS structure
set_files = glob.glob(os.path.join(BIDS_ROOT, "sub-*", "eeg", "*.set"))
print(f"Found {len(set_files)} EEG .set files")

# === EEG Bands ===
bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 45)
}

def band_power(psd, freqs, band):
    fmin, fmax = band
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return psd[:, idx].mean(axis=1)

def psd_to_band_table(raw, subject_id):
    psd = raw.compute_psd(fmin=0.5, fmax=45, method='welch', n_fft=1024)
    freqs = psd.freqs
    psd_data = psd.get_data()
    table = []
    for ch_idx, ch_name in enumerate(raw.ch_names):
        row = {"Subject": subject_id, "Channel": ch_name}
        for band_name, band_range in bands.items():
            row[band_name] = band_power(psd_data[ch_idx:ch_idx+1, :], freqs, band_range)[0]
        table.append(row)
    return pd.DataFrame(table)


# === MAIN LOOP ===
for set_file in set_files:
    subj = set_file.split(os.sep)[-3]   # "sub-001"
    print(f"\nProcessing {subj} ...")

    # Output paths
    fif_out = os.path.join(OUT_FIF_DIR, f"{subj}_task-eyesclosed_preprocessed_raw.fif")
    csv_orig = os.path.join(OUT_PSD_ORIG, f"{subj}_PSD_orig.csv")
    csv_clean = os.path.join(OUT_PSD_CLEAN, f"{subj}_PSD_clean.csv")

    try:
        # Load EEG
        raw = mne.io.read_raw_eeglab(set_file, preload=True)
        sfreq = raw.info['sfreq']

        # Ensure EEG channel types
        raw.set_channel_types({ch: 'eeg' for ch in raw.ch_names if ch.upper() not in ['EOG','ECG','EMG']})

        # 1) Re-reference
        ref_chs = ['A1', 'A2']
        present_refs = [ch for ch in ref_chs if ch in raw.ch_names]
        if len(present_refs) == 2:
            raw.set_eeg_reference(ref_channels=present_refs)
        else:
            raw.set_eeg_reference(ref_channels='average')

        # 2) Band-pass filter
        raw.filter(l_freq=0.5, h_freq=45.0, method='iir',
                   iir_params=dict(ftype='butter', order=4))

        # 3) Reject 0.5s windows with std > 17
        win_s = 0.5
        win_samples = int(win_s * sfreq)
        data = raw.get_data(picks='eeg')
        nsamp = data.shape[1]
        bad_intervals = []
        for start in range(0, nsamp - win_samples + 1, win_samples):
            seg = data[:, start:start+win_samples]
            seg_std = seg.std(axis=1)
            if np.any(seg_std > 17.0):
                t0 = start / sfreq
                t1 = (start + win_samples) / sfreq
                bad_intervals.append((t0, t1))
        merged = []
        for s,e in bad_intervals:
            if not merged or s > merged[-1][1]:
                merged.append([s,e])
            else:
                merged[-1][1] = max(merged[-1][1], e)
        ann = mne.Annotations(onset=[iv[0] for iv in merged],
                              duration=[iv[1]-iv[0] for iv in merged],
                              description=['BAD_std>17']*len(merged))
        raw.set_annotations(raw.annotations + ann)

        # 4) Try ASR; fallback to interpolation
        asr_applied = False
        try:
            from mne.preprocessing import ASR
            asr = ASR(threshold=20.0, burst_criterion=0.5)
            raw = asr.fit_transform(raw)
            asr_applied = True
        except Exception:
            repaired = 0
            for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
                if 'BAD_std>17' in desc and dur <= 5.0:
                    s0 = int(onset * sfreq); s1 = int((onset+dur)*sfreq)
                    for ch in range(data.shape[0]):
                        sig = data[ch]
                        left_val = sig[s0-1] if s0-1 >= 0 else sig[s1] if s1 < sig.size else 0.0
                        right_val = sig[s1] if s1 < sig.size else sig[s0] if s0-1 >= 0 else 0.0
                        sig[s0:s1] = np.linspace(left_val, right_val, s1-s0)
                        data[ch] = sig
                    repaired += 1
            if repaired > 0:
                raw._data[:data.shape[0], :] = data

        # 5) ICA
        n_components = min(19, len(raw.ch_names))
        ica = mne.preprocessing.ICA(n_components=n_components, method='fastica',
                                    random_state=42, max_iter='auto')
        ica.fit(raw, picks='eeg')

        # 6) Auto-detect artifact ICs
        frontal_eye = [ch for ch in ['Fp1','Fp2'] if ch in raw.ch_names]
        jaw_chs = [ch for ch in ['F7','F8','T7','T8'] if ch in raw.ch_names]

        artifact_idxs = set()
        sources = ica.get_sources(raw).get_data()

        if frontal_eye:
            proxy = raw.copy().pick_channels(frontal_eye).get_data().mean(axis=0)
            for ic in range(sources.shape[0]):
                corr = np.corrcoef(sources[ic], proxy)[0,1]
                if abs(corr) > 0.4:
                    artifact_idxs.add(ic)

        if jaw_chs:
            proxy2 = raw.copy().pick_channels(jaw_chs).get_data().mean(axis=0)
            for ic in range(sources.shape[0]):
                corr = np.corrcoef(sources[ic], proxy2)[0,1]
                if abs(corr) > 0.35:
                    artifact_idxs.add(ic)

        if not artifact_idxs:
            kurt = pd.Series([pd.Series(sources[i]).kurtosis() for i in range(sources.shape[0])])
            high_kurt = kurt[abs(kurt) > 10].index.tolist()
            artifact_idxs.update(high_kurt)

        artifact_idxs = sorted(list(artifact_idxs))
        if artifact_idxs:
            ica.exclude = artifact_idxs
            raw_clean = ica.apply(raw.copy(), exclude=artifact_idxs)
        else:
            raw_clean = raw.copy()

        # === SAVE OUTPUTS ===
        raw_clean.save(fif_out, overwrite=True)
        df_orig = psd_to_band_table(raw, subj)
        df_orig.to_csv(csv_orig, index=False)
        df_clean = psd_to_band_table(raw_clean, subj)
        df_clean.to_csv(csv_clean, index=False)

        print(f"✔ Done {subj} -> FIF:{fif_out}, PSDs saved.")

    except Exception as e:
        print(f"❌ Error processing {subj}: {e}")
