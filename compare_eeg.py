import mne
import numpy as np
import matplotlib.pyplot as plt

# --- File paths ---
orig_file = r"C:\Users\sanja\Desktop\EEG_Project\EEG\eeg\sub-037\eeg\sub-037_task-eyesclosed_eeg.set"
clean_file = r"C:\Users\sanja\Desktop\EEG_Project\sub-037_task-eyesclosed_preprocessed_raw_37.fif"

# --- Load datasets ---
raw_orig = mne.io.read_raw_eeglab(orig_file, preload=True)
raw_clean = mne.io.read_raw_fif(clean_file, preload=True)

# Make sure electrode positions are known (needed for topomap)
raw_orig.set_montage("standard_1020")
raw_clean.set_montage("standard_1020")

# --- Time-domain plot (first 10 seconds, 10 channels) ---
print("Close the plot window to continue to the next one...")
raw_orig.plot(start=0, duration=10, n_channels=10, title="Original EEG (first 10s)")
raw_clean.plot(start=0, duration=10, n_channels=10, title="Preprocessed EEG (first 10s)")

# --- PSD comparison (0–50 Hz) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

raw_orig.plot_psd(fmax=50, ax=axes[0], show=False)
axes[0].set_title("Original EEG PSD (0–50 Hz)")

raw_clean.plot_psd(fmax=50, ax=axes[1], show=False)
axes[1].set_title("Preprocessed EEG PSD (0–50 Hz)")

plt.tight_layout()
plt.show()

# --- Frequency bands ---
bands = {
    "Delta (0.5–4 Hz)": (0.5, 4),
    "Theta (4–8 Hz)": (4, 8),
    "Alpha (8–13 Hz)": (8, 13),
    "Beta (13–30 Hz)": (13, 30),
    "Gamma (30–45 Hz)": (30, 45),
}

print("Computing band power maps...")

# --- Plot topomaps for all bands ---
fig, axes = plt.subplots(2, 5, figsize=(18, 6))

for i, (band, (fmin, fmax)) in enumerate(bands.items()):
    # Compute PSD for this band
    psd_orig = raw_orig.compute_psd(fmin=fmin, fmax=fmax, n_fft=2048)
    psd_clean = raw_clean.compute_psd(fmin=fmin, fmax=fmax, n_fft=2048)

    power_orig = psd_orig.get_data().mean(axis=1)
    power_clean = psd_clean.get_data().mean(axis=1)

    # Original EEG topomap
    mne.viz.plot_topomap(power_orig, raw_orig.info, axes=axes[0, i], show=False, cmap="viridis")
    axes[0, i].set_title(f"Orig {band}")

    # Preprocessed EEG topomap
    mne.viz.plot_topomap(power_clean, raw_clean.info, axes=axes[1, i], show=False, cmap="viridis")
    axes[1, i].set_title(f"Clean {band}")

plt.suptitle("EEG Band Power Topomaps (Before vs After Preprocessing)", fontsize=14)
plt.tight_layout()
plt.show()
