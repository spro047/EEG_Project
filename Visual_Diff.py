import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load PSD data
psd_ad = pd.read_csv("C:/Users/sanja/Desktop/EEG_Project/derivatives/PSD/orig/sub-005_PSD_orig.csv")       # Alzheimer's
psd_nonad = pd.read_csv("C:/Users/sanja/Desktop/EEG_Project/derivatives/PSD/orig/sub-041_PSD_orig.csv")     # Non-Alzheimer's

# Average across channels
ad_mean = psd_ad.drop(columns=["Subject", "Channel"]).mean()
nonad_mean = psd_nonad.drop(columns=["Subject", "Channel"]).mean()

# Define representative frequencies for each band
band_freqs = {
    "Delta": 2,    # ~0.5–4 Hz
    "Theta": 6,    # ~4–8 Hz
    "Alpha": 10,   # ~8–12 Hz
    "Beta": 20,    # ~13–30 Hz
    "Gamma": 35    # ~30–45 Hz
}

# Time vector
fs = 250   # sampling rate
t = np.linspace(0, 2, 2 * fs)  # 2 seconds of data

def make_band_signal(power, freq, time):
    amp = np.sqrt(power) * 1e6   # scaling for visualization
    return amp * np.sin(2 * np.pi * freq * time)

# Plot band-wise comparison
plt.figure(figsize=(14, 10))

for i, band in enumerate(band_freqs.keys(), 1):
    plt.subplot(5, 1, i)
    
    # Band signals for AD and Non-AD
    sig_ad = make_band_signal(ad_mean[band], band_freqs[band], t)
    sig_nonad = make_band_signal(nonad_mean[band], band_freqs[band], t)
    
    # Plot
    plt.plot(t, sig_ad, color="red", alpha=0.8, label="Alzheimer's")
    plt.plot(t, sig_nonad, color="blue", alpha=0.8, label="Non-Alzheimer's")
    plt.title(f"{band} Band ({band_freqs[band]} Hz)", fontsize=12)
    plt.ylabel("Amplitude (a.u.)")
    plt.grid(True, linestyle="--", alpha=0.5)
    
    if i == 1:
        plt.legend()

plt.xlabel("Time (s)")
plt.tight_layout()
plt.show()
