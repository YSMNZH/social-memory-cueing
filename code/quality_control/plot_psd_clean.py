"""Sanity check of the cleaned data: power spectrum of the first task block (alpha peak, no line noise)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find config.py in code/

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

import config as cfg

raw = mne.io.read_raw_fif(cfg.OUT_DIR / f"sub-{cfg.SUBJECT}_clean-raw.fif", preload=True, verbose="WARNING")
raw.crop(0, min(1282, raw.times[-1]))          # first task block
groups = {"occipital / parietal": ["Oz", "O1", "O2", "POz", "Pz"],
          "frontal": ["Fz", "F3", "F4", "Fp1", "Fp2"]}
fig, ax = plt.subplots(figsize=(8, 4.5))
for label, names in groups.items():
    picks = [n for n in names if n in raw.ch_names]
    psd = raw.compute_psd(method="welch", fmin=1, fmax=40, n_fft=2048, picks=picks, verbose="WARNING")
    ax.semilogy(psd.freqs, psd.get_data().mean(axis=0) * 1e12, label=f"{label} ({len(picks)} ch)")
ax.axvspan(8, 12, color="0.9", label="alpha 8-12 Hz")
ax.axvspan(3, 7, color="0.95", label="theta 3-7 Hz")
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("power (uV^2/Hz)")
ax.legend()
fig.savefig(cfg.FIG_DIR / f"sub-{cfg.SUBJECT}_psd_check.png", dpi=150, bbox_inches="tight")
print("saved", cfg.FIG_DIR / f"sub-{cfg.SUBJECT}_psd_check.png")
